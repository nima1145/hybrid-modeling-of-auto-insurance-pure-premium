# -*- coding: utf-8 -*-
"""
04_pure_premium.py：Tweedie p 网格选型 + Optuna 同等预算调参 + 7 范式（含混合架构）分层 CV 对比
   范式：
     1. 两阶段GLM（Poisson GLM 频率 × Gamma GLM 严重度）
     2. Tweedie_GLM（单模型，由网格选优 p）
     3. 端到端XGBoost（Tweedie 目标，Optuna 调参）
     4. 端到端LightGBM（Tweedie 目标，Optuna 调参）
     5. 混合A_GLM频×LGB严（Poisson GLM 频率 × LightGBM 严重度）
     6. 混合B_LGB频×GLM严（LightGBM 频率 × Gamma GLM 严重度）
     7. 两阶段LGB（LightGBM 频率 × LightGBM 严重度）
   输出：
     代码/results/04_tweedie_p_grid.csv
     代码/results/04_tuning_log.json
     代码/results/04_pp_metrics.csv
     代码/results/04_oof_preds.npz
     论文编写/图表/fig04_lorenz_calibration.png（300 DPI）
"""
import json
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import xgboost as xgb
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import OrdinalEncoder

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei"],
    "axes.unicode_minus": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.size": 10,
})

PROJECT = Path(__file__).parent.parent
DATA = PROJECT / "代码" / "results"
FIG_DIR = PROJECT / "论文编写" / "图表"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEED = 2026
N_TRIALS = 12  # 同等预算 Optuna 调参

print("=" * 72)
print("04_pure_premium.py：7 范式（含混合架构）纯保费建模与公平对比")
print("=" * 72)

# ── 0. 加载清洗数据与分层折号 ────────────────────────────────────────────────
freq = pd.read_csv(DATA / "freq_clean.csv")
sev = pd.read_csv(DATA / "sev_clean.csv")
splits = np.load(DATA / "00_sample_splits.npz")
fold_ids = splits["fold_matrix"][0]  # Repeat-0 分层 5 折

sev_agg = sev.groupby("IDpol", as_index=False)["ClaimAmount"].sum().rename(columns={"ClaimAmount": "total_amount"})
df = freq.merge(sev_agg, on="IDpol", how="left")
df["total_amount"] = df["total_amount"].fillna(0.0)
df["Exposure"] = df["Exposure"].clip(upper=1.0)
df["log_Exposure"] = np.log(df["Exposure"])
df["log_Density"] = np.log1p(df["Density"])
df["pure_premium"] = df["total_amount"] / df["Exposure"]

CATS = ["Area", "VehBrand", "VehGas", "Region"]
NUMS = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "log_Density"]
FEATS = NUMS + CATS

# 类别整数编码（供树模型使用）
enc = OrdinalEncoder(dtype=np.float32)
X_df = df[FEATS].copy()
X_df[CATS] = enc.fit_transform(X_df[CATS].astype(str))
X_all = X_df.values.astype(np.float32)
CAT_IDX = [FEATS.index(c) for c in CATS]

y_pp = df["pure_premium"].values.astype(np.float64)
y_nb = df["ClaimNb"].values.astype(np.float64)
y_amt = df["total_amount"].values.astype(np.float64)
w_exp = df["Exposure"].values.astype(np.float64)

# ── 1. 评价函数（含修正后的正值 Gini 系数与校准指标）─────────────────────────
def tweedie_deviance(y, mu, w, p=1.5):
    mu = np.maximum(mu, 1e-6)
    d = 2.0 * (
        np.where(y > 0, (y ** (2.0 - p)) / ((1.0 - p) * (2.0 - p)), 0.0)
        - y * (mu ** (1.0 - p)) / (1.0 - p)
        + (mu ** (2.0 - p)) / (2.0 - p)
    )
    return float(np.average(d, weights=w))

def poisson_deviance(y_cnt, mu_cnt):
    mu_cnt = np.maximum(mu_cnt, 1e-9)
    d = 2.0 * (np.where(y_cnt > 0, y_cnt * np.log(y_cnt / mu_cnt), 0.0) - (y_cnt - mu_cnt))
    return float(np.mean(d))

def gamma_deviance(y, mu, w):
    mu = np.maximum(mu, 1e-6)
    d = 2.0 * ((y - mu) / mu - np.log(y / mu))
    return float(np.average(d, weights=w))

def insurance_gini(y_true, y_pred, w):
    """
    暴露期加权保险 Lorenz 曲线基尼系数（正值，范围 [0, 1]，越大排序越强）。
    按预测纯保费升序排列：低风险在前，累积实际赔款曲线位于对角线下方，AUC < 0.5，
    故 Gini = 1 - 2 * AUC。
    """
    order = np.argsort(y_pred, kind="mergesort")
    w_s = w[order]
    l_s = y_true[order] * w_s  # 实际赔款额 = 纯保费 * 暴露期
    cum_w = np.concatenate([[0.0], np.cumsum(w_s) / np.sum(w_s)])
    cum_l = np.concatenate([[0.0], np.cumsum(l_s) / np.sum(l_s)])
    auc = float(np.trapezoid(cum_l, cum_w))
    return 1.0 - 2.0 * auc

def lift_top_q(y_true, y_pred, w, q=0.10):
    order = np.argsort(y_pred)[::-1]
    cum_w = np.cumsum(w[order]) / np.sum(w)
    mask = cum_w <= q
    if mask.sum() == 0:
        mask[0] = True
    idx = order[mask]
    top_rate = np.sum(y_true[idx] * w[idx]) / np.sum(w[idx])
    all_rate = np.sum(y_true * w) / np.sum(w)
    return float(top_rate / all_rate)

def calibration_metrics(y_true, y_pred, w):
    ratio = float(np.sum(y_pred * w) / np.sum(y_true * w))
    # 十分位校准斜率与加权平均绝对偏差（ECE）
    dec = pd.qcut(pd.Series(y_pred).rank(method="first"), 10, labels=False)
    p_d, a_d, w_d = [], [], []
    for k in range(10):
        m = (dec.values == k)
        wk = np.sum(w[m])
        p_d.append(np.sum(y_pred[m] * w[m]) / wk)
        a_d.append(np.sum(y_true[m] * w[m]) / wk)
        w_d.append(wk)
    p_d, a_d, w_d = np.array(p_d), np.array(a_d), np.array(w_d)
    slope = float(np.polyfit(p_d, a_d, 1, w=np.sqrt(w_d))[0])
    ece = float(np.average(np.abs(a_d - p_d), weights=w_d))
    return ratio, slope, ece

# ── 2. Step A：Tweedie 方差幂 p 网格选优（在 Fold 0 内部划分验证）───────────
print("\n[Step A] Tweedie GLM 方差幂 p 网格选优（1.1–1.9）...")
tr0_mask = fold_ids != 0
tr0_idx = np.where(tr0_mask)[0]
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
sub_tr_rel, sub_va_rel = next(sss.split(np.zeros(len(tr0_idx)), np.minimum(y_nb[tr0_idx], 2)))
sub_tr = tr0_idx[sub_tr_rel]
sub_va = tr0_idx[sub_va_rel]

df_sub_tr = df.iloc[sub_tr].copy()
df_sub_va = df.iloc[sub_va].copy()
bm0 = df_sub_tr["BonusMalus"].mean()
df_sub_tr["BM_c"] = df_sub_tr["BonusMalus"] - bm0
df_sub_va["BM_c"] = df_sub_va["BonusMalus"] - bm0
for c in CATS:
    df_sub_tr[c] = df_sub_tr[c].astype("category")
    df_sub_va[c] = df_sub_va[c].astype("category")

RHS = "VehPower + VehAge + DrivAge + BM_c + VehBrand + VehGas + Area + log_Density + Region"
p_grid_rows = []
for p_val in [1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9]:
    m_tmp = smf.glm(
        f"pure_premium ~ {RHS}",
        data=df_sub_tr,
        family=sm.families.Tweedie(var_power=p_val, link=sm.families.links.Log()),
        var_weights=df_sub_tr["Exposure"].values,
    ).fit()
    pred_va = np.asarray(m_tmp.predict(df_sub_va), dtype=float)
    dev_15 = tweedie_deviance(y_pp[sub_va], pred_va, w_exp[sub_va], p=1.5)
    gini_v = insurance_gini(y_pp[sub_va], pred_va, w_exp[sub_va])
    p_grid_rows.append({"var_power_p": p_val, "val_TweedieDev_p15": round(dev_15, 4), "val_Gini": round(gini_v, 4)})
    print(f"    p={p_val:.1f}  val_Dev(p=1.5)={dev_15:.4f}  val_Gini={gini_v:.4f}")

df_pgrid = pd.DataFrame(p_grid_rows)
df_pgrid.to_csv(DATA / "04_tweedie_p_grid.csv", index=False, encoding="utf-8-sig")
BEST_P = float(df_pgrid.loc[df_pgrid["val_TweedieDev_p15"].idxmin(), "var_power_p"])
print(f"    → 选定最优 Tweedie var_power p = {BEST_P}")

# ── 3. Step B：同等预算 Optuna 调参（每模型 12 trials，内层验证集）────────────
print(f"\n[Step B] 同等预算 Optuna 调参（每模型 {N_TRIALS} trials）...")
tuning_log = {"n_trials": N_TRIALS, "tweedie_p": BEST_P, "models": {}}

# B1. E2E XGBoost (Tweedie)
def obj_xgb(trial):
    params = {
        "objective": "reg:tweedie",
        "tweedie_variance_power": BEST_P,
        "max_depth": trial.suggest_int("max_depth", 3, 6),
        "eta": trial.suggest_float("eta", 0.02, 0.12, log=True),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_float("min_child_weight", 10.0, 100.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
        "tree_method": "hist",
        "seed": SEED,
        "verbosity": 0,
    }
    dtr = xgb.DMatrix(X_all[sub_tr], label=y_pp[sub_tr], weight=w_exp[sub_tr])
    dva = xgb.DMatrix(X_all[sub_va], label=y_pp[sub_va], weight=w_exp[sub_va])
    bst = xgb.train(params, dtr, num_boost_round=300, evals=[(dva, "va")], early_stopping_rounds=25, verbose_eval=False)
    pred = bst.predict(dva)
    return tweedie_deviance(y_pp[sub_va], pred, w_exp[sub_va], p=1.5)

st_xgb = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
st_xgb.optimize(obj_xgb, n_trials=N_TRIALS)
best_xgb = st_xgb.best_params
tuning_log["models"]["端到端XGBoost"] = {"best_params": best_xgb, "best_val_dev": round(st_xgb.best_value, 4)}
print(f"    端到端XGBoost best_val_dev={st_xgb.best_value:.4f} params={best_xgb}")

# B2. E2E LightGBM (Tweedie)
def obj_lgb_e2e(trial):
    params = {
        "objective": "tweedie",
        "tweedie_variance_power": BEST_P,
        "num_leaves": trial.suggest_int("num_leaves", 15, 63),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 200),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
        "seed": SEED,
        "verbosity": -1,
    }
    dtr = lgb.Dataset(X_all[sub_tr], label=y_pp[sub_tr], weight=w_exp[sub_tr], categorical_feature=CAT_IDX)
    dva = lgb.Dataset(X_all[sub_va], label=y_pp[sub_va], weight=w_exp[sub_va], categorical_feature=CAT_IDX, reference=dtr)
    bst = lgb.train(params, dtr, num_boost_round=300, valid_sets=[dva], callbacks=[lgb.early_stopping(25, verbose=False)])
    pred = bst.predict(X_all[sub_va])
    return tweedie_deviance(y_pp[sub_va], pred, w_exp[sub_va], p=1.5)

st_lgb = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
st_lgb.optimize(obj_lgb_e2e, n_trials=N_TRIALS)
best_lgb_e2e = st_lgb.best_params
tuning_log["models"]["端到端LightGBM"] = {"best_params": best_lgb_e2e, "best_val_dev": round(st_lgb.best_value, 4)}
print(f"    端到端LightGBM best_val_dev={st_lgb.best_value:.4f} params={best_lgb_e2e}")

# B3. Frequency LightGBM (Poisson with init_score = log(Exposure))
def obj_lgb_freq(trial):
    params = {
        "objective": "poisson",
        "num_leaves": trial.suggest_int("num_leaves", 15, 63),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 200),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
        "seed": SEED,
        "verbosity": -1,
    }
    dtr = lgb.Dataset(
        X_all[sub_tr], label=y_nb[sub_tr], init_score=np.log(w_exp[sub_tr]), categorical_feature=CAT_IDX
    )
    dva = lgb.Dataset(
        X_all[sub_va], label=y_nb[sub_va], init_score=np.log(w_exp[sub_va]), categorical_feature=CAT_IDX, reference=dtr
    )
    bst = lgb.train(params, dtr, num_boost_round=350, valid_sets=[dva], callbacks=[lgb.early_stopping(25, verbose=False)])
    raw = bst.predict(X_all[sub_va], raw_score=True)
    mu_cnt = np.exp(raw + np.log(w_exp[sub_va]))
    return poisson_deviance(y_nb[sub_va], mu_cnt)

st_f = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
st_f.optimize(obj_lgb_freq, n_trials=N_TRIALS)
best_lgb_freq = st_f.best_params
tuning_log["models"]["LightGBM频率端"] = {"best_params": best_lgb_freq, "best_val_pois_dev": round(st_f.best_value, 5)}
print(f"    LightGBM频率端 best_val_pois_dev={st_f.best_value:.5f} params={best_lgb_freq}")

# B4. Severity LightGBM (Gamma on positive claims, weight = ClaimNb)
sub_tr_pos = sub_tr[y_nb[sub_tr] > 0]
sub_va_pos = sub_va[y_nb[sub_va] > 0]
y_sev_tr = y_amt[sub_tr_pos] / y_nb[sub_tr_pos]
y_sev_va = y_amt[sub_va_pos] / y_nb[sub_va_pos]

def obj_lgb_sev(trial):
    params = {
        "objective": "gamma",
        "num_leaves": trial.suggest_int("num_leaves", 7, 31),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_samples": trial.suggest_int("min_child_samples", 30, 300),
        "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 20.0, log=True),
        "seed": SEED,
        "verbosity": -1,
    }
    dtr = lgb.Dataset(X_all[sub_tr_pos], label=y_sev_tr, weight=y_nb[sub_tr_pos], categorical_feature=CAT_IDX)
    dva = lgb.Dataset(X_all[sub_va_pos], label=y_sev_va, weight=y_nb[sub_va_pos], categorical_feature=CAT_IDX, reference=dtr)
    bst = lgb.train(params, dtr, num_boost_round=300, valid_sets=[dva], callbacks=[lgb.early_stopping(25, verbose=False)])
    pred = bst.predict(X_all[sub_va_pos])
    return gamma_deviance(y_sev_va, pred, y_nb[sub_va_pos])

st_s = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
st_s.optimize(obj_lgb_sev, n_trials=N_TRIALS)
best_lgb_sev = st_s.best_params
tuning_log["models"]["LightGBM严重度端"] = {"best_params": best_lgb_sev, "best_val_gamma_dev": round(st_s.best_value, 4)}
print(f"    LightGBM严重度端 best_val_gamma_dev={st_s.best_value:.4f} params={best_lgb_sev}")

with open(DATA / "04_tuning_log.json", "w", encoding="utf-8") as f:
    json.dump(tuning_log, f, indent=2, ensure_ascii=False)

# ── 4. Step C：5 折分层 CV 评估 7 大范式 ─────────────────────────────────────
print("\n[Step C] 5 折分层 CV 评估 7 大范式...")
MODELS = [
    "两阶段GLM",
    "Tweedie_GLM",
    "端到端XGBoost",
    "端到端LightGBM",
    "混合A_GLM频×LGB严",
    "混合B_LGB频×GLM严",
    "两阶段LGB",
]
oof = {m: np.full(len(df), np.nan, dtype=np.float64) for m in MODELS}

for k in range(5):
    tr_idx = np.where(fold_ids != k)[0]
    te_idx = np.where(fold_ids == k)[0]

    # 内层 10% 早停验证集（严格不出测试折）
    sss_k = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=SEED + k)
    itr_rel, iva_rel = next(sss_k.split(np.zeros(len(tr_idx)), np.minimum(y_nb[tr_idx], 2)))
    itr_idx, iva_idx = tr_idx[itr_rel], tr_idx[iva_rel]

    df_tr = df.iloc[tr_idx].copy()
    df_te = df.iloc[te_idx].copy()
    bm_mean = df_tr["BonusMalus"].mean()
    df_tr["BM_c"] = df_tr["BonusMalus"] - bm_mean
    df_te["BM_c"] = df_te["BonusMalus"] - bm_mean
    for c in CATS:
        df_tr[c] = df_tr[c].astype("category")
        df_te[c] = df_te[c].astype("category")

    # (1) 频率 GLM & 严重度 GLM
    m_f_glm = smf.glm(
        f"ClaimNb ~ {RHS}", data=df_tr, family=sm.families.Poisson(), offset=df_tr["log_Exposure"]
    ).fit()
    # statsmodels predict() 未传 offset 时默认 offset=0，直接返回年化索赔频率 λ̂ = exp(Xβ)
    pred_f_glm = np.asarray(m_f_glm.predict(df_te), dtype=float)

    df_tr_sev = df_tr[df_tr["ClaimNb"] > 0].copy()
    df_tr_sev["avg_sev"] = df_tr_sev["total_amount"] / df_tr_sev["ClaimNb"]
    m_s_glm = smf.glm(
        f"avg_sev ~ {RHS}",
        data=df_tr_sev,
        family=sm.families.Gamma(link=sm.families.links.Log()),
        var_weights=df_tr_sev["ClaimNb"].values,
    ).fit()
    pred_s_glm = np.asarray(m_s_glm.predict(df_te), dtype=float)
    oof["两阶段GLM"][te_idx] = pred_f_glm * pred_s_glm

    # (2) Tweedie GLM (最优 p)
    m_tw = smf.glm(
        f"pure_premium ~ {RHS}",
        data=df_tr,
        family=sm.families.Tweedie(var_power=BEST_P, link=sm.families.links.Log()),
        var_weights=df_tr["Exposure"].values,
    ).fit()
    oof["Tweedie_GLM"][te_idx] = np.asarray(m_tw.predict(df_te), dtype=float)

    # (3) 端到端 XGBoost
    p_xgb = dict(best_xgb, objective="reg:tweedie", tweedie_variance_power=BEST_P, tree_method="hist", seed=SEED + k, verbosity=0)
    bst_xgb = xgb.train(
        p_xgb,
        xgb.DMatrix(X_all[itr_idx], label=y_pp[itr_idx], weight=w_exp[itr_idx]),
        num_boost_round=400,
        evals=[(xgb.DMatrix(X_all[iva_idx], label=y_pp[iva_idx], weight=w_exp[iva_idx]), "va")],
        early_stopping_rounds=25,
        verbose_eval=False,
    )
    oof["端到端XGBoost"][te_idx] = bst_xgb.predict(xgb.DMatrix(X_all[te_idx]))

    # (4) 端到端 LightGBM
    p_lgb = dict(best_lgb_e2e, objective="tweedie", tweedie_variance_power=BEST_P, subsample_freq=1, seed=SEED + k, verbosity=-1)
    dtr_e = lgb.Dataset(X_all[itr_idx], label=y_pp[itr_idx], weight=w_exp[itr_idx], categorical_feature=CAT_IDX)
    dva_e = lgb.Dataset(X_all[iva_idx], label=y_pp[iva_idx], weight=w_exp[iva_idx], categorical_feature=CAT_IDX, reference=dtr_e)
    bst_lgb = lgb.train(p_lgb, dtr_e, num_boost_round=400, valid_sets=[dva_e], callbacks=[lgb.early_stopping(25, verbose=False)])
    oof["端到端LightGBM"][te_idx] = bst_lgb.predict(X_all[te_idx])

    # (5) LightGBM 频率端（Poisson + init_score=log(Exposure)）
    p_f = dict(best_lgb_freq, objective="poisson", subsample_freq=1, seed=SEED + k, verbosity=-1)
    dtr_f = lgb.Dataset(X_all[itr_idx], label=y_nb[itr_idx], init_score=np.log(w_exp[itr_idx]), categorical_feature=CAT_IDX)
    dva_f = lgb.Dataset(X_all[iva_idx], label=y_nb[iva_idx], init_score=np.log(w_exp[iva_idx]), categorical_feature=CAT_IDX, reference=dtr_f)
    bst_f = lgb.train(p_f, dtr_f, num_boost_round=400, valid_sets=[dva_f], callbacks=[lgb.early_stopping(25, verbose=False)])
    # raw_score 不含 init_score，故 exp(raw_score) 即年化索赔频率 λ̂
    pred_f_lgb = np.exp(bst_f.predict(X_all[te_idx], raw_score=True))

    # (6) LightGBM 严重度端（Gamma on ClaimNb > 0, weight = ClaimNb）
    itr_pos = itr_idx[y_nb[itr_idx] > 0]
    iva_pos = iva_idx[y_nb[iva_idx] > 0]
    p_s = dict(best_lgb_sev, objective="gamma", subsample_freq=1, seed=SEED + k, verbosity=-1)
    dtr_s = lgb.Dataset(X_all[itr_pos], label=y_amt[itr_pos] / y_nb[itr_pos], weight=y_nb[itr_pos], categorical_feature=CAT_IDX)
    dva_s = lgb.Dataset(X_all[iva_pos], label=y_amt[iva_pos] / y_nb[iva_pos], weight=y_nb[iva_pos], categorical_feature=CAT_IDX, reference=dtr_s)
    bst_s = lgb.train(p_s, dtr_s, num_boost_round=350, valid_sets=[dva_s], callbacks=[lgb.early_stopping(25, verbose=False)])
    pred_s_lgb = bst_s.predict(X_all[te_idx])

    # 组合混合架构与两阶段纯树
    oof["混合A_GLM频×LGB严"][te_idx] = pred_f_glm * pred_s_lgb
    oof["混合B_LGB频×GLM严"][te_idx] = pred_f_lgb * pred_s_glm
    oof["两阶段LGB"][te_idx] = pred_f_lgb * pred_s_lgb

    print(f"    Fold {k} 完成（GLM频期望总赔次/实际={np.sum(pred_f_glm*w_exp[te_idx])/np.sum(y_nb[te_idx]):.3f}, "
          f"LGB频={np.sum(pred_f_lgb*w_exp[te_idx])/np.sum(y_nb[te_idx]):.3f}）")

# 保存 OOF 预测供 06_eval.py 直接做 Bootstrap 与配对检验
np.savez_compressed(DATA / "04_oof_preds.npz", y_pp=y_pp, w_exp=w_exp, fold_ids=fold_ids, **oof)

# ── 5. 汇总 OOF 指标（表 5 基础版）──────────────────────────────────────────
print("\n[5] 7 范式 OOF 指标汇总（Gini 已修正为正值 1-2*AUC）：")
rows = []
for m in MODELS:
    p = oof[m]
    td = tweedie_deviance(y_pp, p, w_exp, p=1.5)
    rmse = float(np.sqrt(np.average((y_pp - p) ** 2, weights=w_exp)))
    mae = float(np.average(np.abs(y_pp - p), weights=w_exp))
    gini = insurance_gini(y_pp, p, w_exp)
    l10 = lift_top_q(y_pp, p, w_exp, 0.10)
    l20 = lift_top_q(y_pp, p, w_exp, 0.20)
    cal_r, cal_s, ece = calibration_metrics(y_pp, p, w_exp)
    rows.append({
        "模型": m,
        "Tweedie_Dev": round(td, 4),
        "RMSE": round(rmse, 2),
        "MAE": round(mae, 2),
        "Gini": round(gini, 4),
        "Lift_Top10": round(l10, 4),
        "Lift_Top20": round(l20, 4),
        "总赔付比": round(cal_r, 4),
        "校准斜率": round(cal_s, 4),
        "十分位ECE": round(ece, 2),
    })

df_res = pd.DataFrame(rows)
df_res.to_csv(DATA / "04_pp_metrics.csv", index=False, encoding="utf-8-sig")
print(df_res.to_string(index=False))

# ── 6. 300 DPI Lorenz 曲线与十分位校准图（论文图 4）──────────────────────────
print("\n[6] 绘制 300 DPI Lorenz 与校准图...")
palette = {
    "两阶段GLM": "#1F78B4",
    "Tweedie_GLM": "#A6CEE3",
    "端到端XGBoost": "#33A02C",
    "端到端LightGBM": "#B2DF8A",
    "混合A_GLM频×LGB严": "#FF7F00",
    "混合B_LGB频×GLM严": "#E31A1C",
    "两阶段LGB": "#6A3D9A",
}

fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2))
fig.suptitle("七类纯保费建模范式：Lorenz 排序曲线与十分位校准对比", fontsize=13, fontweight="bold")

for m in MODELS:
    p = oof[m]
    order = np.argsort(p, kind="mergesort")
    w_s = w_exp[order]
    l_s = y_pp[order] * w_s
    # 降采样 500 点绘制平滑曲线
    idx_sub = np.linspace(0, len(w_s) - 1, 500, dtype=int)
    cum_w = np.cumsum(w_s)[idx_sub] / np.sum(w_s)
    cum_l = np.cumsum(l_s)[idx_sub] / np.sum(l_s)
    g = df_res.loc[df_res["模型"] == m, "Gini"].values[0]
    lw = 2.2 if m in ("混合B_LGB频×GLM严", "两阶段GLM") else 1.4
    axes[0].plot(cum_w, cum_l, color=palette[m], lw=lw, label=f"{m} (Gini={g:.3f})")

axes[0].plot([0, 1], [0, 1], "k--", lw=1.0, label="随机基准 (Gini=0)")
axes[0].set_xlabel("按预测纯保费升序的累积暴露期占比")
axes[0].set_ylabel("累积实际赔款占比")
axes[0].set_title("(a) 暴露期加权 Lorenz 曲线")
axes[0].legend(fontsize=8, frameon=False, loc="upper left")
axes[0].grid(alpha=0.25)

# 右图：十分位校准（展示核心 5 条代表模型保持清晰）
show_cal = ["两阶段GLM", "Tweedie_GLM", "端到端XGBoost", "端到端LightGBM", "混合B_LGB频×GLM严"]
max_v = 0
for m in show_cal:
    p = oof[m]
    dec = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
    p_d, a_d = [], []
    for k in range(10):
        mk = (dec.values == k)
        wk = np.sum(w_exp[mk])
        p_d.append(np.sum(p[mk] * w_exp[mk]) / wk)
        a_d.append(np.sum(y_pp[mk] * w_exp[mk]) / wk)
    max_v = max(max_v, max(p_d), max(a_d))
    lw = 2.0 if m in ("混合B_LGB频×GLM严", "两阶段GLM") else 1.3
    axes[1].plot(p_d, a_d, "o-", color=palette[m], lw=lw, ms=4.5, label=m)

axes[1].plot([0, max_v * 1.05], [0, max_v * 1.05], "k--", lw=1.0, label="完美校准线")
axes[1].set_xlabel("预测纯保费十分位加权均值（€）")
axes[1].set_ylabel("实际纯保费十分位加权均值（€）")
axes[1].set_title("(b) 十分位校准曲线")
axes[1].legend(fontsize=8, frameon=False, loc="upper left")
axes[1].grid(alpha=0.25)

plt.tight_layout()
fig.savefig(FIG_DIR / "fig04_lorenz_calibration.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"    ✓ 已保存 300 DPI 图：{FIG_DIR / 'fig04_lorenz_calibration.png'}")
print("✓ 04_pure_premium.py 完成")
