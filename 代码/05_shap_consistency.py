# -*- coding: utf-8 -*-
"""
05_shap_consistency.py：对称口径的精算先验—SHAP 一致性检验（创新点 C2）
   - 频率端：LightGBM 频率模型（Poisson + init_score=log Exposure）SHAP vs Poisson GLM 系数
   - 严重度端：LightGBM 严重度模型（Gamma + weight=ClaimNb）SHAP vs Gamma GLM 系数
   - 指标：连续特征符号一致率、Spearman 秩相关 r 与 p 值、局部边际效应曲线形状对照
   输出：
     代码/results/05_shap_consistency_freq.csv
     代码/results/05_shap_consistency_sev.csv
     论文编写/图表/fig05_shap_consistency.png（300 DPI）
     论文编写/图表/fig06_marginal_effects.png（300 DPI）
"""
import json
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.preprocessing import OrdinalEncoder

warnings.filterwarnings("ignore")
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
RNG = np.random.default_rng(SEED)

print("=" * 72)
print("05_shap_consistency.py：频率端与严重度端对称口径 SHAP 一致性检验")
print("=" * 72)

freq = pd.read_csv(DATA / "freq_clean.csv")
sev = pd.read_csv(DATA / "sev_clean.csv")
with open(DATA / "04_tuning_log.json", encoding="utf-8") as f:
    tlog = json.load(f)

sev_agg = sev.groupby("IDpol", as_index=False)["ClaimAmount"].sum().rename(columns={"ClaimAmount": "total_amount"})
df = freq.merge(sev_agg, on="IDpol", how="left")
df["total_amount"] = df["total_amount"].fillna(0.0)
df["Exposure"] = df["Exposure"].clip(upper=1.0)
df["log_Exposure"] = np.log(df["Exposure"])
df["log_Density"] = np.log1p(df["Density"])
df["BM_c"] = df["BonusMalus"] - df["BonusMalus"].mean()

CATS = ["Area", "VehBrand", "VehGas", "Region"]
CONT = ["VehPower", "VehAge", "DrivAge", "BM_c", "log_Density"]
FEATS = CONT + CATS
CAT_IDX = [FEATS.index(c) for c in CATS]

enc = OrdinalEncoder(dtype=np.float32)
X_df = df[FEATS].copy()
X_df[CATS] = enc.fit_transform(X_df[CATS].astype(str))
X_all = X_df.values.astype(np.float32)

df_glm = df.copy()
for c in CATS:
    df_glm[c] = df_glm[c].astype("category")
RHS = "VehPower + VehAge + DrivAge + BM_c + VehBrand + VehGas + Area + log_Density + Region"

# ── 1. 频率端：Poisson GLM vs LightGBM 频率模型（同口径）────────────────────
print("\n[1] 频率端：Poisson GLM vs LightGBM（Poisson + offset）...")
m_f_glm = smf.glm(f"ClaimNb ~ {RHS}", data=df_glm, family=sm.families.Poisson(), offset=df_glm["log_Exposure"]).fit()

p_f = dict(tlog["models"]["LightGBM频率端"]["best_params"], objective="poisson", subsample_freq=1, seed=SEED, verbosity=-1)
dtr_f = lgb.Dataset(X_all, label=df["ClaimNb"].values, init_score=df["log_Exposure"].values, categorical_feature=CAT_IDX)
bst_f = lgb.train(p_f, dtr_f, num_boost_round=220)

idx_f = RNG.choice(len(df), 12000, replace=False)
Xf_sub = pd.DataFrame(X_all[idx_f], columns=FEATS)
sv_f = shap.TreeExplainer(bst_f).shap_values(Xf_sub)
sv_f_df = pd.DataFrame(sv_f, columns=FEATS)

# ── 2. 严重度端：Gamma GLM vs LightGBM 严重度模型（同口径）──────────────────
print("[2] 严重度端：Gamma GLM vs LightGBM（Gamma + weight=ClaimNb）...")
pos_mask = df["ClaimNb"].values > 0
df_sev = df_glm.loc[pos_mask].copy()
df_sev["avg_sev"] = df_sev["total_amount"] / df_sev["ClaimNb"]
m_s_glm = smf.glm(
    f"avg_sev ~ {RHS}",
    data=df_sev,
    family=sm.families.Gamma(link=sm.families.links.Log()),
    var_weights=df_sev["ClaimNb"].values,
).fit()

X_pos = X_all[pos_mask]
p_s = dict(tlog["models"]["LightGBM严重度端"]["best_params"], objective="gamma", subsample_freq=1, seed=SEED, verbosity=-1)
dtr_s = lgb.Dataset(X_pos, label=df_sev["avg_sev"].values, weight=df_sev["ClaimNb"].values, categorical_feature=CAT_IDX)
bst_s = lgb.train(p_s, dtr_s, num_boost_round=180)

idx_s = RNG.choice(len(df_sev), min(10000, len(df_sev)), replace=False)
Xs_sub = pd.DataFrame(X_pos[idx_s], columns=FEATS)
sv_s = shap.TreeExplainer(bst_s).shap_values(Xs_sub)
sv_s_df = pd.DataFrame(sv_s, columns=FEATS)

# ── 3. 计算对称口径一致性指标 ────────────────────────────────────────────────
def build_consistency(glm_model, X_sub, sv_df, label):
    rows = []
    for feat in CONT:
        coef = float(glm_model.params[feat])
        pval = float(glm_model.pvalues[feat])
        r, sp = stats.spearmanr(X_sub[feat].values, sv_df[feat].values)
        glm_dir = "+" if coef > 0 else "-"
        shap_dir = "+" if r > 0 else "-"
        rows.append({
            "端别": label,
            "特征": feat,
            "GLM系数": round(coef, 5),
            "GLM_p值": f"{pval:.3e}",
            "GLM方向": glm_dir,
            "SHAP_Spearman_r": round(float(r), 4),
            "SHAP方向": shap_dir,
            "符号一致": bool(glm_dir == shap_dir),
            "SHAP_p值": f"{sp:.3e}",
            "SHAP平均绝对值": round(float(sv_df[feat].abs().mean()), 4),
        })
    return pd.DataFrame(rows)

cons_f = build_consistency(m_f_glm, Xf_sub, sv_f_df, "频率端")
cons_s = build_consistency(m_s_glm, Xs_sub, sv_s_df, "严重度端")
cons_f.to_csv(DATA / "05_shap_consistency_freq.csv", index=False, encoding="utf-8-sig")
cons_s.to_csv(DATA / "05_shap_consistency_sev.csv", index=False, encoding="utf-8-sig")

print("\n[3] 频率端一致性（符号一致率 = "
      f"{cons_f['符号一致'].mean()*100:.1f}%）：")
print(cons_f[["特征", "GLM系数", "GLM_p值", "GLM方向", "SHAP_Spearman_r", "SHAP方向", "符号一致"]].to_string(index=False))

print("\n    严重度端一致性（符号一致率 = "
      f"{cons_s['符号一致'].mean()*100:.1f}%）：")
print(cons_s[["特征", "GLM系数", "GLM_p值", "GLM方向", "SHAP_Spearman_r", "SHAP方向", "符号一致"]].to_string(index=False))

# ── 4. 图 5：双端全局 SHAP 重要性与方向一致性对比（300 DPI）─────────────────
fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.4))
fig.suptitle("频率端与严重度端：SHAP 全局重要性及精算先验方向一致性", fontsize=13, fontweight="bold")

# (a) 频率端全局 |SHAP|
imp_f = sv_f_df.abs().mean().sort_values(ascending=True)
axes[0, 0].barh(imp_f.index, imp_f.values, color="#2166AC", alpha=0.85)
axes[0, 0].set_xlabel("平均 |SHAP|（对数频率尺度）")
axes[0, 0].set_title("(a) 频率端 LightGBM 全局特征重要性")
axes[0, 0].grid(axis="x", alpha=0.25)

# (b) 频率端 GLM 标准化系数 vs SHAP Spearman r
x = np.arange(len(cons_f))
w = 0.35
glm_norm_f = cons_f["GLM系数"].values / (np.max(np.abs(cons_f["GLM系数"].values)) + 1e-9)
axes[0, 1].bar(x - w / 2, glm_norm_f, w, label="Poisson GLM 标准化系数", color="#2166AC", alpha=0.85)
axes[0, 1].bar(x + w / 2, cons_f["SHAP_Spearman_r"].values, w, label="LightGBM SHAP Spearman r", color="#D6604D", alpha=0.85)
axes[0, 1].axhline(0, color="black", lw=0.8, ls="--")
axes[0, 1].set_xticks(x)
axes[0, 1].set_xticklabels(cons_f["特征"].tolist(), rotation=18, ha="right")
axes[0, 1].set_ylabel("方向强度（标准化 / r）")
axes[0, 1].set_title(f"(b) 频率端方向一致性（一致率 {cons_f['符号一致'].mean()*100:.0f}%）")
axes[0, 1].legend(fontsize=8, frameon=False)
axes[0, 1].grid(axis="y", alpha=0.25)

# (c) 严重度端全局 |SHAP|
imp_s = sv_s_df.abs().mean().sort_values(ascending=True)
axes[1, 0].barh(imp_s.index, imp_s.values, color="#1A9641", alpha=0.85)
axes[1, 0].set_xlabel("平均 |SHAP|（对数严重度尺度）")
axes[1, 0].set_title("(c) 严重度端 LightGBM 全局特征重要性")
axes[1, 0].grid(axis="x", alpha=0.25)

# (d) 严重度端 GLM 标准化系数 vs SHAP Spearman r
glm_norm_s = cons_s["GLM系数"].values / (np.max(np.abs(cons_s["GLM系数"].values)) + 1e-9)
axes[1, 1].bar(x - w / 2, glm_norm_s, w, label="Gamma GLM 标准化系数", color="#1A9641", alpha=0.85)
axes[1, 1].bar(x + w / 2, cons_s["SHAP_Spearman_r"].values, w, label="LightGBM SHAP Spearman r", color="#FF7F00", alpha=0.85)
axes[1, 1].axhline(0, color="black", lw=0.8, ls="--")
axes[1, 1].set_xticks(x)
axes[1, 1].set_xticklabels(cons_s["特征"].tolist(), rotation=18, ha="right")
axes[1, 1].set_ylabel("方向强度（标准化 / r）")
axes[1, 1].set_title(f"(d) 严重度端方向一致性（一致率 {cons_s['符号一致'].mean()*100:.0f}%）")
axes[1, 1].legend(fontsize=8, frameon=False)
axes[1, 1].grid(axis="y", alpha=0.25)

plt.tight_layout()
fig.savefig(FIG_DIR / "fig05_shap_consistency.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"\n[4] ✓ 已保存 300 DPI 图：{FIG_DIR / 'fig05_shap_consistency.png'}")

# ── 5. 图 6：频率端关键变量局部边际效应对照（SHAP 分箱均值 vs GLM 线性效应）
fig, axes = plt.subplots(2, 2, figsize=(11, 8.2))
fig.suptitle("频率端关键定价因子：GLM 对数线性效应 vs LightGBM SHAP 非线性边际效应", fontsize=12.5, fontweight="bold")

plot_feats = [
    ("BM_c", "中心化奖优罚劣系数（BM_c）", (-15, 70)),
    ("DrivAge", "驾驶人年龄（DrivAge，岁）", (18, 85)),
    ("VehAge", "车龄（VehAge，年）", (0, 25)),
    ("log_Density", "对数人口密度（log_Density）", (1, 10.5)),
]

for ax, (feat, xlabel, xlim) in zip(axes.flat, plot_feats):
    xv = Xf_sub[feat].values
    yv = sv_f_df[feat].values
    mask = (xv >= xlim[0]) & (xv <= xlim[1])
    xv, yv = xv[mask], yv[mask]

    # 散点（抽 2500 点防过密）
    sidx = RNG.choice(len(xv), min(2500, len(xv)), replace=False)
    ax.scatter(xv[sidx], yv[sidx], s=3, alpha=0.18, color="#4393C3", label="SHAP 样本点")

    # 分箱均值曲线（体现非线性形状，如 DrivAge 的 U 形/L 形）
    qbins = pd.qcut(xv, 15, duplicates="drop")
    grp = pd.DataFrame({"x": xv, "y": yv}).groupby(qbins, observed=False).mean()
    ax.plot(grp["x"].values, grp["y"].values, "o-", color="#D7191C", lw=2.0, ms=4, label="SHAP 分箱均值（非线性）")

    # GLM 对数线性效应（中心化对齐均值）
    coef = float(m_f_glm.params[feat])
    x_grid = np.linspace(xv.min(), xv.max(), 100)
    y_glm = coef * (x_grid - np.mean(xv)) + np.mean(yv)
    ax.plot(x_grid, y_glm, "--", color="#1F78B4", lw=1.8, label=f"Poisson GLM 线性效应 (β={coef:+.4f})")

    ax.axhline(0, color="gray", lw=0.7, ls=":")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("对数索赔频率边际贡献")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25)

plt.tight_layout()
fig.savefig(FIG_DIR / "fig06_marginal_effects.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"    ✓ 已保存 300 DPI 图：{FIG_DIR / 'fig06_marginal_effects.png'}")
print("✓ 05_shap_consistency.py 完成")
