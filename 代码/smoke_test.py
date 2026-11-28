# -*- coding: utf-8 -*-
"""环境冒烟测试：逐项验证 A–E 五组依赖是否真的可用。

运行：.venv\\Scripts\\python.exe tools\\smoke_test.py
输出：逐项 PASS/FAIL 与关键数字；同时生成一张中文图验证字体不缺字。
"""
import os
import sys
import traceback

import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "smoke_output")
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(2026)

results = []


def check(name):
    def deco(fn):
        try:
            detail = fn()
            results.append((name, "PASS", detail))
        except Exception as exc:  # noqa: BLE001
            results.append((name, "FAIL", f"{type(exc).__name__}: {exc}"))
            traceback.print_exc()
        return fn
    return deco


# ---------- 构造一份仿 freMTPL2 的小数据 ----------
def make_insurance(n=4000):
    rng = np.random.default_rng(7)
    df = pd.DataFrame({
        "IDpol": np.arange(1, n + 1),
        "Exposure": np.clip(rng.gamma(9, 1 / 9, n), 0.01, 1.0),
        "VehAge": rng.integers(0, 20, n),
        "DrivAge": rng.integers(18, 85, n),
        "BonusMalus": np.clip(rng.normal(60, 15, n), 50, 150).round(),
        "VehPower": rng.integers(4, 16, n),
        "Area": rng.choice(list("ABCDEF"), n),
    })
    eta = (-2.2 + 0.02 * df["VehAge"] - 0.01 * df["DrivAge"]
           + 0.012 * (df["BonusMalus"] - 60) + 0.03 * df["VehPower"])
    lam = np.exp(eta) * df["Exposure"]
    df["ClaimNb"] = rng.poisson(lam)
    sev_mu = np.exp(8.0 + 0.04 * df["VehAge"])
    amt = np.where(df["ClaimNb"] > 0,
                   rng.gamma(shape=2.0, scale=sev_mu / 2.0) * df["ClaimNb"], 0.0)
    df["ClaimAmount"] = amt.round(2)
    df["PurePremium"] = np.where(df["Exposure"] > 0, df["ClaimAmount"] / df["Exposure"], 0.0)
    return df


DATA = make_insurance()


@check("statsmodels · Poisson GLM（offset=log Exposure）")
def _poisson():
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    d = DATA.copy()
    m = smf.glm("ClaimNb ~ VehAge + DrivAge + BonusMalus + VehPower + C(Area)",
                data=d, family=sm.families.Poisson(),
                offset=np.log(d["Exposure"])).fit()
    assert m.params.notna().all()
    return f"AIC={m.aic:.1f} df_resid={int(m.df_resid)} mu={m.mu.mean():.4f}"


@check("statsmodels · 过离散检验（Pearson χ²/df 与辅助回归）")
def _overdisp():
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    d = DATA.copy()
    m = smf.glm("ClaimNb ~ VehAge + DrivAge + BonusMalus + C(Area)",
                data=d, family=sm.families.Poisson(),
                offset=np.log(d["Exposure"])).fit()
    pearson = float(np.sum(m.resid_pearson ** 2) / m.df_resid)
    # 辅助回归：((y-mu)^2 - y) / mu 对 mu 回归，斜率显著即过离散
    y, mu = np.asarray(d["ClaimNb"]), np.asarray(m.mu)
    z = ((y - mu) ** 2 - y) / mu
    aux = sm.OLS(z, sm.add_constant(mu)).fit()
    return f"chi2/df={pearson:.3f}  aux_slope={aux.params[1]:.4f} p={aux.pvalues[1]:.3g}"


@check("statsmodels · 负二项 GLM")
def _nb():
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    d = DATA.copy()
    m = smf.negativebinomial("ClaimNb ~ VehAge + DrivAge + BonusMalus + C(Area)",
                             data=d, offset=np.log(d["Exposure"])).fit(disp=0)
    return f"alpha={m.params['alpha']:.4f} AIC={m.aic:.1f}"


@check("statsmodels · Zero-Inflated Poisson")
def _zip():
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    d = DATA.copy()
    m = smf.glm("ClaimNb ~ VehAge + DrivAge", data=d,
                family=sm.families.Poisson(), offset=np.log(d["Exposure"])).fit()
    X = sm.add_constant(d[["VehAge", "DrivAge"]].values)
    mz = sm.ZeroInflatedPoisson(d["ClaimNb"].values, X, exog_infl=X, inflation="logit").fit(disp=0)
    return f"LLF={mz.llf:.1f}  p_zero={1 / (1 + np.exp(-mz.params[0])):.3f}"


@check("statsmodels · Gamma GLM + Tweedie GLM（p 用 profile 网格选）")
def _gamma_tweedie():
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    sev = DATA[DATA["ClaimNb"] > 0].copy()
    sev["avg_sev"] = sev["ClaimAmount"] / sev["ClaimNb"]
    g = smf.glm("avg_sev ~ VehAge + DrivAge + BonusMalus",
                data=sev, family=sm.families.Gamma(link=sm.families.links.Log())).fit()
    d = DATA.copy()
    best = None
    for p in (1.3, 1.5, 1.7, 1.9):
        m = smf.glm("ClaimAmount ~ VehAge + DrivAge + BonusMalus", data=d,
                    family=sm.families.Tweedie(var_power=p, link=sm.families.links.Log()),
                    offset=np.log(d["Exposure"])).fit()
        if best is None or m.aic < best[1]:
            best = (p, m.aic)
    return f"gamma_AIC={g.aic:.1f}  tweedie_best_p={best[0]} AIC={best[1]:.1f}"


@check("xgboost · 训练 + Tweedie 目标")
def _xgb():
    import xgboost as xgb
    d = DATA.copy()
    X = pd.get_dummies(d[["VehAge", "DrivAge", "BonusMalus", "VehPower", "Area"]],
                       columns=["Area"]).astype(float)
    y = d["ClaimAmount"].values / d["Exposure"].values
    dtrain = xgb.DMatrix(X, label=y)
    bst = xgb.train({"objective": "reg:tweedie", "tweedie_variance_power": 1.5,
                     "max_depth": 3, "eta": 0.1, "seed": 2026, "verbosity": 0},
                    dtrain, num_boost_round=30)
    pred = bst.predict(dtrain)
    return f"xgb={xgb.__version__} pred_mean={pred.mean():.2f}"


@check("lightgbm · 训练 + tweedie 目标")
def _lgb():
    import lightgbm as lgb
    d = DATA.copy()
    X = pd.get_dummies(d[["VehAge", "DrivAge", "BonusMalus", "VehPower", "Area"]],
                       columns=["Area"]).astype(float)
    y = d["ClaimAmount"].values / d["Exposure"].values
    ds = lgb.Dataset(X, label=y)
    bst = lgb.train({"objective": "tweedie", "tweedie_variance_power": 1.5,
                     "verbosity": -1, "seed": 2026, "num_leaves": 15},
                    ds, num_boost_round=30)
    pred = bst.predict(X)
    return f"lgb={lgb.__version__} pred_mean={pred.mean():.2f}"


@check("shap · TreeExplainer 与全局重要性")
def _shap():
    import shap
    import xgboost as xgb
    d = DATA.copy()
    X = pd.get_dummies(d[["VehAge", "DrivAge", "BonusMalus", "VehPower", "Area"]],
                       columns=["Area"]).astype(float)
    y = d["ClaimAmount"].values / d["Exposure"].values
    bst = xgb.train({"objective": "reg:tweedie", "tweedie_variance_power": 1.5,
                     "max_depth": 3, "seed": 2026, "verbosity": 0},
                    xgb.DMatrix(X, label=y), num_boost_round=20)
    expl = shap.TreeExplainer(bst)
    sv = expl.shap_values(X.iloc[:200])
    mean_abs = np.abs(sv).mean(axis=0)
    top = X.columns[int(np.argmax(mean_abs))]
    return f"shap={shap.__version__} shape={sv.shape} top={top}"


@check("optuna · 三 trial 调参")
def _optuna():
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def obj(trial):
        x = trial.suggest_float("x", -3, 3)
        y = trial.suggest_int("y", 1, 5)
        return (x - 1.2) ** 2 + (y - 3) ** 2

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=2026))
    study.optimize(obj, n_trials=3)
    return f"optuna={optuna.__version__} best={study.best_params}"


@check("tableone · 描述统计三线表底稿")
def _tableone():
    from tableone import TableOne
    d = DATA.copy()
    d["is_zero"] = (d["ClaimNb"] == 0).astype(int)
    t = TableOne(d, columns=["VehAge", "DrivAge", "BonusMalus"],
                 categorical=[], groupby="is_zero", pval=False)
    out = t.tableone
    return f"tableone rows={len(out)} cols={len(out.columns)}"


@check("imbalanced-learn · SMOTE（Plan B 备用）")
def _imblearn():
    from imblearn.over_sampling import SMOTE
    X = RNG.normal(size=(400, 5))
    y = (RNG.random(400) < 0.1).astype(int)
    Xr, yr = SMOTE(random_state=2026).fit_resample(X, y)
    return f"before={np.bincount(y).tolist()} after={np.bincount(yr).tolist()}"


@check("arch · 多模型比较检验（SPA 可用性）")
def _arch():
    import arch
    from arch.bootstrap import SPA
    bench = RNG.normal(size=(200, 1))
    models = RNG.normal(size=(200, 2))
    spa = SPA(bench, models, reps=50, seed=2026)
    spa.compute()
    return f"arch={arch.__version__} pvalue={float(spa.pvalues.iloc[0]):.3f}"


@check("matplotlib · 中文渲染（不出现方框）")
def _cjk_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    cands = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "SimSun"]
    avail = {f.name for f in font_manager.fontManager.ttflist}
    picked = next((c for c in cands if c in avail), None)
    if picked is None:
        raise RuntimeError(f"未找到中文字体，可用字体数={len(avail)}")
    plt.rcParams["font.sans-serif"] = [picked]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(4, 2.4), dpi=150)
    ax.hist(DATA["ClaimNb"], bins=6)
    ax.set_title("索赔次数分布（中文测试）")
    ax.set_xlabel("索赔次数")
    ax.set_ylabel("保单数")
    path = os.path.join(OUT, "cjk_test.png")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    glyphs = [ord(c) for c in "索赔次数分布"]
    return f"font={picked} out={path} glyph_ok={all(g > 127 for g in glyphs)}"


print("=" * 66)
for name, status, detail in results:
    print(f"[{status}] {name}\n         {detail}")
print("=" * 66)
fail = sum(1 for _, s, _ in results if s == "FAIL")
print(f"合计 {len(results)} 项，通过 {len(results) - fail}，失败 {fail}")
sys.exit(1 if fail else 0)
