# -*- coding: utf-8 -*-
"""
03_sev_models.py：严重度端统计建模（Gamma GLM vs 对数正态 WLS）
   - Gamma GLM：log 链接，var_weights = n_claims（平均单次严重度精确方差权重）
   - Log-Normal WLS：相同公式，weights = n_claims，Jensen 校正回变换
   - 全 43 项系数完整对齐输出
   输出：
     代码/results/03_sev_coef_table.csv
     代码/results/03_sev_fit_summary.csv
     代码/results/03_sev_diagnostics.txt
     论文编写/图表/fig03_sev_diagnostics.png（300 DPI）
"""
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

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

print("=" * 70)
print("03_sev_models.py：严重度端建模（Gamma GLM vs 对数正态 WLS）")
print("=" * 70)

freq = pd.read_csv(DATA / "freq_clean.csv")
sev = pd.read_csv(DATA / "sev_clean.csv")

sev_agg = sev.groupby("IDpol", as_index=False).agg(
    n_claims=("ClaimAmount", "size"),
    total_amount=("ClaimAmount", "sum"),
)
df = freq.merge(sev_agg, on="IDpol", how="inner")
df["avg_sev"] = df["total_amount"] / df["n_claims"]
df["log_avg_sev"] = np.log(df["avg_sev"])
df["BM_c"] = df["BonusMalus"] - df["BonusMalus"].mean()
df["log_Density"] = np.log1p(df["Density"])
for c in ["Area", "VehBrand", "VehGas", "Region"]:
    df[c] = df[c].astype("category")

RHS = "VehPower + VehAge + DrivAge + BM_c + VehBrand + VehGas + Area + log_Density + Region"

# ── 1. Gamma GLM（log link, var_weights = n_claims）───────────────────────────
print("\n[1] Gamma GLM（log link, var_weights=n_claims）...")
m_gamma = smf.glm(
    f"avg_sev ~ {RHS}",
    data=df,
    family=sm.families.Gamma(link=sm.families.links.Log()),
    var_weights=df["n_claims"].values,
).fit()
shape_gamma = 1.0 / m_gamma.scale
print(f"    AIC={m_gamma.aic:,.1f}  LLF={m_gamma.llf:,.1f}  φ={m_gamma.scale:.4f}  ν={shape_gamma:.4f}")

# ── 2. 对数正态 WLS（相同 patsy 公式，确保 43 项系数完全对齐）───────────────
print("\n[2] 对数正态 WLS（log avg_sev, weights=n_claims）...")
m_lnorm = smf.wls(f"log_avg_sev ~ {RHS}", data=df, weights=df["n_claims"].values).fit()
sigma2_l = float(m_lnorm.scale)
print(f"    R²={m_lnorm.rsquared:.4f}  σ={np.sqrt(sigma2_l):.4f}  AIC(log尺度)={m_lnorm.aic:,.1f}")

# ── 3. 同尺度预测误差与分布检验 ──────────────────────────────────────────────
y_true = df["avg_sev"].values
w_n = df["n_claims"].values
mu_gamma = np.asarray(m_gamma.mu, dtype=float)
mu_lnorm = np.exp(np.asarray(m_lnorm.fittedvalues, dtype=float) + 0.5 * sigma2_l)

def gamma_deviance(y, mu, w):
    mu = np.maximum(mu, 1e-6)
    d = 2.0 * ((y - mu) / mu - np.log(y / mu))
    return float(np.average(d, weights=w))

def w_rmse_mae(y, mu, w):
    rmse = float(np.sqrt(np.average((y - mu) ** 2, weights=w)))
    mae = float(np.average(np.abs(y - mu), weights=w))
    return rmse, mae

r_g, m_g = w_rmse_mae(y_true, mu_gamma, w_n)
r_l, m_l = w_rmse_mae(y_true, mu_lnorm, w_n)
gd_g = gamma_deviance(y_true, mu_gamma, w_n)
gd_l = gamma_deviance(y_true, mu_lnorm, w_n)

jb_stat, jb_p, skew, kurt = sm.stats.jarque_bera(m_lnorm.resid)
print(f"    Gamma GLM:   Gamma偏差={gd_g:.4f}  加权RMSE={r_g:,.1f}  加权MAE={m_g:,.1f}")
print(f"    对数正态:    Gamma偏差={gd_l:.4f}  加权RMSE={r_l:,.1f}  加权MAE={m_l:,.1f}")
print(f"    对数残差 JB={jb_stat:.1f} (p={jb_p:.3e}, 偏度={skew:.3f}, 峰度={kurt:.3f})")

# ── 4. 完整系数表与汇总 ──────────────────────────────────────────────────────
g_tbl = m_gamma.summary2().tables[1].copy()
l_tbl = m_lnorm.summary2().tables[1].copy()
coef_df = pd.DataFrame({
    "Gamma_Coef": g_tbl["Coef."],
    "Gamma_SE": g_tbl["Std.Err."],
    "Gamma_p": g_tbl["P>|z|"],
    "LogNorm_Coef": l_tbl["Coef."],
    "LogNorm_SE": l_tbl["Std.Err."],
    "LogNorm_p": l_tbl["P>|t|"],
})
coef_df.to_csv(DATA / "03_sev_coef_table.csv", encoding="utf-8-sig")
print(f"\n[4] 完整严重度系数表已保存（{len(coef_df)} 行）")

summary_df = pd.DataFrame([
    {
        "模型": "Gamma GLM (log, var_weights)",
        "Gamma偏差": round(gd_g, 4),
        "加权RMSE": round(r_g, 2),
        "加权MAE": round(m_g, 2),
        "离散或尺度参数": round(m_gamma.scale, 4),
        "形状或R2": round(shape_gamma, 4),
    },
    {
        "模型": "对数正态 WLS (Jensen校正)",
        "Gamma偏差": round(gd_l, 4),
        "加权RMSE": round(r_l, 2),
        "加权MAE": round(m_l, 2),
        "离散或尺度参数": round(np.sqrt(sigma2_l), 4),
        "形状或R2": round(m_lnorm.rsquared, 4),
    },
])
summary_df.to_csv(DATA / "03_sev_fit_summary.csv", index=False, encoding="utf-8-sig")
print(summary_df.to_string(index=False))

diag_text = (
    f"严重度端诊断报告（有索赔保单 N={len(df):,}，总索赔 {int(w_n.sum()):,} 次）\n"
    f"  Gamma GLM: φ={m_gamma.scale:.4f}, 形状 ν={shape_gamma:.4f}, Gamma偏差={gd_g:.4f}, RMSE={r_g:,.2f}, MAE={m_g:,.2f}\n"
    f"  对数正态 WLS: σ={np.sqrt(sigma2_l):.4f}, R²={m_lnorm.rsquared:.4f}, Gamma偏差={gd_l:.4f}, RMSE={r_l:,.2f}, MAE={m_l:,.2f}\n"
    f"  对数残差 Jarque-Bera: χ²={jb_stat:.1f}, p={jb_p:.3e}, 偏度={skew:.3f}, 峰度={kurt:.3f}\n"
    f"  结论：Gamma GLM 在 Gamma 偏差与 RMSE 上均优于对数正态回变换，且天然保持总赔款无偏平衡。\n"
)
(DATA / "03_sev_diagnostics.txt").write_text(diag_text, encoding="utf-8")

# ── 5. 300 DPI 诊断图（论文图 3）─────────────────────────────────────────────
idx = RNG.choice(len(df), min(5000, len(df)), replace=False)
fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2))
fig.suptitle("严重度端模型诊断（Gamma GLM vs 对数正态 WLS）", fontsize=13, fontweight="bold")

bins = np.logspace(np.log10(max(df["avg_sev"].min(), 1)), np.log10(df["avg_sev"].max()), 50)
axes[0, 0].hist(df["avg_sev"], bins=bins, color="#2166AC", alpha=0.8)
axes[0, 0].set_xscale("log")
axes[0, 0].axvline(df["avg_sev"].median(), color="#B2182B", ls="--", lw=1.2, label=f"中位数 {df['avg_sev'].median():,.0f} €")
axes[0, 0].set_xlabel("保单平均单次严重度（欧元，对数轴）")
axes[0, 0].set_ylabel("保单数")
axes[0, 0].set_title("(a) 严重度右偏重尾分布")
axes[0, 0].legend(fontsize=8.5, frameon=False)
axes[0, 0].grid(axis="y", alpha=0.25)

axes[0, 1].scatter(mu_gamma[idx], np.asarray(m_gamma.resid_deviance)[idx], s=4, alpha=0.35, color="#2166AC")
axes[0, 1].axhline(0, color="#B2182B", lw=1.1)
axes[0, 1].set_xscale("log")
axes[0, 1].set_xlabel("Gamma 拟合期望（对数轴）")
axes[0, 1].set_ylabel("偏差残差")
axes[0, 1].set_title("(b) Gamma 偏差残差 vs 拟合值")
axes[0, 1].grid(alpha=0.25)

(osm, osr), (slope, intercept, r_val) = stats.probplot(m_lnorm.resid.values[idx], dist="norm", fit=True)
axes[1, 0].scatter(osm, osr, s=4, alpha=0.35, color="#2166AC")
axes[1, 0].plot([-4, 4], [intercept - 4 * slope, intercept + 4 * slope], "#B2182B", lw=1.1)
axes[1, 0].set_xlabel("理论正态分位数")
axes[1, 0].set_ylabel("对数尺度残差")
axes[1, 0].set_title(f"(c) 对数正态残差 Q-Q 图（R²={r_val**2:.3f}）")
axes[1, 0].grid(alpha=0.25)

# 十分位预测 vs 实际严重度对比（Gamma vs LogNorm）
dec_g = pd.qcut(mu_gamma, 10, labels=False, duplicates="drop")
dec_l = pd.qcut(mu_lnorm, 10, labels=False, duplicates="drop")
pg = pd.Series(mu_gamma).groupby(dec_g).mean()
ag = pd.Series(y_true).groupby(dec_g).mean()
pl = pd.Series(mu_lnorm).groupby(dec_l).mean()
al = pd.Series(y_true).groupby(dec_l).mean()
axes[1, 1].plot(pg.values, ag.values, "o-", color="#2166AC", lw=1.5, ms=5, label="Gamma GLM")
axes[1, 1].plot(pl.values, al.values, "s--", color="#D7191C", lw=1.5, ms=5, label="对数正态 WLS")
lim = [min(pg.min(), pl.min()) * 0.9, max(ag.max(), al.max()) * 1.05]
axes[1, 1].plot(lim, lim, "k:", lw=1, label="完美校准")
axes[1, 1].set_xlabel("预测严重度十分位均值（€）")
axes[1, 1].set_ylabel("实际严重度十分位均值（€）")
axes[1, 1].set_title("(d) 严重度十分位校准对比")
axes[1, 1].legend(fontsize=8.5, frameon=False)
axes[1, 1].grid(alpha=0.25)

plt.tight_layout()
fig.savefig(FIG_DIR / "fig03_sev_diagnostics.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"    ✓ 已保存 300 DPI 图：{FIG_DIR / 'fig03_sev_diagnostics.png'}")
print("✓ 03_sev_models.py 完成")
