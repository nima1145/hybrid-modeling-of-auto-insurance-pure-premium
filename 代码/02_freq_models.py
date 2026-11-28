# -*- coding: utf-8 -*-
"""
02_freq_models.py：频率端统计建模与过离散/零膨胀检验
   Step 1 ─ Poisson GLM（offset = log Exposure）
   Step 2 ─ 过离散检验（Pearson χ²/df + Cameron-Trivedi 1990 无截距辅助回归）
   Step 3 ─ Quasi-Poisson GLM（SE 乘 √φ 校正，统计显著性前后对照）
   Step 4 ─ 负二项 GLM（NB2，Profile 似然网格精确估计 α，避免发散）+ LRT
   Step 5 ─ 零膨胀检验（Vuong 统计量）
   输出：
     代码/results/02_freq_coef_table.csv
     代码/results/02_freq_fit_summary.csv
     代码/results/02_overdispersion.txt
     论文编写/图表/fig02_freq_residuals.png（300 DPI）
"""
import math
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
print("02_freq_models.py：频率端统计建模（Poisson / Quasi-Poisson / NB2）")
print("=" * 70)

freq = pd.read_csv(DATA / "freq_clean.csv")
freq["Exposure"] = freq["Exposure"].clip(upper=1.0)
freq["log_Exposure"] = np.log(freq["Exposure"])
freq["log_Density"] = np.log1p(freq["Density"])
freq["BM_c"] = freq["BonusMalus"] - freq["BonusMalus"].mean()
for c in ["Area", "VehBrand", "VehGas", "Region"]:
    freq[c] = freq[c].astype("category")

FORMULA = (
    "ClaimNb ~ VehPower + VehAge + DrivAge + BM_c + VehBrand"
    " + VehGas + Area + log_Density + Region"
)

# ── 1. Poisson GLM ────────────────────────────────────────────────────────────
print("\n[1] Poisson GLM...")
m_pois = smf.glm(
    FORMULA, data=freq, family=sm.families.Poisson(), offset=freq["log_Exposure"]
).fit()
print(f"    AIC={m_pois.aic:,.1f}  BIC={m_pois.bic_llf:,.1f}  LLF={m_pois.llf:,.1f}  Deviance={m_pois.deviance:,.1f}")

# ── 2. 过离散检验（Pearson χ²/df + Cameron-Trivedi 1990 无截距辅助回归）─────
print("\n[2] 过离散检验...")
y = freq["ClaimNb"].values.astype(float)
mu = np.asarray(m_pois.mu, dtype=float)
pearson_chi2 = float(np.sum(m_pois.resid_pearson ** 2))
df_resid = float(m_pois.df_resid)
phi = pearson_chi2 / df_resid

# Cameron-Trivedi (1990): z_i = ((y_i - mu_i)^2 - y_i) / mu_i
# 线性方差 V(Y)=mu + c*mu => 无截距回归 z ~ 1 (即检验 mean(z) = 0)
# 二次方差 V(Y)=mu + alpha*mu^2 => 无截距回归 z ~ mu
z = ((y - mu) ** 2 - y) / np.maximum(mu, 1e-12)
ct_lin = sm.OLS(z, np.ones((len(z), 1))).fit()
ct_quad = sm.OLS(z, mu.reshape(-1, 1)).fit()

print(f"    Pearson χ²/df = {phi:.4f} (√φ = {np.sqrt(phi):.4f})")
print(f"    CT-线性方差 (NB1): c = {ct_lin.params[0]:.4f}, t = {ct_lin.tvalues[0]:.2f}, p = {ct_lin.pvalues[0]:.4e}")
print(f"    CT-二次方差 (NB2): α = {ct_quad.params[0]:.4f}, t = {ct_quad.tvalues[0]:.2f}, p = {ct_quad.pvalues[0]:.4e}")

# ── 3. Quasi-Poisson（SE 乘以 √φ，统计显著性前后对照）─────────────────────────
print("\n[3] Quasi-Poisson 校正...")
pois_tbl = m_pois.summary2().tables[1].copy()
qp_se = pois_tbl["Std.Err."] * np.sqrt(phi)
qp_z = pois_tbl["Coef."] / qp_se
qp_p = pd.Series(2 * stats.norm.sf(np.abs(qp_z)), index=pois_tbl.index)

n_sig_pois = int((pois_tbl["P>|z|"].iloc[1:] < 0.05).sum())
n_sig_qp = int((qp_p.iloc[1:] < 0.05).sum())
print(f"    α=0.05 显著项（不含截距）：Poisson={n_sig_pois}/{len(pois_tbl)-1} → Quasi-Poisson={n_sig_qp}/{len(pois_tbl)-1}")

# ── 4. 负二项 GLM（NB2，Profile 对数似然网格估计最优 α）──────────────────────
print("\n[4] 负二项 GLM（Profile 似然网格估计 α）...")
def nb2_llf(y_vec, mu_vec, alpha):
    # 精确 NB2 对数似然：r = 1/alpha
    r = 1.0 / alpha
    from scipy.special import gammaln
    ll = (
        gammaln(y_vec + r)
        - gammaln(r)
        - gammaln(y_vec + 1.0)
        + r * np.log(r / (r + mu_vec))
        + y_vec * np.log(mu_vec / (r + mu_vec))
    )
    return float(np.sum(ll))

grid_coarse = [0.2, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
best_a, best_ll, best_m = None, -np.inf, None
for a in grid_coarse:
    m_tmp = smf.glm(
        FORMULA,
        data=freq,
        family=sm.families.NegativeBinomial(alpha=a),
        offset=freq["log_Exposure"],
    ).fit()
    ll = nb2_llf(y, np.asarray(m_tmp.mu), a)
    if ll > best_ll:
        best_a, best_ll, best_m = a, ll, m_tmp

# 局部细网格精搜
grid_fine = np.linspace(max(0.05, best_a - 0.4), best_a + 0.4, 9)
for a in grid_fine:
    m_tmp = smf.glm(
        FORMULA,
        data=freq,
        family=sm.families.NegativeBinomial(alpha=float(a)),
        offset=freq["log_Exposure"],
    ).fit()
    ll = nb2_llf(y, np.asarray(m_tmp.mu), float(a))
    if ll > best_ll:
        best_a, best_ll, best_m = float(a), ll, m_tmp

m_nb = best_m
k_params = len(m_nb.params) + 1  # 含离散参数 alpha
nb_aic = -2 * best_ll + 2 * k_params
nb_bic = -2 * best_ll + k_params * np.log(len(freq))
lrt_stat = 2 * (best_ll - m_pois.llf)
lrt_p = float(stats.chi2.sf(lrt_stat, df=1))
print(f"    最优 α = {best_a:.4f}  LLF = {best_ll:,.1f}  AIC = {nb_aic:,.1f}  BIC = {nb_bic:,.1f}")
print(f"    LRT(NB2 vs Poisson): χ²(1) = {lrt_stat:,.2f}, p = {lrt_p:.4e}")

nb_tbl = m_nb.summary2().tables[1].copy()
n_sig_nb = int((nb_tbl["P>|z|"].iloc[1:] < 0.05).sum())
print(f"    α=0.05 显著项（不含截距）：NB2={n_sig_nb}/{len(nb_tbl)-1}")

# ── 5. 零膨胀检验（Vuong 统计量，ZIP vs Poisson）────────────────────────────
print("\n[5] 零膨胀检验（Vuong 统计量）...")
obs_zero = float((y == 0).mean())
pois_zero = float(np.exp(-mu).mean())
pi_est = max(0.0, (obs_zero - pois_zero) / (1.0 - pois_zero))
from scipy.special import gammaln
ll_pois_i = -mu + y * np.log(np.maximum(mu, 1e-12)) - gammaln(y + 1.0)
ll_zip_i = np.where(
    y == 0,
    np.log(pi_est + (1.0 - pi_est) * np.exp(-mu)),
    np.log(max(1.0 - pi_est, 1e-12)) + ll_pois_i,
)
diff_i = ll_zip_i - ll_pois_i
vuong_stat = float(diff_i.mean() / (diff_i.std(ddof=1) / np.sqrt(len(y))))
print(f"    观测零比例={obs_zero:.4f}  Poisson预测零比例={pois_zero:.4f}  超额零π̂={pi_est:.4f}")
print(f"    Vuong(ZIP vs Poisson) = {vuong_stat:.4f}")

# ── 6. 汇总表与系数表落盘 ────────────────────────────────────────────────────
od_report = (
    f"频率端过离散与零膨胀检验报告（N={len(freq):,}）\n"
    f"  Pearson χ²/df = {phi:.4f}（√φ = {np.sqrt(phi):.4f}）\n"
    f"  Cameron-Trivedi 线性方差检验 (NB1)：c = {ct_lin.params[0]:.4f}, t = {ct_lin.tvalues[0]:.2f}, p = {ct_lin.pvalues[0]:.4e}\n"
    f"  Cameron-Trivedi 二次方差检验 (NB2)：α = {ct_quad.params[0]:.4f}, t = {ct_quad.tvalues[0]:.2f}, p = {ct_quad.pvalues[0]:.4e}\n"
    f"  NB2 Profile 似然最优 α = {best_a:.4f}, LRT χ²(1) = {lrt_stat:,.2f}, p = {lrt_p:.4e}\n"
    f"  显著性变化（p<0.05，不含截距）：Poisson={n_sig_pois} → Quasi-Poisson={n_sig_qp} → NB2={n_sig_nb}\n"
    f"  零膨胀 Vuong 统计量 = {vuong_stat:.4f}（观测零={obs_zero:.4f} vs Poisson预测零={pois_zero:.4f}）\n"
)
(DATA / "02_overdispersion.txt").write_text(od_report, encoding="utf-8")

fit_df = pd.DataFrame([
    {
        "模型": "Poisson GLM",
        "AIC": round(m_pois.aic, 2),
        "BIC": round(m_pois.bic_llf, 2),
        "LLF": round(m_pois.llf, 2),
        "Deviance": round(m_pois.deviance, 2),
        "离散参数": 1.0,
        "显著项数(p<0.05)": n_sig_pois,
        "LRT_vs_Pois": np.nan,
    },
    {
        "模型": "Quasi-Poisson GLM",
        "AIC": np.nan,
        "BIC": np.nan,
        "LLF": round(m_pois.llf, 2),
        "Deviance": round(m_pois.deviance, 2),
        "离散参数": round(phi, 4),
        "显著项数(p<0.05)": n_sig_qp,
        "LRT_vs_Pois": np.nan,
    },
    {
        "模型": "负二项 GLM (NB2)",
        "AIC": round(nb_aic, 2),
        "BIC": round(nb_bic, 2),
        "LLF": round(best_ll, 2),
        "Deviance": round(m_nb.deviance, 2),
        "离散参数": round(best_a, 4),
        "显著项数(p<0.05)": n_sig_nb,
        "LRT_vs_Pois": round(lrt_stat, 2),
    },
])
fit_df.to_csv(DATA / "02_freq_fit_summary.csv", index=False, encoding="utf-8-sig")

coef_df = pd.DataFrame({
    "Pois_Coef": pois_tbl["Coef."],
    "Pois_SE": pois_tbl["Std.Err."],
    "Pois_p": pois_tbl["P>|z|"],
    "QP_SE": qp_se,
    "QP_p": qp_p,
    "NB2_Coef": nb_tbl["Coef."],
    "NB2_SE": nb_tbl["Std.Err."],
    "NB2_p": nb_tbl["P>|z|"],
})
coef_df.to_csv(DATA / "02_freq_coef_table.csv", encoding="utf-8-sig")
print("\n[6] 拟合汇总：")
print(fit_df.to_string(index=False))

# ── 7. 300 DPI 残差诊断四联图（论文图 2）────────────────────────────────────
print("\n[7] 绘制 300 DPI 频率端诊断图...")
idx = RNG.choice(len(freq), 6000, replace=False)
resid_p = np.asarray(m_pois.resid_pearson)
resid_d = np.asarray(m_pois.resid_deviance)

fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2))
fig.suptitle("频率端广义线性模型残差与拟合诊断", fontsize=13, fontweight="bold")

axes[0, 0].scatter(mu[idx], resid_p[idx], s=4, alpha=0.35, color="#2166AC")
axes[0, 0].axhline(0, color="#B2182B", lw=1.1)
axes[0, 0].set_xlabel("拟合期望索赔次数 μ̂")
axes[0, 0].set_ylabel("Pearson 残差")
axes[0, 0].set_title("(a) Pearson 残差 vs 拟合值")
axes[0, 0].set_xlim(left=0)
axes[0, 0].grid(alpha=0.25)

(osm, osr), _ = stats.probplot(resid_d[idx], dist="norm", fit=True)
axes[0, 1].scatter(osm, osr, s=4, alpha=0.35, color="#2166AC")
axes[0, 1].plot([-4, 4], [-4, 4], "#B2182B", lw=1.1)
axes[0, 1].set_xlabel("理论标准正态分位数")
axes[0, 1].set_ylabel("偏差残差")
axes[0, 1].set_title("(b) 偏差残差 Q-Q 图")
axes[0, 1].grid(alpha=0.25)

axes[1, 0].scatter(mu[idx], np.sqrt(np.abs(resid_p[idx])), s=4, alpha=0.35, color="#2166AC")
axes[1, 0].set_xlabel("拟合期望索赔次数 μ̂")
axes[1, 0].set_ylabel("√|Pearson 残差|")
axes[1, 0].set_title("(c) Scale-Location 异方差检验图")
axes[1, 0].set_xlim(left=0)
axes[1, 0].grid(alpha=0.25)

# 观测 vs Poisson vs NB2 索赔次数拟合对比（k=0,1,2,3）
max_k = 3
obs_c = np.array([(y == k).mean() for k in range(max_k + 1)])
pois_c = np.array([(np.exp(-mu) * (mu ** k) / math.factorial(k)).mean() for k in range(max_k + 1)])
mu_nb = np.asarray(m_nb.mu, dtype=float)
r_nb = 1.0 / best_a
nb_c = np.array([
    np.exp(
        gammaln(k + r_nb) - gammaln(r_nb) - gammaln(k + 1)
        + r_nb * np.log(r_nb / (r_nb + mu_nb))
        + k * np.log(mu_nb / (r_nb + mu_nb))
    ).mean()
    for k in range(max_k + 1)
])

x = np.arange(max_k + 1)
w = 0.25
axes[1, 1].bar(x - w, obs_c, width=w, label="观测比例", color="#1A9641", alpha=0.85)
axes[1, 1].bar(x, pois_c, width=w, label="Poisson 拟合", color="#2166AC", alpha=0.85)
axes[1, 1].bar(x + w, nb_c, width=w, label=f"NB2 拟合 (α={best_a:.2f})", color="#D7191C", alpha=0.85)
axes[1, 1].set_yscale("log")
axes[1, 1].set_xticks(x)
axes[1, 1].set_xticklabels([str(k) for k in range(max_k + 1)])
axes[1, 1].set_xlabel("索赔次数 k")
axes[1, 1].set_ylabel("保单占比（对数尺度）")
axes[1, 1].set_title("(d) 观测与模型拟合计数分布对比")
axes[1, 1].legend(fontsize=8.5, frameon=False)
axes[1, 1].grid(axis="y", alpha=0.25)

plt.tight_layout()
fig.savefig(FIG_DIR / "fig02_freq_residuals.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"    ✓ 已保存 300 DPI 图：{FIG_DIR / 'fig02_freq_residuals.png'}")
print("✓ 02_freq_models.py 完成")
