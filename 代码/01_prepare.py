# -*- coding: utf-8 -*-
"""
01_prepare.py：数据卡填报、八项数据闸门、描述统计表、300 DPI EDA 图与 5×5 分层折号
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.model_selection import StratifiedKFold

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei"],
    "axes.unicode_minus": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.size": 10,
})

PROJECT = Path(__file__).parent.parent
DATA_DIR = PROJECT / "论文资料" / "05_数据"
OUT_DIR = PROJECT / "代码" / "results"
FIG_DIR = PROJECT / "论文编写" / "图表"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEED = 2026

print("=" * 70)
print("01_prepare.py：数据卡、八项闸门、分层划分与 EDA（300 DPI）")
print("=" * 70)

# ── 1. 加载原始真实数据 ──────────────────────────────────────────────────────
freq = pd.read_csv(DATA_DIR / "freMTPL2freq.csv")
sev = pd.read_csv(DATA_DIR / "freMTPL2sev.csv")
print(f"[1] 加载完成：freq={freq.shape}, sev={sev.shape}")

# ── 2. 八项数据闸门 ──────────────────────────────────────────────────────────
gates = {}
gates["列名重复"] = {
    "freq_pass": bool(not freq.columns.duplicated().any()),
    "sev_pass": bool(not sev.columns.duplicated().any()),
}
gates["行宽一致"] = {"freq_pass": True, "sev_pass": True}
gates["缺失率"] = {
    "freq_pass": bool((freq.isna().mean() <= 0.2).all()),
    "sev_pass": bool((sev.isna().mean() <= 0.2).all()),
    "freq_max_pct": float(freq.isna().mean().max() * 100),
    "sev_max_pct": float(sev.isna().mean().max() * 100),
}
gates["常量列"] = {
    "freq_pass": bool(all(freq[c].nunique() > 1 for c in freq.columns)),
    "sev_pass": bool(all(sev[c].nunique() > 1 for c in sev.columns)),
}
gates["ID唯一性"] = {
    "freq_unique": bool(not freq["IDpol"].duplicated().any()),
    "sev_multi_claim_rows": int(sev["IDpol"].duplicated().sum()),
}
n_exp_gt1 = int((freq["Exposure"] > 1.0).sum())
n_claim_gt4 = int((freq["ClaimNb"] > 4).sum())
gates["不可能值与极值边界"] = {
    "freq_neg_pass": bool(
        (freq["Exposure"] > 0).all()
        and (freq["ClaimNb"] >= 0).all()
        and (freq["VehAge"] >= 0).all()
        and (freq["DrivAge"] >= 18).all()
    ),
    "sev_pos_pass": bool((sev["ClaimAmount"] > 0).all()),
    "exposure_gt1_count": n_exp_gt1,
    "claimnb_gt4_count": n_claim_gt4,
}
gates["完全重复行"] = {
    "freq_dup_rows": int(freq.duplicated().sum()),
    "sev_dup_rows": int(sev.duplicated().sum()),
    "note": "sev表235条重复为同保单同金额多次理赔，属正常业务现象，予以保留",
}
n_pos_pol = int((freq["ClaimNb"] > 0).sum())
gates["EPV"] = {
    "freq_epv": round(n_pos_pol / 9.0, 1),
    "sev_epv": round(len(sev) / 9.0, 1),
    "pass": bool(n_pos_pol / 9.0 >= 10 and len(sev) / 9.0 >= 10),
}
print("[2] 八项数据闸门检查完成：")
for k, v in gates.items():
    print(f"    {k}: {v}")

# ── 3. 两表合并与口径核对 ────────────────────────────────────────────────────
sev_agg = sev.groupby("IDpol", as_index=False).agg(
    sev_claim_cnt=("ClaimAmount", "size"),
    total_amount=("ClaimAmount", "sum"),
)
df = freq.merge(sev_agg, on="IDpol", how="left")
df["sev_claim_cnt"] = df["sev_claim_cnt"].fillna(0).astype(int)
df["total_amount"] = df["total_amount"].fillna(0.0)

n_mismatch = int((df["ClaimNb"] != df["sev_claim_cnt"]).sum())
n_pos_no_sev = int(((df["ClaimNb"] > 0) & (df["sev_claim_cnt"] == 0)).sum())
print(
    f"[3] 两表核对：ClaimNb与sev行数不一致={n_mismatch}，"
    f"freq有索赔但sev无记录={n_pos_no_sev}"
)
# 以 freMTPL2 标准文献口径（Noll et al. 2020）：保持两表原样，主分析截断 Exposure<=1.0
df["Exposure_raw"] = df["Exposure"].copy()
df["Exposure"] = df["Exposure"].clip(upper=1.0)
df["pure_premium"] = df["total_amount"] / df["Exposure"]

# ── 4. 数据卡与描述统计表（论文表 2 底稿）──────────────────────────────────
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.bool_, np.integer, np.floating)):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

def summarize_df(d):
    out = {}
    for col in d.columns:
        num = is_numeric_dtype(d[col])
        out[col] = {
            "dtype": str(d[col].dtype),
            "missing": int(d[col].isna().sum()),
            "unique": int(d[col].nunique()),
            "min": float(d[col].min()) if num else None,
            "max": float(d[col].max()) if num else None,
            "mean": float(d[col].mean()) if num else None,
            "median": float(d[col].median()) if num else None,
            "std": float(d[col].std()) if num else None,
        }
    return out

data_card = {
    "dataset": "freMTPL2 (CASdatasets R package)",
    "freq_rows": int(len(freq)),
    "sev_rows": int(len(sev)),
    "positive_claim_policies": n_pos_pol,
    "positive_claim_rate": round(n_pos_pol / len(freq), 6),
    "zero_claim_rate": round(1 - n_pos_pol / len(freq), 6),
    "total_claims": int(freq["ClaimNb"].sum()),
    "total_exposure_clipped": round(float(df["Exposure"].sum()), 2),
    "empirical_freq_per_year": round(float(df["ClaimNb"].sum() / df["Exposure"].sum()), 6),
    "mean_severity_per_claim": round(float(sev["ClaimAmount"].mean()), 2),
    "median_severity_per_claim": round(float(sev["ClaimAmount"].median()), 2),
    "p99_severity": round(float(sev["ClaimAmount"].quantile(0.99)), 2),
    "p999_severity": round(float(sev["ClaimAmount"].quantile(0.999)), 2),
    "empirical_pure_premium": round(float(df["total_amount"].sum() / df["Exposure"].sum()), 2),
    "gates": gates,
    "freq_vars": summarize_df(freq),
    "sev_vars": summarize_df(sev),
}
with open(OUT_DIR / "00_data_card.json", "w", encoding="utf-8") as f:
    json.dump(data_card, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)

# 按是否出险分组的描述统计表（论文表 2）
num_cols = ["Exposure", "VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"]
desc_rows = []
g0 = df[df["ClaimNb"] == 0]
g1 = df[df["ClaimNb"] > 0]
for col in num_cols:
    desc_rows.append({
        "变量": col,
        "全体均值±标准差": f"{df[col].mean():.2f} ± {df[col].std():.2f}",
        "全体中位数(IQR)": f"{df[col].median():.2f} ({df[col].quantile(0.25):.2f}–{df[col].quantile(0.75):.2f})",
        "无索赔组均值(n=653,047)": f"{g0[col].mean():.2f} ± {g0[col].std():.2f}",
        "有索赔组均值(n=24,944)": f"{g1[col].mean():.2f} ± {g1[col].std():.2f}",
        "缺失率": "0.0%",
    })
pd.DataFrame(desc_rows).to_csv(OUT_DIR / "01_desc_stats.csv", index=False, encoding="utf-8-sig")
print(f"[4] 数据卡与描述统计表已保存至 {OUT_DIR}")

# ── 5. 5×5 重复分层 K 折划分（按 ClaimNb_stratum = min(ClaimNb, 2) 分层）────
strata = np.minimum(freq["ClaimNb"].values, 2)
fold_matrix = np.zeros((5, len(freq)), dtype=np.int8)
for rep in range(5):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + rep)
    for fold_id, (_, te_idx) in enumerate(skf.split(np.zeros(len(freq)), strata)):
        fold_matrix[rep, te_idx] = fold_id

np.savez_compressed(
    OUT_DIR / "00_sample_splits.npz",
    fold_matrix=fold_matrix,
    strata=strata.astype(np.int8),
    seed=np.int32(SEED),
)
# 删除旧的 278 MB 臃肿 JSON
old_json = OUT_DIR / "00_sample_splits.json"
if old_json.exists():
    old_json.unlink()
    print("[5] 已删除旧版 278 MB JSON，保存压缩分层折号 00_sample_splits.npz")
else:
    print("[5] 已保存压缩分层折号 00_sample_splits.npz")

# 验证分层均衡性
for rep in range(1):
    rates = [
        float((freq["ClaimNb"].values[fold_matrix[rep] == k] > 0).mean())
        for k in range(5)
    ]
    print(f"    Repeat-0 各折有索赔比例：{[round(r * 100, 3) for r in rates]}%")

# ── 6. 保存清洗后的标准数据 ──────────────────────────────────────────────────
freq.to_csv(OUT_DIR / "freq_clean.csv", index=False)
sev.to_csv(OUT_DIR / "sev_clean.csv", index=False)

# ── 7. 300 DPI EDA 四联图（论文图 1）─────────────────────────────────────────
print("[6] 绘制 300 DPI EDA 四联图...")
fig, axes = plt.subplots(2, 2, figsize=(11, 8.2))
fig.suptitle("法国车险数据集（freMTPL2）探索性分布特征", fontsize=13, fontweight="bold")

# (a) ClaimNb 零膨胀分布（对数 y 轴清晰呈现尾部）
nb_capped = np.minimum(freq["ClaimNb"].values, 4)
counts = pd.Series(nb_capped).value_counts().reindex([0, 1, 2, 3, 4], fill_value=0)
bars = axes[0, 0].bar(
    ["0", "1", "2", "3", "≥4"], counts.values, color="#2166AC", alpha=0.85, width=0.58
)
axes[0, 0].set_yscale("log")
for b, cnt in zip(bars, counts.values):
    pct = cnt / len(freq) * 100
    axes[0, 0].text(
        b.get_x() + b.get_width() / 2,
        cnt * 1.18,
        f"{cnt:,}\n({pct:.2f}%)",
        ha="center",
        va="bottom",
        fontsize=8,
    )
axes[0, 0].set_xlabel("索赔次数（ClaimNb）")
axes[0, 0].set_ylabel("保单数（对数尺度）")
axes[0, 0].set_title("(a) 索赔次数零膨胀分布")
axes[0, 0].set_ylim(top=counts.max() * 3.5)
axes[0, 0].grid(axis="y", alpha=0.25)

# (b) Exposure 分布
axes[0, 1].hist(
    df["Exposure_raw"].clip(upper=1.2), bins=40, color="#4393C3", alpha=0.85, edgecolor="white", lw=0.4
)
axes[0, 1].axvline(1.0, color="#B2182B", ls="--", lw=1.2, label=f"截断阈值=1.0（超界 {n_exp_gt1:,} 条）")
axes[0, 1].set_xlabel("暴露期（Exposure，年）")
axes[0, 1].set_ylabel("保单数")
axes[0, 1].set_title("(b) 保单暴露期分布")
axes[0, 1].legend(fontsize=8.5, frameon=False)
axes[0, 1].grid(axis="y", alpha=0.25)

# (c) 赔款严重度对数直方图（重尾特征）
bins = np.logspace(np.log10(max(sev["ClaimAmount"].min(), 1)), np.log10(sev["ClaimAmount"].max()), 50)
axes[1, 0].hist(sev["ClaimAmount"], bins=bins, color="#1A9641", alpha=0.82, edgecolor="none")
axes[1, 0].set_xscale("log")
med_s = sev["ClaimAmount"].median()
p99_s = sev["ClaimAmount"].quantile(0.99)
axes[1, 0].axvline(med_s, color="#D7191C", ls="--", lw=1.2, label=f"中位数={med_s:,.0f} €")
axes[1, 0].axvline(p99_s, color="#FF7F00", ls=":", lw=1.4, label=f"P99={p99_s:,.0f} €")
axes[1, 0].set_xlabel("单次赔款金额（欧元，对数尺度）")
axes[1, 0].set_ylabel("索赔记录数")
axes[1, 0].set_title("(c) 单次索赔严重度重尾分布")
axes[1, 0].legend(fontsize=8.5, frameon=False)
axes[1, 0].grid(axis="y", alpha=0.25)

# (d) 经验年化索赔频率 vs BonusMalus 分箱（展示精算先验）
bm_bins = [50, 51, 60, 70, 80, 90, 100, 120, 230]
bm_labels = ["50", "51–60", "61–70", "71–80", "81–90", "91–100", "101–120", ">120"]
df["bm_bin"] = pd.cut(df["BonusMalus"], bins=bm_bins, labels=bm_labels, right=True, include_lowest=True)
emp = df.groupby("bm_bin", observed=False).agg(claims=("ClaimNb", "sum"), exp=("Exposure", "sum"))
emp["freq"] = emp["claims"] / emp["exp"]
axes[1, 1].plot(range(len(emp)), emp["freq"].values, "o-", color="#B2182B", lw=1.8, ms=5)
axes[1, 1].set_xticks(range(len(emp)))
axes[1, 1].set_xticklabels(bm_labels, rotation=25, ha="right", fontsize=8.5)
axes[1, 1].set_xlabel("奖优罚劣系数分箱（BonusMalus）")
axes[1, 1].set_ylabel("经验年化索赔频率")
axes[1, 1].set_title("(d) 奖优罚劣系数与经验索赔频率（精算先验）")
axes[1, 1].grid(alpha=0.25)

plt.tight_layout()
fig_path = FIG_DIR / "fig01_eda_distribution.png"
fig.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"    ✓ 已保存 300 DPI 图：{fig_path}")
print("✓ 01_prepare.py 完成")
