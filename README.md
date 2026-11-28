# Hybrid Modeling of Auto Insurance Pure Premium

**基于频率—严重度分解的车险纯保费混合建模——GLM 与梯度提升树的比较及精算先验一致性检验**

> 广州大学 数据科学与大数据技术专业（数据 241）《大数据技术 II 实训》科研论文与完整可复现代码仓库。

---

## 核心发现摘要

基于法国第三方车险公开数据集 `freMTPL2`（677,991 条保单记录、26,444 条索赔记录），在同一分层 5 折交叉验证与同等预算 Optuna 调参框架下，系统比较 7 类纯保费建模范式，并提出以**对称口径 SHAP 精算先验一致性检验**作为混合架构选型准则：

| 模型 | Tweedie 偏差 (↓) | 保险 Gini (↑) | Lift@Top10% (↑) | 总赔付比 (近 1 优) | 校准斜率 | 十分位 ECE / € (↓) |
|---|---:|---:|---:|---:|---:|---:|
| 两阶段 GLM（Poisson × Gamma） | 82.6650 | 0.3324 | 3.3261 | 0.9805 | 1.1026 | **17.99** |
| Tweedie GLM（$p=1.1$） | 83.5280 | 0.3082 | 3.2758 | **0.9995** | 0.7475 | 40.46 |
| 端到端 XGBoost | 80.1757 | 0.3800 | 3.6562 | 0.8250 | 1.7658 | 33.37 |
| 端到端 LightGBM | 80.4759 | 0.3676 | 3.6503 | 0.8380 | 1.6233 | 35.65 |
| 混合 A（GLM 频 × LGB 严） | 81.8816 | 0.3646 | 3.5080 | 0.8706 | 1.7654 | 28.38 |
| **混合 B（LGB 频 × GLM 严，推荐）** | **79.7785** | **0.3857** | **3.7417** | **0.9812** | **1.1060** | **20.77** |
| 两阶段 LGB | **79.0405** | **0.4043** | **3.8038** | 0.8746 | 1.5679 | 26.52 |

- **增益来源拆解**：从两阶段 GLM 到两阶段 LightGBM 的总偏差降幅（`-3.6245`）中，单端替换频率端贡献 `-2.8865`（**79.6%**），单端替换严重度端贡献 `-0.7834`（21.6%，交互余项 `+0.0454`；顺序追加严重度端边际贡献 20.4%）。
- **对称口径 SHAP 检验**：频率端 5 个显著连续定价因子与 Poisson GLM 方向一致率 **100%（5/5）**；严重度端仅 `BM_c` 显著，其余弱信号变量下树模型拟合出强单调归因并出现方向反转（一致率 60%），从统计精度、组合校准与先验稳健性三维度共同支持「**频率用树、严重度留 GLM**」的混合建模准则。
- **5×5 重复分层稳定性**：跨 25 折，混合 B 平均 Tweedie 偏差 `79.760 ± 4.498`，显著低于两阶段 GLM 的 `82.637 ± 6.319`（折间标准差缩小 28.8%，方差缩小 49.3%）。

---

## 仓库目录结构

```text
.
├─ 代码/
│  ├─ convert_freMTPL2.R           # 从 CASdatasets 导出原始 CSV
│  ├─ 01_prepare.py                # 八项数据闸门、数据卡、5×5 分层折号、图 1
│  ├─ 02_freq_models.py            # Poisson / Quasi-Poisson / NB2 频率建模、图 2
│  ├─ 03_sev_models.py             # Gamma GLM vs 对数正态 WLS 严重度建模、图 3
│  ├─ 04_pure_premium.py           # Tweedie p 网格、Optuna 调参、7 范式 CV、图 4
│  ├─ 05_shap_consistency.py       # 对称口径 SHAP—GLM 一致性检验、图 5 & 图 6
│  ├─ 06_eval.py                   # Bootstrap 95% CI、配对检验、消融、敏感性、图 7
│  ├─ smoke_test.py                # 环境依赖自检脚本
│  ├─ requirements.txt             # Python 3.15.2 完整依赖锁定
│  └─ results/                     # 全部原始数值结果表（CSV / JSON / TXT）
└─ 论文编写/
   ├─ 图表/                     # 全部 7 张 300 DPI 出版级 PNG 图件
   └─ 投稿与附件/               # 最终提交包（.docx + .pdf + code.zip）
```

---

## 快速复现

1. 下载原始数据集 [CASdatasets](https://github.com/dutangc/CASdatasets) 中的 `freMTPL2freq.rda` 与 `freMTPL2sev.rda` 放至 `论文资料/05_数据/CASdatasets-master/data/`，运行 `Rscript 代码/convert_freMTPL2.R` 导出 CSV；
2. 安装依赖并按 `01` → `06` 顺序执行：

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r 代码/requirements.txt
.venv/Scripts/python 代码/01_prepare.py
.venv/Scripts/python 代码/02_freq_models.py
.venv/Scripts/python 代码/03_sev_models.py
.venv/Scripts/python 代码/04_pure_premium.py
.venv/Scripts/python 代码/05_shap_consistency.py
.venv/Scripts/python 代码/06_eval.py
```
