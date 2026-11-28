# 车险纯保费频率—严重度混合建模复现代码包

对应论文：《基于频率—严重度分解的车险纯保费混合建模——GLM 与梯度提升树的比较及精算先验一致性检验》（广州大学 数据241 大数据技术 II 实训）。

## 1. 运行环境

- Python 3.15.2（见 `env_info.txt`，完整依赖锁定见 `requirements.txt`）
- R 4.6.2（仅 `convert_freMTPL2.R` 用于从 `CASdatasets` 导出原始 CSV）

创建隔离环境并安装依赖：

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 2. 数据获取与放置路径

原始数据采用开源精算数据包 [CASdatasets](https://github.com/dutangc/CASdatasets) 中的 `freMTPL2freq.rda` 与 `freMTPL2sev.rda`（677,991 条保单、26,444 条索赔记录）。

1. 下载 `CASdatasets-master` 并放置于 `论文资料/05_数据/CASdatasets-master/`；
2. 运行 `Rscript 代码/convert_freMTPL2.R`，在 `论文资料/05_数据/` 下生成 `freMTPL2freq.csv` 与 `freMTPL2sev.csv`。

## 3. 一键复现顺序（固定随机种子 `SEED = 2026`）

```powershell
.\.venv\Scripts\python.exe 代码\01_prepare.py          # 八项数据闸门、数据卡、5×5 分层折号、图 1
.\.venv\Scripts\python.exe 代码\02_freq_models.py      # Poisson / Quasi-Poisson / NB2 频率建模、过离散与零膨胀检验、图 2
.\.venv\Scripts\python.exe 代码\03_sev_models.py       # Gamma GLM vs 对数正态 WLS 严重度建模、图 3
.\.venv\Scripts\python.exe 代码\04_pure_premium.py     # Tweedie p 网格、Optuna 同预算调参、7 范式分层 5 折 CV、图 4
.\.venv\Scripts\python.exe 代码\05_shap_consistency.py # 频率端与严重度端对称口径 SHAP 一致性检验、图 5 & 图 6
.\.venv\Scripts\python.exe 代码\06_eval.py             # Poisson Bootstrap 95% CI、配对检验、消融、敏感性、5×5 稳定性、图 7
```

## 4. 目录与结果文件对照

- `results/`：全部原始数值输出（CSV / JSON / TXT），正文表 1–表 8 每个数字均可逐行溯源；
- `../论文编写/图表/`：全部 7 张 300 DPI 出版级 PNG 图件。
