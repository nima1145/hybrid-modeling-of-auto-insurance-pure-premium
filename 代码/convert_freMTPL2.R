# convert_freMTPL2.R
# 把 CASdatasets 仓库里的 .rda 文件转成 CSV
# 用法：Rscript convert_freMTPL2.R

repo_data  <- "C:/Users/ASUS/Desktop/机器学习/论文资料/05_数据/CASdatasets-master/data"
out_dir    <- "C:/Users/ASUS/Desktop/机器学习/论文资料/05_数据"

# ── 频率表 ────────────────────────────────────────────────────────────────────
cat("正在读取 freMTPL2freq.rda ...\n")
load(file.path(repo_data, "freMTPL2freq.rda"))   # 把 freMTPL2freq 对象载入环境
cat(sprintf("  行数: %d  列数: %d\n", nrow(freMTPL2freq), ncol(freMTPL2freq)))
cat(sprintf("  列名: %s\n", paste(names(freMTPL2freq), collapse=", ")))

out_freq <- file.path(out_dir, "freMTPL2freq.csv")
write.csv(freMTPL2freq, out_freq, row.names=FALSE, fileEncoding="UTF-8")
cat(sprintf("  → 已写出: %s  (%s bytes)\n\n", out_freq, file.size(out_freq)))

# ── 严重度表 ──────────────────────────────────────────────────────────────────
cat("正在读取 freMTPL2sev.rda ...\n")
load(file.path(repo_data, "freMTPL2sev.rda"))    # 把 freMTPL2sev 对象载入环境
cat(sprintf("  行数: %d  列数: %d\n", nrow(freMTPL2sev), ncol(freMTPL2sev)))
cat(sprintf("  列名: %s\n", paste(names(freMTPL2sev), collapse=", ")))

out_sev <- file.path(out_dir, "freMTPL2sev.csv")
write.csv(freMTPL2sev, out_sev, row.names=FALSE, fileEncoding="UTF-8")
cat(sprintf("  → 已写出: %s  (%s bytes)\n\n", out_sev, file.size(out_sev)))

# ── 快速完整性核查 ─────────────────────────────────────────────────────────────
cat("=== 完整性核查 ===\n")
cat(sprintf("  freMTPL2freq - IDpol 重复: %s\n",
            ifelse(any(duplicated(freMTPL2freq$IDpol)), "有（警告）", "无")))
cat(sprintf("  freMTPL2freq - Exposure 范围: [%.4f, %.4f]\n",
            min(freMTPL2freq$Exposure), max(freMTPL2freq$Exposure)))
cat(sprintf("  freMTPL2freq - Exposure > 1 的记录数: %d\n",
            sum(freMTPL2freq$Exposure > 1)))
cat(sprintf("  freMTPL2freq - ClaimNb 分布: 0=%d  1=%d  2=%d  >=3=%d\n",
            sum(freMTPL2freq$ClaimNb == 0), sum(freMTPL2freq$ClaimNb == 1),
            sum(freMTPL2freq$ClaimNb == 2), sum(freMTPL2freq$ClaimNb >= 3)))
cat(sprintf("  freMTPL2freq - 索赔保单占比: %.2f%%\n",
            100 * mean(freMTPL2freq$ClaimNb > 0)))

cat(sprintf("  freMTPL2sev  - ClaimAmount 范围: [%.2f, %.2f]  均值: %.2f  中位: %.2f\n",
            min(freMTPL2sev$ClaimAmount), max(freMTPL2sev$ClaimAmount),
            mean(freMTPL2sev$ClaimAmount), median(freMTPL2sev$ClaimAmount)))
cat(sprintf("  freMTPL2sev  - IDpol 在 freq 表中全覆盖: %s\n",
            ifelse(all(freMTPL2sev$IDpol %in% freMTPL2freq$IDpol), "是", "否（警告）")))

cat("\n✓ 转换完成\n")
