# 指标表与审计数据

这些表由已保存的 result.json、history.csv 和 best_val_predictions.csv 汇总，不包含新的训练数据。

| 文件 | 内容 |
|---|---|
| [comparison.csv](comparison.csv) | B03 与 T01-T04 的主要验证指标、耗时和显存 |
| [error_changes.csv](error_changes.csv) | 每组相对 B03 的修正错误、新增错误和持续错误数 |
| [calibration_comparison.csv](calibration_comparison.csv) | ECE10、Binary Brier 与正确/错误样本平均置信度 |
| [per_class_comparison.csv](per_class_comparison.csv) | 猫、狗各自的 Precision、Recall、F1 |
| [curve_analysis.csv](curve_analysis.csv) | 最低验证 Loss 轮次、末轮 train-val gap、后期波动 |
| [paired_uncertainty.csv](paired_uncertainty.csv) | 配对 bootstrap 95% CI 与精确 McNemar 检验 |
| [error_case_candidates.csv](error_case_candidates.csv) | B03 与每组逐样本的修正/新增/持续错误状态和置信度 |
| [analysis_audit.json](analysis_audit.json) | 分析范围、划分和选优审计 |
| [supplemental_analysis.json](supplemental_analysis.json) | 指标定义与五组共同错误样本索引 |
