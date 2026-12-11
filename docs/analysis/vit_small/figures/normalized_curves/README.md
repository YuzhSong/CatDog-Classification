# 统一坐标范围曲线

本目录中的图片由本地脚本根据已保存的 `history.csv` 重新绘制，服务器自动导出的原始曲线保存在 `../../evidence/T01-T04` 对应实验目录中。

- `B03_normalized.png` 至 `T04_normalized.png`：每个实验单独一张图，但五张图的横轴、Loss 纵轴、Score 纵轴和学习率纵轴范围完全相同。
- `../comparison.png`：将 B03、T01、T02、T03、T04 放在同一张四宫格中，对比验证 Accuracy、验证 Loss、训练 Loss 和训练 Accuracy。
- `../comparison_validation_metrics_lr.png`：保留原先的三指标版本，对比验证 Loss、验证 Accuracy 和学习率。

这样可以直接比较曲线变化幅度；但数值结论仍应以各运行目录中的 `result.json` 和 `history.csv` 为准。
