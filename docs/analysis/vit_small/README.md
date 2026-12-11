# ViT-Small 四组调参实验与结果分析

负责人：王笑颜。本目录记录 CIFAR-10 猫狗二分类任务的 ViT-Small 四组单因素调参实验；原始标签 cat=3 映射为 0，dog=5 映射为 1。

## 目录导航

| 目录 | 内容 |
|---|---|
| [reports](reports/) | 实验总报告、四组分析、模型原理、配置 review、错例与方法说明 |
| [tables](tables/) | 指标对比、逐样本变化、审计和补充统计表 |
| [figures](figures/) | comparison、校准图与统一坐标曲线 |
| [evidence](evidence/) | 服务器原始导出、每组训练/评估材料、过程截图和运行记录 |

推荐阅读顺序：先看本页结论，再读 [四组实验分析](reports/experiments/)，然后按需查看 [错例和校准分析](reports/ERROR_CASES.md)、[配对不确定性分析](reports/PAIRED_UNCERTAINTY.md) 与 [模型原理](reports/MODEL_PRINCIPLES.md)。

## 实验条件与对照

- 固定划分：seed=42；训练集 8,000 张、验证集 2,000 张、独立测试集 2,000 张。
- 本阶段只使用验证集选优，没有查看或使用测试集指标。
- 模型：ImageNet-1k 预训练的 `timm vit_small_patch16_224.augreg_in1k`，全参数微调。
- 共同设置：10 Epoch、batch size=32、AdamW、cosine 调度、5% warmup、AMP、确定性模式、输入尺寸 224。
- 选优规则：验证 Accuracy 更高者优先；Accuracy 相同则选择验证 Loss 更低者。

## 同一最佳 checkpoint 的比较

| 实验 | 相对 B03 的唯一变化 | 最佳 Epoch | 验证 Accuracy | 相对 B03 | Macro-F1 | 验证 Loss | 错分/2000 | 结论 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| B03 | Baseline | 9 | 96.20% | -- | 0.9620 | 0.14550 | 76 | 对照组 |
| T01 | LR：1e-4 -> 3e-5 | 8 | 96.50% | +0.30pp | 0.9650 | 0.13441 | 70 | 有改善 |
| T02 | LR：1e-4 -> 3e-4 | 10 | 94.85% | -1.35pp | 0.9485 | 0.21161 | 103 | 不采用 |
| T03 | WD：0.01 -> 0.05 | 9 | 96.70% | +0.50pp | 0.9670 | 0.12936 | 66 | 暂定最优 |
| T04 | flip -> color_jitter | 10 | 96.40% | +0.20pp | 0.9640 | 0.12616 | 72 | 备选方案 |

T03 的验证 Accuracy 最高，因此按既定规则作为暂定验证集最优配置。T04 的验证 Loss 最低，但 Accuracy 比 T03 低 0.30 个百分点。以上结论仅来自单个随机种子和验证集，最终仍需由组长完成多随机种子验证后，再在测试集上进行一次最终评估。

## 文件索引

- 每组训练产物、混淆矩阵与错例图：`evidence/T01` 至 `evidence/T04`；B03 原始材料位于 `docs/evidence/baseline_seed42/B03`。
- SSH、配置检查、dry-run 与评估过程截图：`evidence/process`。
- 统一坐标范围的单组曲线：`figures/normalized_curves`；五组训练/验证指标对比：[`comparison.png`](figures/comparison.png)；验证指标与学习率对比：[`comparison_validation_metrics_lr.png`](figures/comparison_validation_metrics_lr.png)。
- 为什么需要统一坐标范围图及其解读：[曲线说明](reports/NORMALIZED_CURVES_EXPLANATION.md)。
- 队列日志和 phase3 汇总文件：`evidence/queue.log`、`evidence/summary.csv` 等。
- 汇总对比：[comparison.csv](tables/comparison.csv)、[error_changes.csv](tables/error_changes.csv)。
- 概率质量、类别方向和典型错例：[错例与校准分析](reports/ERROR_CASES.md)。
- 可复算的补充数据：[校准](tables/calibration_comparison.csv)、[类别指标](tables/per_class_comparison.csv)、[曲线分析](tables/curve_analysis.csv)。
- 单次验证结果的配对不确定性边界：[配对不确定性分析](reports/PAIRED_UNCERTAINTY.md)。
- 可追溯记录：[analysis_audit.json](tables/analysis_audit.json)、[source_hashes.json](evidence/source_hashes.json)。

模型原理见 [ViT 模型原理](reports/MODEL_PRINCIPLES.md)，四组配置核验见 [配置 Review](reports/CONFIG_REVIEW.md)。
