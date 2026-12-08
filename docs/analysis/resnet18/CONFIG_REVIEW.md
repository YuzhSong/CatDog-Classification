# ResNet18 四组配置 Review

> 复核对象：`configs/phase3/R01_resnet18.yaml` 至 `R04_resnet18.yaml`<br>
> 对照：`configs/experiments/B02_resnet18.yaml`（继承 `configs/base.yaml`）<br>
> 复核日期：2026-12-08<br>
> 复核结论：**4/4 通过**；四组均为单因素改动，未发现数据、训练预算或输出路径漂移

## 复核范围与方法

1. 逐个读取 YAML，沿 `extends` 链展开到 `configs/base.yaml`，确认最终生效值。
2. 对照 `B02_resnet18.yaml`，只允许一个**训练因素**不同；`experiment_id`、`purpose`、`hypothesis` 等属于记录字段，不算训练因素。
3. 运行前执行 `project.py check --config-dir configs/phase3`；运行后从每个 `result.json` 的 `config` 回读实际生效值，确认不是“YAML 写了但没生效”。
4. 核对所有 run 的 `split_sha256`、`train_samples`、`val_samples`、`epochs_completed` 和 `synthetic`，确认没有换数据、没有提前用测试集。

复核的公共协议如下，四组必须完全一致：

| 项目 | 固定值 |
| --- | --- |
| 数据划分 | `data/splits/cifar10_catdog_seed42.json`，SHA-256 `c7a9d1dce2b836a300d6382d0d5cd6be86cfb22ef15d612ec167f7ea2f43913e` |
| 训练 / 验证 | 8,000 张（猫/狗各 4,000）/ 2,000 张（各 1,000） |
| 测试集 | **未使用** |
| Seed | 训练 `seed=42`，划分 `split_seed=42` |
| Epochs / batch | 10 / 32 |
| 优化器 / 调度 | AdamW，5% warmup + cosine |
| 输入 | 224×224，ImageNet 预处理 |
| 预训练 / 微调 | ImageNet-1k / 全参数微调 |
| 输出根目录 | `outputs/phase3` |
| 选模 | 验证 accuracy 最高；平局取 val loss 更低 |

## 总览

| 项目 | R01 | R02 | R03 | R04 |
| --- | --- | --- | --- | --- |
| 配置文件 | `R01_resnet18.yaml` | `R02_resnet18.yaml` | `R03_resnet18.yaml` | `R04_resnet18.yaml` |
| 唯一变化 | `learning_rate` | `learning_rate` | `weight_decay` | `augmentation` |
| 旧值 → 新值 | `0.0001 → 0.00003` | `0.0001 → 0.0003` | `0.01 → 0.0` | `flip → color_jitter` |
| 研究问题 | 更低学习率能否改善验证平台 | 更高学习率能否改善收敛效率 | 去掉权重衰减对泛化有何影响 | 轻度颜色增强能否提高验证表现 |
| 配置指纹 | `eece1c6e…4ffae6` | `7a3d6616…5c74e7` | `0e576b25…d10c42` | `16620db2…de2cc3` |
| 运行状态 | 10/10 完成 | 10/10 完成 | 10/10 完成 | 10/10 完成 |

四组的 `result.json` 都显示 `synthetic=false`、`train_samples=8000`、`val_samples=2000`、`epochs_completed=10`，且 `split_sha256` 与上表一致；没有 test 记录，也没有失败重试。

## R01 配置 Review

- **文件与继承**：`configs/phase3/R01_resnet18.yaml` → `../experiments/B02_resnet18.yaml` → `../base.yaml`。
- **唯一训练因素**：`learning_rate`。
- **旧值 / 新值**：`0.0001 → 0.00003`（YAML 写 `0.00003`，解析为 float，不是字符串）。
- **研究问题**：B02 在第 8 轮达到 94.35%，最后三轮 94.35 / 94.00 / 94.20，验证已进入平台；R01 想知道更小的步长能否让曲线更平滑、减轻后期波动。
- **为什么只改这个**：学习率直接控制有效更新步数；其他因素不动，才能把变化归因到步长。若同时改 warmup 或 scheduler，就无法区分是“步长”还是“调度”造成。
- **一致性核对**：`weight_decay=0.01`、`augmentation=flip`、`epochs=10`、`batch_size=32`、`optimizer=adamw`、`scheduler=cosine`、`warmup_ratio=0.05`、`image_size=224`、`pretrained=true` 均与 B02 相同；`output_root` 改为 `outputs/phase3` 只是结果目录，不是训练超参。
- **运行后回读**：`result.json` 中 `learning_rate=3e-05`，其余训练字段与 B02 一致；`config_fingerprint=eece1c6e33ec8981fb746f04a9497fd890bc4307e037688fd0c7f801964ffae6`。
- **风险预判**：10 epoch + cosine 下，3e-5 可能走不完有效步数，出现欠拟合；这不是配置错误，而是本组要检验的代价。
- **结论**：**通过**。单因素、类型正确、协议一致，可以运行。

## R02 配置 Review

- **文件与继承**：`configs/phase3/R02_resnet18.yaml` → `../experiments/B02_resnet18.yaml` → `../base.yaml`。
- **唯一训练因素**：`learning_rate`。
- **旧值 / 新值**：`0.0001 → 0.0003`。
- **研究问题**：B02 的验证曲线在后期变平，R02 用更大步长检验能否更快到达平台；风险是 warmup 后早期震荡或跳过较优区域。
- **为什么只改这个**：这是 R01 的对称实验：一个更小、一个更大，两者都以 B02 的 1e-4 为中心，便于回答“学习率高低各自付出什么代价”。
- **一致性核对**：除 `learning_rate` 外全部训练字段与 B02 相同；`purpose`、`hypothesis` 随实验变化，属于记录字段，不影响训练。
- **运行后回读**：`result.json` 中 `learning_rate=0.0003`，其余一致；`config_fingerprint=7a3d661620166bf679d3864c3acf7d646a4fbdf70a6434841fbf516e7f5c74e7`。
- **风险预判**：更大步长可能在 warmup 结束后的前几轮不稳定；若 10 epoch 内仍在上升，最佳 epoch 会落在最后一轮，说明预算可能截断。
- **结论**：**通过**。单因素、类型正确、协议一致，可以运行。

## R03 配置 Review

- **文件与继承**：`configs/phase3/R03_resnet18.yaml` → `../experiments/B02_resnet18.yaml` → `../base.yaml`。
- **唯一训练因素**：`weight_decay`。
- **旧值 / 新值**：`0.01 → 0.0`。
- **研究问题**：B02 的 train accuracy 已到 99.59%，train-val gap 5.24pp；去掉 weight decay 会增强训练集拟合，但验证集是否变差？这决定 wd=0.01 在当前预算下是否必要。
- **为什么只改这个**：这是一次“移除正则”的消融，不是“更强正则”的搜索。若同时改学习率或增强，就无法判断验证变化来自正则还是优化。
- **一致性核对**：`learning_rate=0.0001`、`augmentation=flip`、`epochs=10`、`batch_size=32`、`optimizer=adamw`、`scheduler=cosine`、`warmup_ratio=0.05` 与 B02 相同；只把 `weight_decay` 置 0。
- **运行后回读**：`result.json` 中 `weight_decay=0.0`，其余一致；`config_fingerprint=0e576b25507b105b79429097213d7e4a0f0844a12d2002066b81a29f3df10c42`。
- **风险预判**：去掉 wd 后训练集拟合更强，验证集可能变差；即使变差，也只能说明“wd=0 不如 wd=0.01”，不能反推“wd 越大越好”，更不能给出最优 wd。
- **结论**：**通过**。这是干净的消融，但解释边界要在分析里写清楚。

## R04 配置 Review

- **文件与继承**：`configs/phase3/R04_resnet18.yaml` → `../experiments/B02_resnet18.yaml` → `../base.yaml`。
- **唯一训练因素**：`augmentation`。
- **旧值 / 新值**：`flip → color_jitter`。
- **研究问题**：B02 的 train-val gap 为 5.24pp，说明有过拟合余量；轻度颜色扰动能否在不改变几何位置的前提下，降低对颜色统计的依赖、改善验证 loss/校准？
- **为什么只改这个**：颜色增强是数据层因素；若同时改学习率或 wd，就无法区分是增强还是优化造成。R04 保留水平翻转，只在其后追加 `ColorJitter`。
- **实现核对**：`src/catdog/models.py:88-91` 中 `ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1)`，没有 hue，没有随机裁剪；验证预处理仍是 `Resize(256) + CenterCrop(224)`，不增强。强度与交接文档中的“轻度颜色增强”一致。
- **一致性核对**：`learning_rate=0.0001`、`weight_decay=0.01`、`epochs=10`、`batch_size=32`、`optimizer=adamw`、`scheduler=cosine`、`warmup_ratio=0.05` 与 B02 相同；`augmentation` 只改为 `color_jitter`。
- **运行后回读**：`result.json` 中 `augmentation=color_jitter`，其余一致；`config_fingerprint=16620db2e5e14c8f0b94814386e9b3dbdf52032f67e04d80df6105b1fcde2cc3`。
- **风险预判**：ColorJitter 在 CPU 上增加数据准备时间；10 epoch 下 top-1 可能持平或略降，收益更可能体现在 loss/ECE/Brier，而不是 accuracy。这个代价要单独记录，不能只看准确率。
- **结论**：**通过**。唯一变化明确、实现与交接文档一致，但分析时必须同时报告训练耗时和校准指标，避免把“top-1 略降”误写成“增强无效”。

## Review 后的统一判断

- 四组的 `config_fingerprint` 各不相同，说明不是同一份解析结果被复用；`split_sha256` 完全相同，说明比较建立在同一划分上。
- 四组都只改了一个训练因素；没有改 `base.yaml`、没有改 B02、没有改训练核心，也没有通过 `output_root` 之外的路径绕过协议。
- 配置层面的 Review 只能保证“改动干净、可归因”；不能保证结果一定更好。R01/R03 的退步和 R04 的 top-1 略降都属于实验结论，不是配置错误。
- 本 Review 不替代结果 Review；结果的可信度还要看同一最佳 checkpoint 的指标、曲线、错误案例和单 seed 限制，见各实验分析与 [`ERROR_CASES.md`](ERROR_CASES.md)。
