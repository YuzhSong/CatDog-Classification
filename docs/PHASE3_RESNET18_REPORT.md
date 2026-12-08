# ResNet18 超参数调参与结果分析

> 负责人：吴琦（组员 B）<br>
> 代码版本：`8cb3bf1`（`Assign ViT to member C and presentation deliverables to D`）<br>
> 运行日期：2026-12-08<br>
> 运行环境：单张 RTX 4090，Python 3.12.16，PyTorch 2.6.0+cu124，timm 1.0.22<br>
> 数据：CIFAR-10 猫狗二分类固定划分，split SHA-256 `c7a9d1dc…f43913e`<br>
> 评估范围：**仅验证集 2,000 张**；未使用测试集

## 1. 结论先行

以 B02（AdamW，lr=1e-4，wd=0.01，flip，10 epochs）为唯一对照，四组单因素实验的结果是：

- **没有一组取得稳健的 accuracy 提升。** R02（lr=3e-4）为 94.45%，比 B02 的 94.35% 高 0.10 个百分点，也就是 2,000 张验证图中多对 2 张；它修正了 52 张 B02 的错图，同时新增了 50 张错图，属于明显的误差重排，不能当作可靠提升。
- **R04（color_jitter）的 accuracy 为 94.20%，略低 0.15 个百分点，但验证 loss 从 0.1750 降到 0.1483（−15.3%），ECE 从 0.0278 降到 0.0232，Brier 从 0.0453 降到 0.0414。** 这说明颜色增强改善的是概率校准/置信度质量，而不是 top-1 判别；如果最终评价看 log-loss 或预测置信度，R04 是有价值的方案。
- **R01（lr=3e-5）明显欠拟合**：93.10%，比基线低 1.25 个百分点。10 个 epoch 内较低学习率没有带来更稳的泛化，只是收敛更慢，最佳 epoch 从 8 推迟到 9，train accuracy 仍在 99.5%。
- **R03（去掉 weight decay）为 94.00%，低 0.35 个百分点，val loss 升到 0.1938。** 说明在这个训练预算下 wd=0.01 是有益的；但 R03 是“移除正则”的消融，不等于“更强正则”的最优值。

综合建议：

1. **若最终指标是 accuracy**：暂时保留 B02 作为 ResNet18 的参考；R02 可以作为“更长训练 + 多 seed”的重点候选，因为它到第 10 epoch 仍在上升（94.35 → 94.40 → 94.45），10 epoch 的预算截断了它。
2. **若最终指标包含 log-loss、置信度或 Demo 的可靠性**：R04 值得进入最终候选，它的校准指标是五组中最好的。
3. **不建议直接宣布 R02 优于 B02**：单 seed、2,000 张验证集，0.10 个百分点只有 2 张图的差别；需要 20 epoch、3 seeds 复核。
4. **测试集仍未使用**；最终方案锁定前不做 test 评估，避免把调参信息泄漏到测试集。

## 2. ResNet18 模型原理

ResNet18 是带残差连接的 18 层卷积网络。它的基本单元是 BasicBlock：

```text
x ──► Conv3×3 ──► BN ──► ReLU ──► Conv3×3 ──► BN ──► (+) ──► ReLU
│                                                      ▲
└──────────────────── identity / 1×1 conv ─────────────┘
```

- 每个 BasicBlock 包含两个 3×3 卷积，每个卷积后接 BatchNorm；第一个 BN 后接 ReLU，第二个 BN 后与恒等支路相加，再统一过 ReLU。第二条支路是恒等映射（维度不匹配时用 1×1 卷积 + BN 做 downsample）。
- 输出为 `H(x) = F(x) + x`。网络不需要直接拟合 `H(x)`，而是拟合残差 `F(x)`；恒等支路让梯度可以直接回传，缓解深层网络的退化问题。
- 四个 stage 的通道数为 64 / 128 / 256 / 512，每个 stage 有 2 个 BasicBlock（共 8 个 block、16 个 3×3 卷积），stage 2–4 的第一个 block 用 stride 2 下采样。
- 最后是全局平均池化 + 全连接层。ImageNet 预训练时输出 1000 类，本任务把最后一层替换为 `512 → 2`，猫/狗两类，并**全参数微调**。
- 本仓库实现使用 torchvision 的 ImageNet-1k 权重，输入 224×224；预处理为 Resize(256) + CenterCrop(224)，使用 ImageNet 的均值/方差。ResNet18 约 **11.18M 参数**，在 4090 上 10 epoch 约 57 秒，适合作为本课程的性价比基线。

为什么选 ResNet18 做调参对象：它比 VGG11 轻、比 ViT-Small 更接近传统 CNN 的训练直觉；残差 + BatchNorm 使它对学习率和正则化都比较敏感，适合用单因素实验观察“优化步长”和“正则强度”的作用。

## 3. 训练协议与 B02 基线诊断

### 3.1 固定协议

| 项目 | 设置 |
|---|---|
| 数据 | CIFAR-10 官方训练集分层抽 8,000 张（猫/狗各 4,000）训练；2,000 张（各 1,000）验证 |
| 测试集 | 官方 test 的 2,000 张猫狗，**本次未使用** |
| 输入 | 224×224，ImageNet 预处理 |
| 优化器 | AdamW，lr=1e-4，weight_decay=0.01 |
| 调度 | 5% warmup + cosine decay |
| Batch / epochs | 32 / 10 |
| 增强（基线） | 随机水平翻转 |
| 选模 | 验证 accuracy 最高；平局取 val loss 更低 |
| Seed | 42（划分 seed 与训练 seed 分离） |

### 3.2 B02 的训练轨迹

B02 的关键数字：

- 最佳 epoch：**8**
- 验证 accuracy：**94.35%**，macro-F1：**0.94350**
- 该轮 val loss：**0.17502**
- 该轮 train accuracy：**99.59%**，train-val gap：**5.24 个百分点**
- 验证混淆矩阵（行真、列预测，[cat, dog]）：`[[944, 56], [57, 943]]`
- 验证错分：**113 张**（猫→狗 56，狗→猫 57）
- 10 epoch 训练耗时：**57.32 秒**，峰值显存约 0.605 GiB

第 8–10 轮验证 accuracy 为 94.35 / 94.00 / 94.20，已经进入平台；train accuracy 仍在 99.59%–99.86% 之间，说明模型拟合训练集的能力还有富余，但验证集不再受益。这是典型的“小样本微调 + 10 epoch”场景：**继续训练主要增加的是训练集拟合，而不是验证集判别力**。

因此四组实验分别问三个问题：

1. 学习率是不是限制收敛速度/泛化的原因？（R01 / R02）
2. weight decay 是否必要？（R03）
3. 轻量颜色增强能否把泛化差距压下去？（R04）

## 4. 四组单因素实验设计

四组都只改一个因素，其余与 B02 完全一致；配置已通过 `project.py check --config-dir configs/phase3` 校验。

| ID | 唯一变化 | 假设 | 预期信号 |
|---|---|---|---|
| R01 | lr 1e-4 → **3e-5** | 更小步长可能让验证曲线更平滑 | 最佳 epoch 后移；10 epoch 内可能欠拟合，val acc 下降 |
| R02 | lr 1e-4 → **3e-4** | 更大步长可能更快到达平台 | 最佳 epoch 提前；可能震荡，也可能在 cosine 衰减后反超 |
| R03 | weight_decay 0.01 → **0** | 检验 wd 对 ResNet18 是否必要 | 训练集拟合更强；若 val 变差，说明 wd 有用 |
| R04 | augmentation flip → **color_jitter** | 轻度颜色扰动可能缓解过拟合 | 收敛稍慢；val loss/校准改善，top-1 可能持平或略降 |

补充说明：

- **R03 是消融，不是“更强正则”。** 它回答“去掉 wd 会怎样”；如果想找更强的正则，应该另设 wd=0.05，但这会超出组里已定的 12 组方案，本次没有做。
- **没有做优化器实验。** 把 AdamW 换成 SGD 通常要同时改学习率和 momentum，无法干净归因到“优化器”一个因素；在 10 epoch、单 seed 的条件下，这种实验的解释成本高于收益。若后续需要，应作为补充实验单独标注。
- 四组配置在训练前已经固定，没有根据前两组结果临时改后两组，避免选择性报告。

## 5. 结果

### 5.1 主结果表

| ID | 配置变化 | Best epoch | Val Acc | Macro-F1 | Val loss@best | Train Acc@best | Gap (pp) | ECE10 | Brier | 错分 | 猫→狗 / 狗→猫 | ΔAcc vs B02 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| B02 | 基线：lr=1e-4, wd=0.01, flip | 8 | **94.35%** | 0.94350 | 0.17502 | 99.59% | 5.24 | 0.0278 | 0.0453 | 113 | 56 / 57 | — |
| R01 | lr=3e-5 | 9 | 93.10% | 0.93100 | 0.20113 | 99.53% | 6.42 | 0.0311 | 0.0550 | 138 | 68 / 70 | −1.25 |
| R02 | lr=3e-4 | 10 | **94.45%** | 0.94450 | 0.17844 | 99.83% | 5.37 | 0.0269 | 0.0445 | 111 | 55 / 56 | +0.10 |
| R03 | wd=0 | 9 | 94.00% | 0.94000 | 0.19380 | 99.81% | 5.81 | 0.0325 | 0.0482 | 120 | 54 / 66 | −0.35 |
| R04 | color_jitter | 8 | 94.20% | 0.94200 | **0.14830** | 99.54% | 5.34 | **0.0232** | **0.0414** | 116 | 60 / 56 | −0.15 |

说明：

- 类别平衡（猫/狗各 1,000），所以 macro-F1 与 accuracy 数值几乎相同；F1 不提供额外排序信息。
- `Val loss@best` 是“按 accuracy 选出的最佳 epoch”对应的 loss，不一定是全部 10 轮的最小 loss。例如 R02 的最小 val loss 出现在 epoch 8（0.17726），但最佳 accuracy 在 epoch 10，因此表里记录 0.17844。
- ECE10：10 个等宽置信度分箱的 Expected Calibration Error；Brier：预测概率的均方误差；两者都是越低越好。计算基于 2,000 张验证图的 `best_val_predictions.csv`。
- 所有 run 的 `split_sha256` 都是 `c7a9d1dc…f43913e`，`train_samples=8000`、`val_samples=2000`、`epochs_completed=10`，没有 test 评估。

### 5.2 曲线对比

![ResNet18 四组调参与 B02 的对比](evidence/phase3_resnet18/comparison.png)

左上：最佳验证 accuracy；右上：验证 loss 曲线；左下：验证 accuracy 曲线；右下：最佳 epoch 的 train-val gap。

### 5.3 验证误差的重叠情况

只看 accuracy 会忽略“错的是不是同一批图”。把每个 run 的 2,000 张验证预测与 B02 逐图比较：

| 实验 | 与 B02 共同错 | 新增错（B02 对、本实验错） | 修正（B02 错、本实验对） | 净变化 |
|---|---:|---:|---:|---:|
| R01 | 69 | 69 | 44 | **−25** |
| R02 | 61 | 50 | 52 | **+2** |
| R03 | 77 | 43 | 36 | **−7** |
| R04 | 67 | 49 | 46 | **−3** |

这张表比 accuracy 更能说明问题：

- R02 的 +0.10pp 来自“修正 52 张、新增 50 张”的净 +2，**有 102 张图的判定发生了变化**；这不是一个稳定的、系统性的提升。
- R04 净 −3，但它把大量错误的置信度压低了（错误样本平均置信度 0.771，B02 为 0.826），同时 ECE/Brier 更好；这支持“校准改善、判别力基本不变”的解释。
- R01 净 −25，且新增错 69 张，说明低学习率并没有让模型更稳，只是让它在 10 epoch 内没走到同样的拟合程度。
- R03 净 −7，且狗→猫错误从 57 增至 66，去掉 wd 对狗类的召回伤害更明显。

## 6. 逐组分析

### 6.1 R01：lr=3e-5，低学习率不是“更稳”，而是“更慢”

- 第 1 轮 val acc 88.90%，第 4 轮才到 92.45%，之后在 92.0–93.1% 之间平台；最佳 93.10% 出现在第 9 轮。
- 验证 loss 最低 0.19561（第 4 轮），之后回升到 0.20051；最佳 checkpoint 的 loss 0.20113，明显高于 B02 的 0.17502。
- 第 9 轮 train acc 已到 99.53%，gap 6.42pp，比 B02 的 5.24pp 更大。也就是说，**低学习率并没有阻止过拟合，只是把“拟合训练集”和“验证集见顶”都推迟了**。
- 解释：10 epoch + cosine 的预算下，3e-5 的有效更新步数不足；warmup 又占掉前 5% 的步数，模型在验证集上还没充分收敛就被预算截断。若给 20–30 epoch，R01 可能追上来，但这不是当前协议下的优势。

### 6.2 R02：lr=3e-4，唯一在 accuracy 上略高的组，但证据很弱

- 第 1 轮只有 86.85%（五组最低），说明较大步长在 warmup 后早期更不稳定；但从第 3 轮开始快速上升，第 8 轮 94.35%，第 9/10 轮 94.40/94.45%。
- 最佳 epoch 是 **10**，最后三轮仍在上升；最小 val loss 在第 8 轮（0.17726），之后略升到 0.17844。**accuracy 还在涨、loss 已经见底**，说明 10 epoch 对 R02 不够，20 epoch 更可能看出真实上限。
- train acc 99.83%，gap 5.37pp，和 B02 接近；它没有明显更过拟合，但也没有更强的泛化证据。
- 误差重排：修正 52、增加 50，净 +2。**+0.10pp = 2 张图**，在 2,000 张验证集上完全可能是 seed 噪声；不能据此宣布“3e-4 更好”。

### 6.3 R03：wd=0，去掉正则后略差，且狗类受损更明显

- 最佳 94.00%（第 9 轮），比 B02 低 0.35pp；最佳 loss 0.19380，比 B02 高 10.7%。
- train acc 99.81%，gap 5.81pp；验证 loss 到第 10 轮仍在 0.19168，没有回到 B02 的 0.175 附近。
- 混淆矩阵 `[[946, 54], [66, 934]]`：猫召回 94.6%，狗召回 93.4%，狗→猫 66 张；B02 是 56/57 的平衡错误。去掉 wd 后狗类被更多判成猫，说明正则的收益不是均匀的。
- 解释：ResNet18 有 BatchNorm，weight decay 与 BN 的缩放不变性之间存在交互；在这个小样本微调场景里，wd=0.01 主要起“限制有效容量”的作用。去掉它后训练集拟合更强，但验证集没有更好。R03 只能说明“wd=0 不如 wd=0.01”，不能说明“wd 越大越好”。

### 6.4 R04：color_jitter，top-1 略降，但校准和 loss 明显更好

- 最佳 94.20%（第 8 轮），比 B02 低 0.15pp（3 张图）；但 val loss 从第 6 轮开始持续下降：0.1671 → 0.1559 → 0.1483，最佳 loss 比 B02 低 15.3%。
- ECE 0.0232（五组最低）、Brier 0.0414（最低）、错误样本平均置信度 0.771（B02 0.826）。这说明 color jitter 让模型在错图上不那么“自信”，概率更接近真实正确率。
- train acc 99.54%，gap 5.34pp，和 B02 几乎一样；它没有显著改变拟合能力，而是改变了低层颜色统计的依赖，使 logits 更平滑。
- 代价：每 epoch 约 7.0–8.1 秒，10 epoch 75.31 秒，比 B02 的 57.32 秒慢约 31%，主要来自 ColorJitter 的 CPU 数据增强；如果做大规模多 seed，需要把这项成本算进去。
- 解释：color jitter 的 brightness/contrast=0.15、saturation=0.10、hue=0，属于轻度光度扰动，不改变几何位置；它更像一种“输出平滑正则”，因此对 log-loss/ECE 的帮助大于对 top-1 的帮助。10 epoch 下 top-1 没有提升，不能排除“训练更久后才会体现”的可能。

## 7. 答辩时可能被问到的三个问题

**Q1：R02 比 B02 高 0.1 个百分点，为什么你说没有提升？**

A：验证集只有 2,000 张，0.1pp 就是 2 张图；R02 修正了 52 张、同时新增 50 张，102 张图的判定发生了变化。单 seed 下这不足以区分“真实提升”和“误差重排”。要证明 R02 更好，至少需要 3 seeds + 20 epochs，并看均值和方差；这也是组长安排 Multi-Seed 的原因。

**Q2：R04 的 accuracy 更低，为什么还说它有价值？**

A：分类任务不只有 top-1。R04 的 val loss 低 15.3%，ECE 低 16.5%，Brier 低 8.6%，错误样本置信度从 0.826 降到 0.771。也就是说，它更少“自信地答错”，概率输出更可信。如果最终报告看 log-loss、置信度校准或 Demo 的可靠性，R04 是优于 B02 的；如果只看 accuracy，它没有赢。

**Q3：为什么不做优化器调参？**

A：换优化器通常要同时改学习率、momentum，甚至 weight decay 的语义（AdamW 的 decoupled wd 与 SGD 的 L2 不一样），无法满足“只改一个因素”。在 10 epoch、单 seed、2,000 张验证集的预算下，这种实验的归因不干净。我们优先把学习率、正则、增强这三个最敏感的因素各做一个干净对照；优化器留作后续补充，而不是混在四组主实验里。

## 8. 结论与建议

1. **Accuracy 维度**：B02 的 94.35% 仍是 ResNet18 在当前协议下的可靠参考。R02 的 94.45% 只有 +2 张图，且误差重排明显，不能作为稳健提升；但它是唯一“到第 10 轮还在涨”的组，值得用 20 epoch + 3 seeds 复核。
2. **Calibration / log-loss 维度**：R04 是五组中最好的（val loss 0.1483、ECE 0.0232、Brier 0.0414），代价是 top-1 低 0.15pp、训练慢 31%。如果最终评价包含概率质量，建议把 R04 列入候选。
3. **正则化**：wd=0 变差，说明 wd=0.01 在当前预算下有用；但本次没有测试 wd=0.05，不能给出“最优 wd”。
4. **学习率**：3e-5 太慢，10 epoch 内欠拟合；3e-4 略好但证据弱；1e-4 仍是当前预算下的稳健选择。
5. **下一步（交给组长/最终阶段）**：对 B02、R02、R04 做 20 epoch × 3 seeds 的验证，比较均值/标准差；等方案锁定后再用独立 test 集做一次最终评估。**在最终方案锁定前，不要用 test 集调参。**

## 9. 复现方式

服务器仓库：`/root/CatDog-Classification`；虚拟环境：`/root/.venvs/catdog`。

```bash
cd /root/CatDog-Classification

# 配置合法性（12 组，含 R01–R04）
/root/.venvs/catdog/bin/python project.py check --config-dir configs/phase3

# 四组训练（本次已按顺序执行，输出在 outputs/phase3/R0x/seed42）
/root/.venvs/catdog/bin/python project.py train --config configs/phase3/R01_resnet18.yaml
/root/.venvs/catdog/bin/python project.py train --config configs/phase3/R02_resnet18.yaml
/root/.venvs/catdog/bin/python project.py train --config configs/phase3/R03_resnet18.yaml
/root/.venvs/catdog/bin/python project.py train --config configs/phase3/R04_resnet18.yaml

# 验证集评估（不触碰 test）
/root/.venvs/catdog/bin/python project.py evaluate \
  --checkpoint outputs/phase3/R01/seed42/best.pt --split val
```

本地证据目录：[`docs/evidence/phase3_resnet18/`](evidence/phase3_resnet18/)：

- [`summary.csv`](evidence/phase3_resnet18/summary.csv)：五组汇总（含 ECE/Brier）
- [`comparison.png`](evidence/phase3_resnet18/comparison.png)：四联对比图
- [`raw/B02/seed42/`](evidence/phase3_resnet18/raw/B02/seed42/)：基线结果、history、预测、混淆矩阵
- [`raw/R01/seed42/`](evidence/phase3_resnet18/raw/R01/seed42/) 至 [`raw/R04/seed42/`](evidence/phase3_resnet18/raw/R04/seed42/)：四组结果
- 每组 `result.json` 内含 config fingerprint、split SHA、best epoch、训练时长；`eval_val/metrics.json` 内含验证集 P/R/F1、混淆矩阵、延迟基准

## 10. 局限

- **单 seed**：所有结论只基于 seed=42；没有均值/标准差，不能做显著性判断。
- **10 epoch 截断**：R02 在最后一轮仍在上升，R01 可能还没收敛；当前结果不能代表更长训练后的排序。
- **验证集规模 2,000**：1 张图 = 0.05pp；小于 0.15pp 的差异只有 1–3 张图，必须谨慎解读。
- **只测了一个增强强度**：color jitter 的 brightness/contrast=0.15、saturation=0.10；更强/更弱的增强可能不同。
- **只做了 wd=0 消融**：没有 wd=0.05，不能给出最优 weight decay。
- **没有优化器实验**：这是有意的单因素取舍，不是遗漏；优化器与学习率/momentum 耦合，需单独设计。
- **未使用 test 集**：本报告所有数字都是验证集；最终 test 结果要等方案锁定后由最终阶段统一跑。
- **ECE/Brier 基于验证集预测**：用于相对比较，不是测试集上的泛化保证。
