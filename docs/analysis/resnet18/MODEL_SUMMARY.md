# ResNet18 模型模块小结

> 负责人：吴琦（组员 B）<br>
> 代码位置：`src/catdog/models.py`<br>
> 权重：`ResNet18_Weights.IMAGENET1K_V1`（ImageNet-1k 预训练）<br>
> 本任务：CIFAR-10 猫狗二分类，224×224 输入，全参数微调

## 1. 在项目中的位置

ResNet18 是本项目三个迁移模型中的 CNN 基线：VGG11 用来对照“经典堆叠卷积”，ViT-Small 用来对照“Transformer 迁移”，ResNet18 位于两者之间——比 VGG11 轻，又保留纯卷积的归纳偏置。组员 B 的 R01–R04 都以 B02（ResNet18，AdamW，lr=1e-4，wd=0.01，flip）为唯一对照。

模型构建入口是 `src/catdog/models.py:13` 的 `build_model(config, *, load_pretrained=None)`。ResNet18 分支在 `src/catdog/models.py:29-42`：

- 使用 `torchvision.models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)`；`pretrained=false` 时传 `None`，用于对照实验。
- 把最后的全连接层替换为 `nn.Linear(model.fc.in_features, 2)`（`src/catdog/models.py:32`），输出猫/狗两类。
- `meta` 记录架构名、权重名、权重 URL、ImageNet 均值/方差、插值方式和 `resize_size=256`，供预处理和证据文件复用。
- `src/catdog/models.py:64-65` 对全部参数执行 `requires_grad_(True)`，因此不是只训分类头，而是**全参数微调**。

预处理在 `build_transforms()`（`src/catdog/models.py:69-93`）：先 `Resize(256, bilinear, antialias=True)`，再 `CenterCrop(224)`；训练时按 `config.augmentation` 追加水平翻转；若配置为 `color_jitter`，再追加颜色扰动；最后 `ToTensor + Normalize(ImageNet mean/std)`。验证/测试不做随机增强。R04 的 `color_jitter` 具体是 `brightness=0.15, contrast=0.15, saturation=0.1`，不含 hue，也不做随机裁剪（`src/catdog/models.py:88-91`）。

## 2. 原理：残差连接与 BasicBlock

ResNet18 的基本单元是 `BasicBlock`，每个 block 有两个 3×3 卷积：

```text
x ──► Conv3×3 ──► BN ──► ReLU ──► Conv3×3 ──► BN ──► (+) ──► ReLU
│                                                      ▲
└──────────────────── identity / 1×1 conv ─────────────┘
```

写成公式，block 的期望映射是：

```text
y = F(x, {W_i}) + x
```

`F` 是两个卷积层学到的残差，`x` 是恒等支路。维度一致时直接相加；stage 2–4 的第一个 block 需要下采样，恒等支路改为 `1×1 conv + BN`，使空间尺寸和通道数对齐。相加后再过 ReLU。

这样设计的作用不是“自动防止过拟合”，而是改善**优化**：

- 如果某层的最优映射接近恒等，网络只需把 `F(x)` 压到 0，比用一堆非线性层拟合恒等映射容易。
- 恒等支路给梯度提供了一条直接的短路路径，缓解深层网络的反向传播衰减和退化问题。
- 每个卷积后接 BatchNorm，使不同深度的特征尺度更稳定，允许使用较大的学习率；这也是 ResNet18 对 lr、wd 和增强比较敏感的原因之一。

## 3. 张量形状与模块清单

以 224×224 输入为例（PyTorch 的 NCHW 布局）：

| 阶段 | 模块 | 输出空间尺寸 | 通道数 | 说明 |
| --- | --- | ---: | ---: | --- |
| stem | `conv1` 7×7, stride 2 | 112×112 | 64 | 后接 BN、ReLU |
| stem | `maxpool` 3×3, stride 2 | 56×56 | 64 | 空间尺寸减半 |
| stage 1 | `layer1`，2×BasicBlock | 56×56 | 64 | 第一个 stage 不下采样 |
| stage 2 | `layer2`，2×BasicBlock | 28×28 | 128 | 第一个 block stride 2 |
| stage 3 | `layer3`，2×BasicBlock | 14×14 | 256 | 第一个 block stride 2 |
| stage 4 | `layer4`，2×BasicBlock | 7×7 | 512 | 第一个 block stride 2 |
| head | `AdaptiveAvgPool2d(1)` | 1×1 | 512 | 全局平均池化 |
| head | `fc` | 2 | 2 | 512 → 2，猫/狗 |

总共 8 个 BasicBlock、16 个 3×3 卷积。与 VGG11 相比，ResNet18 没有巨大的全连接分类器，参数量约 **11.18M**；在 224×224 输入下，fvcore 统计约 **1.82G MACs**（一次乘加算一个 MAC，等价 FLOPs 约 3.64G）。这些数字来自 `result.json` 的 `complexity` 字段，且 `unsupported_ops` 只包含 `max_pool2d` 和 `add_`，不影响量级比较。

实测开销（单张 RTX 4090，batch 32，AMP）：

| 项目 | 数值 |
| --- | ---: |
| 参数量 / 可训练参数量 | 11,177,538 / 11,177,538 |
| MACs / FLOPs（2×MACs） | 1,818,554,880 / 3,637,109,760 |
| 峰值 allocated 显存 | 约 0.61 GiB（652,814,336 bytes，R01–R04） |
| 10 epoch 训练时间 | 56.8–75.3 秒（R01–R04；R04 因 ColorJitter 最慢） |

## 4. 为什么用它做本任务的调参对象

- **迁移成本低**：ImageNet 预训练权重已经学到边缘、纹理、局部形状等通用特征；CIFAR-10 只有 32×32，上采样到 224 后虽然模糊，但预训练特征仍然可用。把 1000 类头换成 2 类头，再全参数微调，是课程预算内最稳妥的迁移方式。
- **容量合适**：11.18M 参数、8,000 张训练图，容量足够拟合，又不至于像 ViT 那样需要更多数据/更细的调参；B02 的 train accuracy 99.59%、val 94.35%，说明它已经进入“训练集拟合充分、验证集见顶”的状态，正好用来观察正则和增强。
- **对单因素敏感**：残差 + BN 使学习率、weight decay、数据增强的作用比较直接；R01–R04 的四组实验分别动这三个因素，解释成本低。
- **与课程叙事一致**：ResNet18 是“残差连接 + BatchNorm”的经典代表，和 VGG11 的“堆叠卷积”、ViT 的“自注意力”形成对照，方便在报告中解释 CNN 与 Transformer 的迁移差异。

## 5. 本任务中的边界与限制

- **输入分辨率**：CIFAR-10 原图 32×32，经 `Resize(256) + CenterCrop(224)` 放大，细节是插值出来的；这会让“颜色/背景”这类低层线索占比变大，也是 R04 颜色增强可能有效的原因之一，但不能据此断言所有提升都来自颜色。
- **只做验证集**：B02 与 R01–R04 都只评估 2,000 张验证图，测试集未使用；因此本文所有“最好”都是验证集意义下的，不是独立测试结论。
- **单 seed、10 epoch**：ResNet18 的曲线在 10 轮内仍可能受预算影响；R02 到第 10 轮还在上升，就是典型例子。单 seed 也不能区分真实提升和划分/初始化噪声。
- **全参数微调**：没有冻结 backbone，也没有做 layer-wise 学习率；因此学习率变化会影响所有层，不能把 R01/R02 的结果解释成“只影响分类头”。
- **模块实现依赖 torchvision**：本文不重新实现 ResNet，只替换分类头、迁移预处理和增强；若 torchvision 版本变化，权重枚举和预处理细节可能变化，复现时以 `result.json` 的 `environment.json`/`model.json` 为准。

## 6. 与报告和其他材料的关系

- 总报告第 2 节给出更短的原理版本：[`../../PHASE3_RESNET18_REPORT.md`](../../PHASE3_RESNET18_REPORT.md)。
- 四组配置的逐项核对见 [`CONFIG_REVIEW.md`](CONFIG_REVIEW.md)。
- 四组实验的曲线、指标和错误分析见 [`R01.md`](R01.md)、[`R02.md`](R02.md)、[`R03.md`](R03.md)、[`R04.md`](R04.md)。
- 具体错分图和跨组共同错误见 [`ERROR_CASES.md`](ERROR_CASES.md)。
