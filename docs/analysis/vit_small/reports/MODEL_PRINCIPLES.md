# ViT-Small/16 模型原理

## 模型如何接收图像

CIFAR-10 原图只有 32 x 32 像素，训练时会缩放到 224 x 224。ViT-Small/16 将一张 224 x 224 图像划分为 16 x 16 的小块，得到 14 x 14=196 个图像块（patch）。每个 patch 被转换为一个向量，称为 patch embedding；位置编码会告诉模型每个 patch 原来位于图像的什么位置。

模型还会在 196 个 patch token 前加入一个可学习的 CLS token。经过 Transformer 编码后，取 CLS token 的特征送入二分类器，输出 cat 和 dog 两类的概率。

## Transformer 为什么能完成分类

每个 Transformer block 主要包含两部分：

1. 多头自注意力：一个 patch 可以与所有其他 patch 交换信息，因此能够同时利用耳朵、面部、毛发和背景等不同区域的线索。
2. MLP 前馈网络：在信息交换后，进一步变换每个 token 的特征。

层归一化和残差连接有助于稳定训练。本实验使用 ImageNet-1k 预训练权重，并对全部参数微调；只用 8,000 张训练图从头训练 Transformer 通常难以稳定收敛。

## 本实验中的模型规模

- 模型：`vit_small_patch16_224.augreg_in1k`
- 主干结构：12 个 Transformer encoder blocks，embedding dimension=384，6 个 attention heads，MLP ratio=4。
- 输入 token：196 个 16x16 patch token 加 1 个 CLS token，共 197 个 token。
- 可训练参数量：21,666,434
- Profiling 得到的 MACs：4,607,955,072
- RTX 4090 环境中，单张图 FP32 前向推理约 7 ms

## 适用边界

将 32 x 32 图像放大到 224 x 224 不会产生新的细节；它的作用是匹配 ImageNet 预训练 ViT 所需的输入尺寸。因此本实验结论只适用于当前固定的预处理、数据划分和训练设置。

与卷积网络逐层扩大局部感受野不同，ViT 的自注意力从每一层就允许任意两个 patch 直接交互；代价是 token 数增加时计算量随 token 两两交互而增长。本项目将小图像放大到 224x224 是为了使用预训练权重，并不意味着模型获得了原图中不存在的细节。
