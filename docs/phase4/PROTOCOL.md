# 第四阶段实验与复核方法

研究对象限于 VGG11、ResNet18 和 ViT-Small/16。基于主分支 `6e3a4dea2b445cafe4baf8b88e83461233be72c2` 的 15 份 seed 42 记录。索引、标签与各组预测逐行对齐，原始数据见 [基线](../evidence/baseline_seed42)、[VGG](../analysis/vgg11/evidence)、[ResNet](../evidence/phase3_resnet18/raw)、[ViT](../analysis/vit_small/evidence)。

## 固定条件

- 原始 CIFAR-10 官方训练部分中的猫狗，训练 8000、验证 2000，猫为 0、狗为 1。官方测试部分的 2000 张保留，不参与评估与选择。数据准备沿用框架对划分元数据的完整性校验。
- 划分种子固定 42，原始划分 SHA-256 为 `c7a9d1dce2b836a300d6382d0d5cd6be86cfb22ef15d612ec167f7ea2f43913e`。训练种子控制分类头初始化、采样及随机增强。CUDA 使用 warn_only 确定性设置，VGG 池化反向有告警，不保证逐位复现。
- ImageNet-1k 全参数微调。VGG11 和 ResNet18 均为 torchvision IMAGENET1K_V1，ViT 为 timm vit_small_patch16_224.augreg_in1k。224 像素输入，遵循各自预处理，详见每组 model.json。AdamW、batch 32、AMP、5% 按步预热和余弦衰减。默认峰值学习率 0.0001、权重衰减 0.01。
- 每轮只验证，按准确率最高、同分时普通交叉熵最低选 best.pt。训练中记录的训练准确率包含随机增强且模型持续更新，训练与验证差距只能作诊断。last.pt 供同一实验中断恢复。
- A 复用 6 份筛选 seed 42，新增两个训练种子。报告三个种子的样本标准差（分母 2）和同种子配对差。42 已用于选优，因此单列另两次结果。只反映固定划分上的训练波动，不能估计重新抽取数据的波动。
- B 在原水平翻转之后使用亮度、对比度各 0.15、饱和度 0.10、色调 0 的 ColorJitter。交互差为 (组合 − 候选) − (仅增强 − 基线)。准确率与 F1 越大越好，Loss、ECE 和 Brier 越小越好。单种子交互仅作探索。优先复验比最强单因素准确率高至少 0.3 个百分点且交叉熵下降，或准确率不退且交叉熵较候选降低至少 10% 并改善 Brier 的组合。此为追加算力的经验标准。
- 校准按最高类别概率分 10 个等宽区间，左闭右开，最后一箱包含 1。ECE 为各箱置信度与命中率之差的绝对值按样本数加权。二元 Brier 为狗概率与 0/1 标签之差的平方均值。wrong95 统计预测置信度至少 0.95 的错例数。保存评估时普通交叉熵和由导出概率重算的 CE，二者允许绝对误差 0.0001。不同平滑强度的训练损失不横向比较。
- D 每次从预训练权重新建分类头及优化器。10/20 轮分别规划 2500/5000 次更新，预热 125/250 步，实际调度跳过 AMP 溢出步。这项对照包括整个调度长度的改变。

## 复核与重跑

在已安装项目依赖的仓库根目录运行。仅复算归档无需 GPU、原图或模型文件。

```bash
export PYTHONPATH="$PWD/src"
python scripts/phase4_report.py
```

服务器重跑需准备相同的原始划分文件、数据及权重缓存。在独立运行目录使用下列命令，将 group 换为对应配置子目录。先前结果由框架按配置指纹跳过。保留原有归档时请勿使用 --archive 写回。

```bash
group=A
echo 'c7a9d1dce2b836a300d6382d0d5cd6be86cfb22ef15d612ec167f7ea2f43913e  data/splits/cifar10_catdog_seed42.json' | sha256sum -c - &&
python project.py suite --config-dir configs/phase4/$group --dry-run &&
bash scripts/start_queue.sh --config-dir configs/phase4/$group --resume --retries 1
# 队列完成后，检查 failed 为空，再对本批最佳权重及预测进行验收
python scripts/phase4_audit.py "$group"
```

每组 outputs/phase4/编号/seed种子/ 保存实际训练文件。验收脚本仅加载本项目可信的本地 checkpoint 元数据并计算文件哈希。--archive 只复制配置、逐轮指标、最佳预测、结果、模型、环境和权重清单。Git 中不存储权重或原图。早期 ViT 归档包含 SSH 登录过程截图，公开展示前应检查并脱敏，本阶段未转存截图或改写历史。
