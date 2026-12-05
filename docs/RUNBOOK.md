# 运行指南

所有命令在仓库根目录运行。首先按 README 安装环境，并确认当前使用虚拟环境中的 Python。

如果服务器已安装 uv，可执行 `bash scripts/setup_4090.sh`，在 `~/.venvs/catdog` 建立独立 Python 3.12 / PyTorch 2.6 CUDA 12.4 环境，不修改系统已有的其他项目环境。可通过 `UV_BIN`、`CATDOG_VENV` 指定安装位置。

## 4090 前置检查

```bash
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
python project.py check
python project.py prepare --download
```

基线权重为 torchvision 的 VGG11/ResNet18 `IMAGENET1K_V1`，ViT 为 timm 的 `vit_small_patch16_224.augreg_in1k`，没有使用 ImageNet-21k 权重。首次加载需联网下载，后续使用 torch / Hugging Face 缓存。不要把缓存或权重推入 Git。

如果已有课程提供的 CIFAR-10 Python 文件，将解压后的 `cifar-10-batches-py` 放到 `data/`，执行不带 `--download` 的 `prepare`，由 torchvision 验证文件完整性。数据内容和官方索引必须一致。

## 本地快速检查

```bash
python project.py smoke --models resnet18 --device cpu
python project.py evaluate --checkpoint outputs/smoke/smoke_resnet18/seed42/best.pt --split val --device cpu
```

这使用合成随机图像和随机初始化模型，结果无分类研究含义，也不能证明预训练权重已下载或 4090 显存足够。`--models vgg11 resnet18 vit_small` 可以检查三个真实架构的训练链路。重复相同运行会跳过完成项；需要重新测试时指定新的 `--output-root`，保留之前的证据。

10% 真实数据试跑可以创建 `configs/quick_resnet18.yaml`：

```yaml
extends: base.yaml
experiment_id: quick_resnet18
model: resnet18
epochs: 2
train_fraction: 0.1
stage: smoke
output_root: outputs/quick
```

```bash
python project.py train --config configs/quick_resnet18.yaml --device cuda
```

依次为 VGG11、ViT-Small 创建相同预算的配置，保持 batch=32，先确认显存。如果不足，统一减小整批配置的 batch，重新做试跑。这里没有自动 OOM 降 batch 的逻辑，避免在不知情的情况下改变控制变量。`train_fraction` 的子集由 split_seed 决定，训练 seed 的重复实验不改变子集。

## 批量实验与恢复

```bash
python project.py suite --ids B01 B02 B03 --device cuda
python project.py suite --resume --keep-going --device cuda
python project.py summarize
```

顺序运行以控制显存。单组直接运行：

```bash
python project.py train --config configs/experiments/B02_resnet18.yaml --device cuda
python project.py train --config configs/experiments/B02_resnet18.yaml --resume --device cuda
```

每个完整 epoch 保存 `last.pt`；中断会重跑未保存完整的 epoch。保存模型、AdamW/SGD 状态、scheduler、AMP scaler、Python/NumPy/torch/CUDA RNG 和 DataLoader generator。续训会核对配置指纹及划分 SHA-256，拒绝学习率、预算或训练 seed 等发生变化的续训。CPU 环境中恢复与连续训练的一致性有自动测试；跨设备/不同 CUDA 版本可能仍有数值差异。

固定种子并优先使用确定性算子；PyTorch 2.6 中 VGG 的自适应池化 CUDA 反向不支持严格确定性，因此使用 `warn_only=True`，并在环境记录中注明，不承诺 GPU 逐位一致。参见 [PyTorch 确定性算子说明](https://docs.pytorch.org/docs/2.6/generated/torch.use_deterministic_algorithms.html)。

已完成项核对指纹后跳过。失败发生在首个 epoch 前时没有可恢复点；`--resume` 仅在该目录已有相同配置的失败记录时允许从头重试。所有失败记录归档在 `failures/`。`--retries 1` 设置每组最多一次自动重试；配置错误和持续 OOM 仍应人工修正。`--keep-going` 在一组失败后继续下一组，最终进程返回失败。`failure.json` 只在该组恢复完成后移除。

真实数据短试跑配置已在 `configs/quick/` 提供；执行 `python project.py suite --config-dir configs/quick --device cuda --resume --retries 1`，三个模型各运行 2 epochs、训练样本各 800 张、验证仍为 2000 张。随后执行 `python project.py timings`，导出实测时间/显存与完整数据耗时估算；估算会明确标注外推方法，不能代替完整实验实测。

## 输出和资源

| 文件 | 用途 |
| --- | --- |
| `config.yaml` / `environment.json` | 完整参数、软件、设备、Git commit 与工作区是否有未提交修改 |
| `split.json` / `result.json` 中 SHA-256 | 数据划分复核 |
| `model.json` | 模型权重来源、归一化、参数量和 MACs/FLOPs 口径 |
| `history.csv` / `curves.png` | 每轮训练与验证曲线 |
| `best.pt` | 验证最优模型及推理所需元数据 |
| `last.pt` | 含优化器和随机状态的完整恢复点 |
| `best_val_predictions.csv` | 最优 epoch 的逐图验证预测 |
| `result.json` | 完成状态、最优验证指标、耗时、峰值 CUDA 显存 |
| `failure.json` | 异常详情与是否有恢复点 |

VGG11 的全连接层参数较多，最佳权重约数百 MB，AdamW 恢复点更大。为整批实验、临时原子保存和预训练缓存预留数十 GB 的空间。GPU 峰值记录 allocated bytes；CPU 环境该值为 0，不代表 CPU 内存占用为零。

`summary.csv` 仅包含已完成运行；`progress.json` 统计完成的不同 T 编号，不将基线、合成检查、子集检查、重复 seed 或失败项当作新调参。汇总工具不会把测试指标用于选优。

## 选优与最终评估

```bash
python project.py select --epochs 20 --seeds 42 123 3407
python project.py suite --config-dir configs/final --resume --device cuda
```

`select` 只看完整筛选的验证指标，选择同一划分、epoch/batch 预算与训练 seed 的候选。输出配置和 `selection.json`，不覆盖已有选择目录。完整训练仍保持原来 8000/2000 的训练/验证划分，不把验证集并入训练。

```bash
python project.py evaluate --checkpoint outputs/F_vgg11/seed42/best.pt --split val
python project.py evaluate --checkpoint outputs/F_resnet18/seed42/best.pt --split val
python project.py evaluate --checkpoint outputs/F_vit_small/seed42/best.pt --split val
```

先完成验证集分析和补充优化。确定方案后，对每个最终模型/seed 执行一次：

```bash
python project.py evaluate --checkpoint outputs/F_resnet18/seed42/best.pt --split test --final-test
python project.py summarize
```

输出在运行目录下的 `eval_val/` 或 `eval_test/`。`metrics.json` 包括 Accuracy、Macro-F1、各类 precision/recall/F1、混淆矩阵和前向延迟。`predictions.csv` 保留官方原始索引，`errors.csv` 和 `error_gallery.png` 保留真实错分证据；无错误时不生成错误文件。已完成的评估目录不覆盖。

汇总会另外生成 `test_summary.csv` 与 `test_seed_summary.csv`，分别保留逐 seed 的最终测试结果及相同配置的均值/样本标准差；这些测试结果不进入 `select` 的筛选逻辑。

移动运行目录到另一台机器时，可通过 `--data-root` / `--split-file` 指定本地数据路径，但划分内容 SHA-256 必须一致。预测支持 RGB、灰度和 RGBA 文件，会转换为 RGB，并恢复训练时的模型归一化设置。模型只在猫狗两类之间输出概率，未定义其他类别的拒识能力。
