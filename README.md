# CatDog-Classification

**[第五阶段独立测试报告](docs/phase5/TEST_REPORT.md)** · [模型冻结清单](docs/phase5/FINAL_FREEZE.md) · [Demo 交接](docs/phase5/DEMO_HANDOFF.md)

已按冻结方案评估 7 组 × 3 个训练种子。以下第四阶段及更早的进度描述仅对应当时的研究状态。

**[第四阶段研究报告](docs/phase4/README.md)** · [答辩摘要](docs/phase4/DEFENSE.md) · [40 份验证记录](docs/phase4/validation.csv)

第四阶段已完成 25 次新训练，复用 15 份历史结果。以下早期方案保留供追溯，独立测试尚未执行。

**基于 CNN 与 Vision Transformer 的猫狗图像分类及性能优化研究**

Cat vs. Dog Classification: CNN and Vision Transformer Benchmark

使用 PyTorch，在 CIFAR-10 猫狗子集上比较 **VGG11、ResNet18、ViT-Small/16**。三个模型统一使用 ImageNet-1k 预训练权重、224×224 输入和全参数微调。仓库提供 3 组基线与 10 组控制变量调参配置，以及训练、恢复、验证、最终测试、单图预测和结果汇总工具。

当前交付的是实验框架和可执行方案；正式训练结果由实际运行生成。仓库中的配置数量不等于已完成实验数量。

单服务器协作、配置交接和最终交付见 [协作流程](docs/TEAM_WORKFLOW.md)。先运行三模型短试跑与基线，再由模型模块依据结果修订调参候选；现有 10 组配置是可执行起点。SSH 信息仅保存在本地忽略文件中。

初次本地检查与真实 4090 短试跑记录见 [验证记录](docs/VERIFICATION.md)。

第一阶段交付范围、补充问题处理和本地清理状态见 [第一阶段验收报告](docs/PHASE1_ACCEPTANCE.md)。后续训练在服务器执行，本地以源码、配置、文档和轻量证据为主。

**第二阶段 B01–B03 已完成**：三模型完整训练集、统一 10 epochs 的正式基线验证结果为 VGG11 92.10%、ResNet18 94.35%、ViT-Small/16 96.20%。完整指标、曲线和过拟合分析见 [Baseline 实验报告](docs/BASELINE_REPORT.md)。本阶段没有执行调参或独立测试。

**第三阶段准备入口：[五人任务交接与 Review](docs/PHASE3_HANDOFF.md)**。新方案位于 `configs/phase3/`：A 负责 VGG 的 V01–V04，B 负责 ResNet 的 R01–R04，C 负责 ViT 的 T01–T04；D 负责 PPT/原理/图表、Word/Demo/平台材料；项目负责人负责统筹、Review、结果整合和后续整体优化。12 组配置尚未正式运行；先 Review 再启动。旧 `configs/experiments/` 保留供历史兼容，新结果使用 `outputs/phase3/` 隔离同名 T 编号。

```bash
# 本次允许的检查：不训练，不下载数据或模型
python project.py check --config-dir configs/phase3
python project.py suite --config-dir configs/phase3 --dry-run
# 将来结果出现后生成相对 Baseline 的比较表，不启动最终训练
python project.py phase3-report --output-root outputs/phase3
```

当前训练成员直接复用服务器 `/root/.venvs/catdog/bin/python`。本地无需按下方历史安装示例下载训练依赖。四组运行、恢复、PR 协作及分析模板见交接文档；下方旧 13 组及最终训练命令是历史/后续流程，不属于本轮准备任务。

## 固定实验协议

| 项目 | 约定 |
| --- | --- |
| 原始数据 | CIFAR-10 官方 Python 版，仅原始类别 cat=3、dog=5 |
| 标签映射 | cat → 0，dog → 1 |
| 训练集 | 官方训练集内分层抽样，8000 张，每类 4000 |
| 验证集 | 官方训练集剩余 2000 张，每类 1000 |
| 测试集 | 官方测试集猫狗共 2000 张，保持独立 |
| 划分随机种子 | 42；与训练 seed 分开，重复实验不改变数据划分 |
| 初始训练策略 | AdamW，LR=1e-4，WD=0.01，Batch=32，10 epochs |
| 学习率策略 | 按总训练步数的 5% warmup，再 cosine 衰减 |
| 数据增强 | 基线仅随机水平翻转；归一化和插值遵循各自预训练配置 |
| 模型选择 | 验证准确率最高；相同时取验证 loss 更低的 epoch |
| 最终训练 | 每种架构按验证集选配置，统一 20 epochs；可重复 3 seeds |

32×32 放大到 224×224 不会增加原始细节；比较结果代表这些预训练模型在该低分辨率任务上的迁移表现。三种权重虽均来自 ImageNet-1k，预训练训练配方仍有差异，不能把结果完全归因于网络架构。

## 安装

推荐 **Python 3.12**，支持 3.11–3.12。先在项目目录建立虚拟环境。

Windows PowerShell：

```powershell
uv venv --seed --python 3.12 .venv
# 仅 CPU 的本地开发/检查环境
uv pip install --python .venv\Scripts\python.exe torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv\Scripts\python.exe -e '.[dev]'
.venv\Scripts\python.exe project.py check
```

Linux / RTX 4090：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# CUDA 12.4 版，服务器需有匹配的 NVIDIA 驱动
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e '.[dev]'
python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))'
```

也可不使用 uv，改用 `python -m venv` / `python -m pip`。CPU 与 CUDA 环境分别安装；项目不会自动租用服务器或开始正式批量训练。完整流程见 [4090 运行指南](docs/RUNBOOK.md)。

## 从数据到实验

以下命令均在仓库根目录执行；Windows 未激活环境时，将 `python` 换为 `.venv\Scripts\python.exe`。

```bash
# 1. 下载并校验官方数据，生成固定索引文件；已存在的划分只校验，不覆盖
python project.py prepare --download

# 2. 检查 3 基线 + 10 个单因素变化，或查看批量计划
python project.py check
python project.py suite --dry-run

# 3. 离线合成图像检查，不下载预训练权重，不计入正式实验
python project.py smoke --models resnet18 --device cpu

# 可在服务器上做三个预训练模型的真实数据短试跑并估算用时
python project.py suite --config-dir configs/quick --device cuda --resume --retries 1
python project.py timings

# 4. 三模型基线；首次运行会下载各自预训练权重
python project.py suite --ids B01 B02 B03 --device cuda

# 5. 全部 13 组；跳过完成项，恢复有 epoch 检查点的中断项
python project.py suite --resume --keep-going --device cuda

# 6. 查看真实实验进度和汇总
python project.py summarize

# 7. 按验证结果生成最终配置，可选三个 seed
python project.py select --epochs 20 --seeds 42 123 3407
python project.py suite --config-dir configs/final --resume --device cuda

# 8. 先做验证集错误分析，据此设计补充改进实验
python project.py evaluate --checkpoint outputs/F_resnet18/seed42/best.pt --split val

# 9. 锁定最终方案后才使用独立测试集
python project.py evaluate --checkpoint outputs/F_resnet18/seed42/best.pt --split test --final-test

# 10. 单张图片预测
python project.py predict --checkpoint outputs/F_resnet18/seed42/best.pt --image path/to/cat.jpg
```

`smoke` 默认运行三个真实架构的完整合成数据训练流程，VGG11 在 CPU 上较慢且检查点较大；快速检查可先指定 ResNet18。10% 真实数据试跑的配置示例见运行指南。训练入口不读取测试图片来计算指标；`prepare` 只验证官方文件及测试索引。筛选、错误分析和改进选择都用验证集，独立测试用于最终报告。

## 文件结构

```text
configs/base.yaml            # 所有模型共用的训练预算与基础设置
configs/experiments/*.yaml   # 13 组实验；继承基础配置并声明对照组
src/catdog/                  # 数据、模型、训练、评估、汇总和 CLI
tests/                       # 数据隔离、实验协议、指标、断点恢复和测试集门禁
docs/EXPERIMENT_PLAN.md      # 实验编号、控制变量、研究问题及补充优化流程
docs/RUNBOOK.md              # 本地/4090 操作与输出解释
docs/REPORT_OUTLINE.md       # 报告提纲与结果证据清单
notebooks/                  # Notebook 入口与运行说明
scripts/                    # 4090 环境、后台队列和结果备份
.github/workflows/ci.yml     # 无需数据下载或 GPU 的自动检查
```

每个运行目录 `outputs/<实验ID>/seed<seed>/` 保存配置、划分副本及 SHA-256、软件与 Git 信息、模型复杂度、每轮 loss/accuracy/F1、训练曲线、最佳权重、含优化器/调度器/AMP/RNG 的 epoch 检查点、最佳验证预测和资源记录。失败项保留 `failure.json`，中断从最近一次完整 epoch 恢复。

`outputs/summary.csv` 汇总已完成训练，`seed_summary.csv` 汇总相同配置多种 seed 的验证均值与样本标准差，`progress.json` 区分计划和真实完成的调参数量。验证/测试评估各自输出预测表、混淆矩阵和真实误分类图片。最终测试完成后再运行 `summarize`，会单独生成 `test_summary.csv` 和 `test_seed_summary.csv`，包含测试指标及多 seed 的均值/样本标准差。数据、权重、生成结果和环境目录均不提交 Git。

## 开发检查

```bash
ruff check .
ruff format --check .
pytest -q
```

自动测试包含模拟训练中断并对比恢复后的权重与连续训练是否一致。课程平台提交需单独验证其环境；参见 [Notebook 说明](notebooks/README.md)。

## 数据与模型来源

- [CIFAR-10 官方说明与下载](https://www.cs.toronto.edu/~kriz/cifar.html)
- [Torchvision VGG11 权重与预处理](https://docs.pytorch.org/vision/0.21/models/generated/torchvision.models.vgg11.html)
- [Torchvision ResNet18 权重与预处理](https://docs.pytorch.org/vision/0.21/models/generated/torchvision.models.resnet18.html)
- [timm ViT-Small ImageNet-1k 权重](https://huggingface.co/timm/vit_small_patch16_224.augreg_in1k)
- [PyTorch 安装与运行环境](https://pytorch.org/get-started/locally/)
