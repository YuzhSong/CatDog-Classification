# 第三阶段：五人交接与配置 Review

本阶段仅完成工程准备，**12 组正式调参尚未运行**。队列必须在任务分发与配置 Review 完成后人工启动。现有服务器 SSH 当前无法握手；确认实例已启动且 SSH 恢复后复用原环境，不重建框架。

## 从哪里开始

先读 README、[Baseline 报告](BASELINE_REPORT.md)、本页、自己的四份 YAML，再看[分析模板](templates/EXPERIMENT_ANALYSIS.md)。无需理解或修改训练循环即可开展实验。

课程项目研究 CNN 与 Transformer 在 CIFAR-10 猫狗任务上的迁移表现。依据前期课程材料解读，两个经典 CNN 对应模型尝试要求，至少十次有真实记录的参数尝试对应调参要求；另需分析、答辩、报告和平台提交。最终评分以课程原文件及教师通知为准，12 份配置本身不算 12 次实验。

已完成的同条件 seed=42 Baseline：

| 对照 | 模型 | Accuracy | Macro-F1 | 同一最佳 Epoch Loss | Epoch | 观察 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| B01 | VGG11 | 92.10% | 0.92099 | 0.33144 | 7 | 过拟合明显 |
| B02 | ResNet18 | 94.35% | 0.94350 | 0.17502 | 8 | 后期较稳定 |
| B03 | ViT-Small/16 | 96.20% | 0.96200 | 0.14550 | 9 | Accuracy 高但验证 Loss 曾回升 |

这些是验证集指标；不能标成独立测试成绩。原始证据在 `docs/evidence/baseline_seed42/`，权重留在服务器。

## 五人分工与交付

| 角色 | 负责范围 | 交付成果 |
| --- | --- | --- |
| 组员 A | VGG11，V01–V04 | 4 个配置 Review、4 份实验分析、模型模块小结、原理与错分案例说明 |
| 组员 B | ResNet18，R01–R04 | 同上，解释残差结构及验证平台与参数敏感性 |
| 组员 C | ViT-Small，T01–T04 | 4 个配置 Review、4 份实验分析、ViT 模块小结、原理与错分案例说明 |
| 组员 D | PPT、模型原理与图表整合；Word 报告、预测 Demo、AI Studio 材料 | 使用 [PPT 提纲](templates/PRESENTATION_OUTLINE.md) 和 [交付清单](templates/REPORT_DEMO_SUBMISSION.md)；交付演示文稿/讲稿、图表来源、报告初稿、Demo 说明、平台验证与提交清单 |
| 项目负责人 | 公共协议、配置 Review、服务器队列、结果整合及后续整体优化 | 队列日志、12 组汇总、三模型优选依据；下一阶段的整体优化方案与验证由负责人开展 |

角色不是系统账号，SSH 凭据私下交接，不写入配置、PR 或截图。A/B/C 各自提供模型原理、曲线和分析给 D；D 整理展示材料，不代替模型负责人解释实验。D 现在即可整理 Baseline 和材料框架，不填写尚不存在的调参成绩。整体优化仍是下一阶段，本次不执行。

## 12 组配置与唯一变化

全部位于 `configs/phase3/`，继承对应 Baseline。`owner_role` 为角色，`baseline` 为对照编号，`changed_factor` 为唯一因素，`hypothesis` 写研究问题。

| 编号 | 对照 | 唯一变化 | 需要回答的问题 |
| --- | --- | --- | --- |
| V01 | B01 | LR=3e-5 | 能否缓解波动、改善验证表现？ |
| V02 | B01 | LR=3e-4 | 更大步长的收敛与泛化代价是什么？ |
| V03 | B01 | ColorJitter | 是否缓解过拟合？ |
| V04 | B01 | WD=0.05 | 更强正则化是否有效？ |
| R01 | B02 | LR=3e-5 | 能否改善验证平台？ |
| R02 | B02 | LR=3e-4 | 是否改善收敛效率？ |
| R03 | B02 | WD=0 | 去掉正则化是否扩大泛化差距？ |
| R04 | B02 | ColorJitter | 轻度增强是否有益？ |
| T01 | B03 | LR=3e-5 | 能否保持 Accuracy 并降低验证 Loss？ |
| T02 | B03 | LR=3e-4 | 对微调稳定性有何影响？ |
| T03 | B03 | WD=0.05 | 是否减轻验证 Loss 回升？ |
| T04 | B03 | ColorJitter | 是否改善低分辨率迁移泛化？ |

增强复用现有实现：水平翻转保留；brightness=0.15（系数 0.85–1.15）、contrast=0.15、saturation=0.10（0.90–1.10），不扰动 hue、不新增裁剪。验证预处理不变。32×32 原图不适合以强裁剪作为这批实验的隐藏变化。

锁定 8000/2000/2000 划分、seed=42、10 epochs、batch=32、AdamW、5% warmup + cosine、预训练来源及全参数微调。校验以归档 Baseline 配置为依据，不能通过一起修改 `base.yaml` 绕过协议。不要更改共享基线或训练核心；Review 前仅修改自己 YAML 的那个因素及假设。已跑过的配置不能原地改参数后续训，应先由负责人规划新编号/方案版本。

YAML 学习率请写 `0.00003` / `0.0003`；不要写可能被 PyYAML 当作字符串的 `3e-5`。数值类型错误会给出配置错误提示。

## 编号兼容与结果位置

旧 `configs/experiments/T01–T10` 全部保留，旧 T01 是 VGG，而新 T01 是 ViT。必须始终使用 `--config-dir configs/phase3` 或完整新文件路径。新结果在 `outputs/phase3/<ID>/seed42/`，旧结果在 `outputs/<ID>/seed42/`，不会撞目录。ID 在本方案内唯一，完整身份为 `(plan, experiment_id, seed)`。

旧 `check`、旧 `select` 仍服务历史 13 组方案。新方案用 `check --config-dir configs/phase3` 和 `phase3-report`，不要用旧 `select` 决定本轮优选。

## 操作步骤

服务器从 `/root/CatDog-Classification` 工作，使用已存在的 `/root/.venvs/catdog/bin/python`。本地仅编辑源码/配置/文档；无需下载数据和权重。

本次由于 SSH 无法握手，没有把新代码自动同步到服务器。连接恢复后先确认工作区无未提交修改，再更新到团队已 Review 的版本；有修改先协调保留，不执行强制覆盖：

```bash
cd /root/CatDog-Classification
git status --short
# 工作区干净且团队同意更新后执行；HTTPS 获取公开仓库无需上传私钥
git fetch https://github.com/YuzhSong/CatDog-Classification.git main
git merge --ff-only FETCH_HEAD
git rev-parse HEAD
```

确认 commit 与 Review 记录一致，再执行下方 check/dry-run。后续模型实验仍复用已有环境和数据，无需重新安装训练框架。

Review 前仅执行无训练检查：

```bash
export PYTHON_BIN=/root/.venvs/catdog/bin/python
$PYTHON_BIN project.py check --config-dir configs/phase3
$PYTHON_BIN project.py suite --config-dir configs/phase3 --dry-run
# 只看自己的四组计划，例如 A；B 改为 R01 R02 R03 R04，C 改为 T01 T02 T03 T04
$PYTHON_BIN project.py suite --config-dir configs/phase3 --ids V01 V02 V03 V04 --dry-run
```

以下命令**只在分发及 Review 完成、确认 GPU 空闲后使用**，本次未执行：

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1
# A 的四组；B/C 替换 ID 即可
bash scripts/start_queue.sh --config-dir configs/phase3 --ids V01 V02 V03 V04 --device cuda --resume --retries 1 --keep-going
# 或由负责人一次顺序运行全部 12 组；与上面选择一种，勿同时启动
bash scripts/start_queue.sh --config-dir configs/phase3 --device cuda --resume --retries 1 --keep-going
tail -f "$(cat outputs/queue/latest_log.txt)"
# 单配置入口（仍仅在获准启动后使用）
$PYTHON_BIN project.py train --config configs/phase3/V01_vgg11.yaml --device cuda --resume
```

`--resume` 跳过已完成项、恢复最近完整 epoch；无完整 epoch 且有相同配置失败记录时从头重试。持续 OOM 应分析原因，不能偷偷自动改 batch。文件锁防止同 GPU 训练并发；队列由一名值守者协调启动，不要求大家同时登录。后台日志及恢复点仍复用原实现。

每组保留 config/environment/model/result、history/curves、best.pt/last.pt、最佳验证预测、失败记录。分析必须使用同一个 Accuracy 最优 checkpoint 的 Accuracy、F1、Loss 和 Epoch，不能拼接不同轮的最好数字。权重留服务器，Git 只交轻量证据。

## GitHub 协作

从更新后的 main 建分支：A 用 `phase3/vgg-a`，B 用 `phase3/resnet-b`，C 用 `phase3/vit-c`，D 用 `docs/deliverables-d`；负责人负责公共 Review 和后续优化分支。每人仅修改自己的配置和 `docs/analysis/<模型>/` 或相应材料目录，复制模板后填写；不要同时改 README、base.yaml、公共汇总 CSV 和训练核心。通过 PR 提交，负责人 Review 单因素、假设、无敏感文件及 CI 后合并。

配置 PR 与结果 PR 分开。服务器启动前固定一个已 Review 的 commit，运行期间不 pull 或修改配置。结果 PR 附实验 ID、commit、验证指标、曲线、错误案例和是否保留的理由。不要提交 `.venv`、data、outputs 整目录或权重，逐个选择轻量文件；SSH 文件已忽略。负责人统一生成比较表，D 从固定版本取图，避免不同报告使用不同成绩。

## 后续选优与分析

运行结果出现后执行：

```bash
$PYTHON_BIN project.py phase3-report --output-root outputs/phase3
```

该命令不训练、不推理测试集，复用现有汇总，输出 `summary.csv`、`baseline_comparison.csv` 和 `phase3_selection.json`。待完成行留空指标并标 `pending`，不伪造结果；计算 Accuracy 的百分点变化、F1 和 Loss 的差值。未满 12 组时只给临时选择；全部完成后每模型在 Baseline 与四个候选中按验证 Accuracy、再按低 Loss 选优，完全相同时保留 Baseline。弱于 Baseline 的实验不必强行选中。

负责人还需检查曲线、错误类型和运行协议是否可信。一次 seed 的提升不能直接称统计显著；不能据测试集选择参数。下一阶段是否延长训练、多 seed、做针对性优化或测试，应另行决定，本阶段不自动执行。
