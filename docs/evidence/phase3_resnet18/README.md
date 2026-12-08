# ResNet18 Phase3 证据目录

本目录是吴琦负责的 ResNet18 四组单因素调参（R01–R04）及 B02 对照的轻量证据，配套报告：[`docs/PHASE3_RESNET18_REPORT.md`](../../PHASE3_RESNET18_REPORT.md)。

## 运行信息

- 代码版本：`8cb3bf1`
- 服务器：`/root/CatDog-Classification`，虚拟环境 `/root/.venvs/catdog`
- GPU：单张 RTX 4090
- 数据划分：`data/splits/cifar10_catdog_seed42.json`
- split SHA-256：`c7a9d1dce2b836a300d6382d0d5cd6be86cfb22ef15d612ec167f7ea2f43913e`
- 训练：8,000 张（猫/狗各 4,000），10 epochs，batch 32，seed 42
- 验证：2,000 张（各 1,000）；**未使用测试集**
- 运行日期：2026-12-08

## 目录

```text
summary.csv                 五组汇总（accuracy/F1/loss/gap/ECE/Brier/错误重叠）
comparison.png              accuracy、loss、曲线、gap 四联图
raw/B02/seed42/             基线：result/history/predictions/curves/eval_val
raw/R01/seed42/             lr=3e-5
raw/R02/seed42/             lr=3e-4
raw/R03/seed42/             weight_decay=0
raw/R04/seed42/             color_jitter
```

每个 `seed42/` 包含：

- `result.json`：best epoch、best_val（accuracy/macro-F1/混淆矩阵/每类 P/R/F1）、config fingerprint、split SHA、训练时长
- `history.csv`：10 轮 train/val loss、accuracy、learning rate
- `best_val_predictions.csv`：2,000 张验证图的逐图预测与概率
- `curves.png`：训练曲线
- `eval_val/metrics.json`：验证集评估汇总（含单图 FP32 延迟）
- `eval_val/confusion_matrix.png`、`eval_val/errors.csv`

## 关键结果

| ID | 变化 | Best epoch | Val Acc | Val loss@best | ECE10 | 错分 |
|---|---|---:|---:|---:|---:|---:|
| B02 | 基线 | 8 | 94.35% | 0.17502 | 0.0278 | 113 |
| R01 | lr=3e-5 | 9 | 93.10% | 0.20113 | 0.0311 | 138 |
| R02 | lr=3e-4 | 10 | 94.45% | 0.17844 | 0.0269 | 111 |
| R03 | wd=0 | 9 | 94.00% | 0.19380 | 0.0325 | 120 |
| R04 | color_jitter | 8 | 94.20% | 0.14830 | 0.0232 | 116 |

结论：R02 的 +0.10pp 仅为 2 张图（修正 52、新增 50），单 seed 下不能视为稳健提升；R04 top-1 略低但 loss/ECE/Brier 最好，属于校准改善。详见报告。

## 复现

```bash
cd /root/CatDog-Classification
/root/.venvs/catdog/bin/python project.py train --config configs/phase3/R01_resnet18.yaml
/root/.venvs/catdog/bin/python project.py evaluate \
  --checkpoint outputs/phase3/R01/seed42/best.pt --split val
```

`R01` 换成 `R02`/`R03`/`R04` 即可。不要用 `--split test`，除非已经进入最终方案锁定阶段并且使用 `--final-test`。
