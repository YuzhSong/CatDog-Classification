# ResNet18（组员 B）分析材料

> 负责人：吴琦（组员 B）<br>
> 模型 / 对照：ResNet18（ImageNet 预训练，全参数微调）/ B02<br>
> 范围：R01–R04 四组单因素调参；仅验证集 2,000 张，未使用测试集<br>
> 训练代码版本：`8cb3bf1`；分析材料基于结果提交 `1e84ee3`

本目录在总报告之外补齐组长交接要求中的配置 Review、逐组分析、模型模块小结和具体错分案例；总报告第 6 节保留简版，细节以本目录为准。所有数字都来自同一批已完成的验证集结果，没有重新训练，也没有改动任何配置。

## 文件索引

| 文件 | 内容 |
| --- | --- |
| [`CONFIG_REVIEW.md`](CONFIG_REVIEW.md) | R01–R04 四份配置 Review：继承关系、唯一变化、参数一致性、运行前检查与结论 |
| [`R01.md`](R01.md) | lr=3e-5：低学习率在 10 epoch 内欠拟合 |
| [`R02.md`](R02.md) | lr=3e-4：唯一 accuracy 略高，但只是 2 张图的误差重排 |
| [`R03.md`](R03.md) | wd=0：去掉权重衰减后狗类受损更明显 |
| [`R04.md`](R04.md) | color_jitter：top-1 略降，loss/ECE/Brier 最好 |
| [`MODEL_SUMMARY.md`](MODEL_SUMMARY.md) | ResNet18 的残差结构、模块实现、复杂度与本任务适配性 |
| [`ERROR_CASES.md`](ERROR_CASES.md) | R02 与 B02 的具体错分图、错分方向和跨组共同错误 |

## 阅读顺序

1. 先看 [`MODEL_SUMMARY.md`](MODEL_SUMMARY.md)，确认模型边界和残差结构；
2. 再看 [`CONFIG_REVIEW.md`](CONFIG_REVIEW.md)，确认四组只改了一个因素；
3. 逐份看 R01–R04，每份都按“基线问题与假设 → 同一最佳 checkpoint 的结果 → 曲线、错误与结论”组织；
4. 最后看 [`ERROR_CASES.md`](ERROR_CASES.md)，理解为什么 R02 的 +0.10pp 不能直接当成稳健提升。

总报告仍在 [`../../PHASE3_RESNET18_REPORT.md`](../../PHASE3_RESNET18_REPORT.md)；轻量证据在 [`../../evidence/phase3_resnet18/`](../../evidence/phase3_resnet18/)。若两者数字不一致，以 `docs/evidence/phase3_resnet18/summary.csv` 和原始 `result.json` 为准。

## 一句话结论

四组都没有取得稳健的 accuracy 提升：R02 高 0.10pp，但修正 52 张、新增 50 张，净 +2 张；R04 低 0.15pp，却把 val loss、ECE、Brier 都降到五组最好；R01 和 R03 分别因欠拟合、去掉正则而变差。单 seed、10 epoch、2,000 张验证集下，这些差异只能作为下一阶段复核的线索，不能当作最终结论。
