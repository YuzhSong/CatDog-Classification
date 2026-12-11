# ViT-Small 配置检查

四组实验均从 B03 继承。数据划分、模型、训练轮数、优化器、调度器、batch size、warmup、输入尺寸和随机种子全部保持不变；每组只改动一个设计好的因素。

| 实验 | 唯一变化字段 | B03 值 | 实验值 | 要验证的问题 |
|---|---|---:|---:|---|
| T01 | learning_rate | 0.0001 | 0.00003 | 更低学习率能否降低验证 Loss，同时保持 Accuracy？ |
| T02 | learning_rate | 0.0001 | 0.0003 | 更高学习率能否加快收敛，还是会造成不稳定？ |
| T03 | weight_decay | 0.01 | 0.05 | 更强正则化能否改善验证集泛化？ |
| T04 | augmentation | flip | color_jitter | 轻度颜色扰动能否改善迁移泛化？ |

T04 的 color_jitter 保留原有水平翻转，并增加 brightness=0.15、contrast=0.15、saturation=0.10。四组配置在入队前均通过 phase3 配置检查和 dry-run；实际运行配置保存在 `../evidence/T0*/config.yaml`。
