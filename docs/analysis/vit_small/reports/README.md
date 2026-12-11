# 分析报告索引

- [四组实验分析](experiments/)：T01、T02、T03、T04 的配置变化、指标、曲线与结论。
- [模型原理](MODEL_PRINCIPLES.md)：ViT-Small/16 的输入处理、Transformer 结构与本任务适用边界。
- [配置检查](CONFIG_REVIEW.md)：确认四组实验各自只改变一个因素。
- [错例与校准分析](ERROR_CASES.md)：类别 Recall、ECE/Brier、置信度和典型错误。
- [配对不确定性分析](PAIRED_UNCERTAINTY.md)：单 seed 验证差值的 bootstrap 区间与 McNemar 检验。
- [统一坐标曲线说明](NORMALIZED_CURVES_EXPLANATION.md)：解释原始曲线和重绘曲线的用途差异。

阅读建议：先看模型原理与配置检查，再读四组实验，最后查看错例及不确定性分析。
