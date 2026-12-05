# Notebook 入口

`01_workflow.ipynb` 是现有 CLI 的 Notebook 入口，复用 `src/catdog`，避免出现一套脚本和另一套 Notebook 的不同实现。请从仓库根目录启动 Jupyter：

```bash
python -m pip install -e '.[notebook]'
jupyter lab
```

Notebook 默认只做环境与计划检查，不自动下载数据、启动长时间训练或使用测试集。先按运行指南完成环境确认，再手动添加/运行训练命令。

最终如需提交百度 AI Studio，应上传源代码、配置、Notebook、真实结果和课程要求的报告，并在目标 Notebook 环境中单独验证依赖安装和运行方式。这里没有假定 AI Studio 已经支持该 PyTorch/CUDA 环境，也没有执行平台作业提交。外部 4090 训练与课程平台提交是两个步骤。
