# 梁家程 · 本地推理接入

待发布的 catdog-demo.tar.gz 已在服务器生成，未上传 Release。包大小 1,080,663,103 字节，SHA-256 为 `8f219475c47b30b2576f03a4a03e846cc907255f2c74972622f90f761fa91edb`。四份权重校验通过，均用同一张验证图在 CPU 重新加载两次，两次结果完全一致。见 [实测概率](demo_checks.json)、[逐文件摘要](SHA256SUMS) 和 [打包日志](package.log)。此检查覆盖推理链路，不能证明任意外部图片都能正确识别。

无需 CIFAR-10 或预训练下载。使用 Python 3.12 与项目固定依赖，仓库根目录运行 `python -m pip install -e .`。将包解压到项目根目录，在 demo 目录运行 `sha256sum -c SHA256SUMS`，Windows 可用 `Get-FileHash *.pt` 对照摘要。仅加载项目交付的可信权重。

| 文件 | seed | 验证最佳轮 | 用途 |
|---|---:|---:|---|
| T03.pt | 42 | 9 | 默认 ViT-Small |
| V01.pt | 42 | 10 | VGG11 |
| O02.pt | 42 | 10 | ResNet18 |
| C2_V01.pt | 42 | 9 | 平滑版 VGG11 |

```python
from catdog.evaluate import predict


def classify(image_path, model_id="T03"):
    if model_id not in {"T03", "O02", "V01", "C2_V01"}:
        raise ValueError("Unknown model")
    result = predict(f"demo/{model_id}.pt", image_path, device="cpu")
    return {k: result[k] for k in ("predicted_class", "cat_probability", "dog_probability")}
```

输入图像由入口转为 RGB，读取 checkpoint 的模型元数据后执行推理变换。猫、狗对应索引 0、1，概率为 0 至 1 的数值。前端只接收以上三个字段并按百分比显示。单次调用会加载权重，服务常驻时可复用 load_trained 与 build_transforms，保持 eval 模式。不要把服务器路径返回给浏览器。模型仅做二选一，不具备其他物种拒识能力。
