# 梁家程 · 本地推理接入

计划交付的包为 catdog-demo.tar.gz，使用前核对本目录中的实测验收记录及校验和。没有 demo_checks.json 时仅可据此开发接口，不能宣称权重已验收。无需 CIFAR-10 或预训练下载。使用项目固定依赖与本分支 Python 代码，解包后在模型目录执行 `sha256sum -c SHA256SUMS`，仅加载项目交付的可信权重。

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
