from __future__ import annotations

import torch
from torch import nn
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode

from catdog.config import Config

VIT_NAME = "vit_small_patch16_224.augreg_in1k"


def build_model(config: Config, *, load_pretrained: bool | None = None):
    pretrained = config.pretrained if load_pretrained is None else load_pretrained
    if config.model == "vgg11":
        weights = models.VGG11_Weights.IMAGENET1K_V1
        model = models.vgg11(weights=weights if pretrained else None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
        preset = weights.transforms()
        meta = {
            "architecture": "torchvision.vgg11",
            "weights": "VGG11_Weights.IMAGENET1K_V1",
            "url": weights.url,
            "mean": preset.mean,
            "std": preset.std,
            "interpolation": "bilinear",
            "resize_size": 256,
        }
    elif config.model == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        model = models.resnet18(weights=weights if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, 2)
        preset = weights.transforms()
        meta = {
            "architecture": "torchvision.resnet18",
            "weights": "ResNet18_Weights.IMAGENET1K_V1",
            "url": weights.url,
            "mean": preset.mean,
            "std": preset.std,
            "interpolation": "bilinear",
            "resize_size": 256,
        }
    else:
        import timm
        from timm.data import resolve_model_data_config

        model = timm.create_model(VIT_NAME, pretrained=pretrained, num_classes=2)
        preset = resolve_model_data_config(model)
        meta = {
            "architecture": VIT_NAME,
            "weights": VIT_NAME,
            "url": f"https://huggingface.co/timm/{VIT_NAME}",
            "mean": list(preset["mean"]),
            "std": list(preset["std"]),
            "interpolation": preset["interpolation"],
            "resize_size": int(config.image_size / preset["crop_pct"]),
        }
    meta |= {
        "pretrained_loaded": pretrained,
        "pretraining_data": "ImageNet-1k",
        "image_size": config.image_size,
        "fine_tuning": "all_parameters",
    }
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    return model, meta


def build_transforms(config: Config, meta: dict, train: bool):
    interpolation = InterpolationMode(meta["interpolation"])
    operations = [
        transforms.Resize(meta["resize_size"], interpolation=interpolation, antialias=True),
        transforms.CenterCrop(config.image_size),
    ]
    if train:
        if config.augmentation == "light_crop":
            operations = [
                transforms.RandomResizedCrop(
                    config.image_size,
                    scale=(0.85, 1.0),
                    ratio=(0.9, 1.1),
                    interpolation=interpolation,
                    antialias=True,
                )
            ]
        if config.augmentation != "none":
            operations.append(transforms.RandomHorizontalFlip())
        if config.augmentation == "color_jitter":
            operations.append(
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1)
            )
    operations += [transforms.ToTensor(), transforms.Normalize(meta["mean"], meta["std"])]
    return transforms.Compose(operations)


def profile_model(model, enabled: bool = True) -> dict:
    parameters = sum(p.numel() for p in model.parameters())
    info = {
        "parameters": parameters,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    if not enabled:
        return info | {"macs": None, "flops_2x_macs": None, "profile_status": "disabled"}
    from fvcore.nn import FlopCountAnalysis

    training = model.training
    model.eval()
    # Disable fused attention so fvcore can see the two matrix multiplies in each block.
    fused = [(m, m.fused_attn) for m in model.modules() if hasattr(m, "fused_attn")]
    try:
        for module, _ in fused:
            module.fused_attn = False
        with torch.no_grad():
            analysis = FlopCountAnalysis(model, torch.zeros(1, 3, 224, 224))
            analysis.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
            macs = analysis.total()
        return info | {
            "macs": macs,
            "flops_2x_macs": 2 * macs,
            "unsupported_ops": dict(analysis.unsupported_ops()),
            "profile_status": "fvcore_one_multiply_add_counts_as_one",
        }
    finally:
        for module, value in fused:
            module.fused_attn = value
        model.train(training)
