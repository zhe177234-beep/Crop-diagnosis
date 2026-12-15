"""Model factory for the planned baseline architectures."""
from __future__ import annotations

import torch
from torch import nn
from torchvision import models


def create_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    key = name.strip().lower().replace("-", "_")
    if key == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model
    if key == "efficientnet_v2_s":
        weights = models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_v2_s(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model
    if key == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = models.convnext_tiny(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model
    raise ValueError(
        "unsupported model: "
        f"{name!r}; choose mobilenet_v3_large, efficientnet_v2_s, or convnext_tiny"
    )


def parameter_groups(model: nn.Module, lr_backbone: float, lr_head: float, weight_decay: float):
    head_params, backbone_params = [], []
    for param_name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param_name.startswith(("classifier", "fc", "head")):
            head_params.append(param)
        else:
            backbone_params.append(param)
    return [
        {"params": backbone_params, "lr": lr_backbone, "weight_decay": weight_decay},
        {"params": head_params, "lr": lr_head, "weight_decay": weight_decay},
    ]
