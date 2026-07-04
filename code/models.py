"""ViT/DeiT model builder with layer-wise LR decay support."""

import timm
import torch
import torch.nn as nn


def build_model(model_name: str = "vit_tiny_patch16_224",
                num_classes: int = 102,
                pretrained: bool = True) -> nn.Module:
    model = timm.create_model(model_name, pretrained=pretrained,
                               num_classes=num_classes)
    return model


def get_param_groups(model: nn.Module, base_lr: float,
                     decay_rate: float = 1.0, num_layers: int = None):
    """
    Layer-wise LR decay: lr for layer i = base_lr * decay_rate^(depth - i).
    decay_rate=1.0 disables decay (uniform LR).
    """
    if decay_rate == 1.0:
        return [{"params": model.parameters(), "lr": base_lr}]

    # ViT block names follow the pattern model.blocks.{i}.*
    param_groups = []
    named_params = list(model.named_parameters())

    # Determine total depth from block indices
    block_indices = set()
    for name, _ in named_params:
        parts = name.split(".")
        if "blocks" in parts:
            idx = parts.index("blocks")
            if idx + 1 < len(parts) and parts[idx + 1].isdigit():
                block_indices.add(int(parts[idx + 1]))
    depth = max(block_indices) + 1 if block_indices else 1

    assigned = set()
    for i in sorted(block_indices):
        lr_i = base_lr * (decay_rate ** (depth - i))
        group_params = [p for n, p in named_params
                        if f"blocks.{i}." in n and n not in assigned]
        for n, p in named_params:
            if f"blocks.{i}." in n:
                assigned.add(n)
        if group_params:
            param_groups.append({"params": group_params, "lr": lr_i})

    # remaining params (head, patch embed, etc.)
    remaining = [p for n, p in named_params if n not in assigned]
    if remaining:
        param_groups.append({"params": remaining, "lr": base_lr})

    return param_groups


def build_optimizer(model: nn.Module, optimizer_name: str,
                    lr: float, weight_decay: float,
                    decay_rate: float = 1.0):
    param_groups = get_param_groups(model, lr, decay_rate)
    name = optimizer_name.lower()
    if name == "adam":
        return torch.optim.Adam(param_groups, lr=lr,
                                weight_decay=weight_decay)
    elif name == "adamw":
        return torch.optim.AdamW(param_groups, lr=lr,
                                 weight_decay=weight_decay)
    elif name == "sgd":
        return torch.optim.SGD(param_groups, lr=lr, momentum=0.9,
                               weight_decay=weight_decay, nesterov=True)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")
