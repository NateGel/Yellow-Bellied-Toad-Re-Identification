"""
backbone.py
-----------
Loads a pretrained DINOv2 backbone via timm for feature extraction.

Default: ViT-Small/14 (384-dim) — good speed/quality trade-off for a baseline.
Switch to 'dinov2_b' (768-dim) before fine-tuning if resources allow.
"""

import torch
import torch.nn as nn
import timm


BACKBONE_CONFIGS = {
    "dinov2_s": "vit_small_patch14_dinov2.lvd142m",   # 384-dim
    "dinov2_b": "vit_base_patch14_dinov2.lvd142m",    # 768-dim
    "dinov2_l": "vit_large_patch14_dinov2.lvd142m",   # 1024-dim
}

EMBEDDING_DIMS = {
    "dinov2_s": 384,
    "dinov2_b": 768,
    "dinov2_l": 1024,
}


def build_backbone(
    name: str = "dinov2_s",
    frozen: bool = True,
    device: str | None = None,
) -> nn.Module:
    """
    Return a DINOv2 backbone with the classification head removed.

    Args:
        name:   key in BACKBONE_CONFIGS or a full timm model string
        frozen: freeze all parameters (eval-only feature extractor)
        device: 'cuda' | 'mps' | 'cpu'; auto-detected if None
    """
    model_name = BACKBONE_CONFIGS.get(name, name)
    model = timm.create_model(model_name, pretrained=True, num_classes=0, dynamic_img_size=True)

    if frozen:
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()

    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    return model.to(device)


def embedding_dim(name: str = "dinov2_s") -> int:
    return EMBEDDING_DIMS.get(name, 384)
