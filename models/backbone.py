"""
backbone.py
-----------
Loads a pretrained backbone via timm for feature extraction / fine-tuning.

Supported:
  - DINOv2 ViT-S/B/L (self-supervised, timm `*_dinov2.lvd142m`)
  - MegaDescriptor-L-384 / -B-224 (BVRA, Swin-L / Swin-B, supervised animal
    re-ID pretraining; Čermák et al., WACV 2024) — used as an alternative
    backbone for the Reviewer-2 benchmark, fine-tuned with the *same* ArcFace
    recipe as DINOv2.

Default: ViT-Small/14 (384-dim) — good speed/quality trade-off for a baseline.
"""

import torch
import torch.nn as nn
import timm

from Data.dataset import IMAGENET_MEAN, IMAGENET_STD


BACKBONE_CONFIGS = {
    "dinov2_s": "vit_small_patch14_dinov2.lvd142m",   # 384-dim
    "dinov2_b": "vit_base_patch14_dinov2.lvd142m",    # 768-dim
    "dinov2_l": "vit_large_patch14_dinov2.lvd142m",   # 1024-dim
    "megadescriptor_l": "hf-hub:BVRA/MegaDescriptor-L-384",  # Swin-L, 1536-dim
    "megadescriptor_b": "hf-hub:BVRA/MegaDescriptor-B-224",  # Swin-B, 1024-dim
}

EMBEDDING_DIMS = {
    "dinov2_s": 384,
    "dinov2_b": 768,
    "dinov2_l": 1024,
    "megadescriptor_l": 1536,
    "megadescriptor_b": 1024,
}

# Model-specific input preprocessing (applied identically in training,
# validation and embedding extraction; augmentations are shared across all
# backbones and come on top of this).
#   resize="letterbox": aspect-preserving resize + zero pad (DINOv2 pipeline)
#   resize="stretch"  : Resize((s, s)) as on the MegaDescriptor model card —
#                       identical to the frozen MegaDescriptor benchmark
#                       (scripts/eval_megadescriptor.py). Swin needs a fixed
#                       input size, so the native resolution is used.
_DINO_PREPROC = dict(img_size=518, resize="letterbox", mean=IMAGENET_MEAN, std=IMAGENET_STD)
_MD_MEAN_STD = dict(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))  # model card
BACKBONE_PREPROC = {
    "dinov2_s": _DINO_PREPROC,
    "dinov2_b": _DINO_PREPROC,
    "dinov2_l": _DINO_PREPROC,
    "megadescriptor_l": dict(img_size=384, resize="stretch", **_MD_MEAN_STD),
    "megadescriptor_b": dict(img_size=224, resize="stretch", **_MD_MEAN_STD),
}


def is_megadescriptor(name: str) -> bool:
    return name.startswith("megadescriptor")


def preproc_for(name: str) -> dict:
    """Default preprocessing for a backbone (DINOv2 pipeline for unknown names)."""
    return dict(BACKBONE_PREPROC.get(name, _DINO_PREPROC))


def build_backbone(
    name: str = "dinov2_s",
    frozen: bool = True,
    device: str | None = None,
) -> nn.Module:
    """
    Return a pretrained backbone with the classification head removed.

    Args:
        name:   key in BACKBONE_CONFIGS or a full timm model string
        frozen: freeze all parameters (eval-only feature extractor)
        device: 'cuda' | 'mps' | 'cpu'; auto-detected if None
    """
    model_name = BACKBONE_CONFIGS.get(name, name)
    if is_megadescriptor(name):
        # Swin: fixed input size, no dynamic_img_size. timm's Swin default
        # drop_path_rate (0.1–0.2) is set to 0 so that the regularisation
        # matches the DINOv2 backbones (timm default drop_path_rate=0).
        model = timm.create_model(model_name, pretrained=True, num_classes=0,
                                  drop_path_rate=0.0)
    else:
        model = timm.create_model(model_name, pretrained=True, num_classes=0,
                                  dynamic_img_size=True)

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


def transformer_blocks(backbone: nn.Module) -> list[nn.Module]:
    """Ordered (input → output) list of the backbone's transformer blocks.

    ViT (DINOv2): `backbone.blocks`.
    Swin (MegaDescriptor): blocks of all stages flattened, depths (2, 2, 18, 2)
    for Swin-L/B = 24 blocks.
    """
    if hasattr(backbone, "blocks"):
        return list(backbone.blocks)
    if hasattr(backbone, "layers"):
        return [b for stage in backbone.layers for b in stage.blocks]
    raise ValueError(f"Unsupported backbone type: {type(backbone).__name__}")


def trainable_suffix(backbone: nn.Module, n: int) -> list[nn.Module]:
    """Modules to unfreeze when fine-tuning the last *n* transformer blocks.

    For Swin, the PatchMerging (downsample) layers that sit *between* unfrozen
    blocks are included as well — otherwise a frozen layer would be sandwiched
    inside the trainable part of the network. E.g. Swin-L, n=6:
    last 4 blocks of stage 3 + stage-4 PatchMerging + both stage-4 blocks.
    The final norm is handled by the caller.
    """
    if n <= 0:
        return []
    if hasattr(backbone, "blocks"):
        return list(backbone.blocks)[-n:]

    seq = []  # ordered: (module, is_block)
    for stage in backbone.layers:
        if not isinstance(stage.downsample, nn.Identity):
            seq.append((stage.downsample, False))
        seq += [(b, True) for b in stage.blocks]
    n_blocks = sum(is_b for _, is_b in seq)
    n = min(n, n_blocks)
    seen, start = 0, len(seq)
    for i in range(len(seq) - 1, -1, -1):
        if seq[i][1]:
            seen += 1
            if seen == n:
                start = i
                break
    return [m for m, _ in seq[start:]]


def embedding_dim(name: str = "dinov2_s") -> int:
    return EMBEDDING_DIMS.get(name, 384)
