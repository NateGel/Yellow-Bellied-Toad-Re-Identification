"""
model.py
--------
Fine-tuneable re-ID model: pretrained backbone (DINOv2 ViT or MegaDescriptor
Swin) + L2-normalised projection head.

The model outputs unit-norm embeddings suitable for:
  - ArcFace loss during training (pytorch-metric-learning handles the classifier)
  - Cosine-similarity retrieval at inference (identical to baseline pipeline)

Usage:
    from models.model import ToadReIDModel

    model = ToadReIDModel(backbone_name="dinov2_s", embed_dim=256,
                          freeze_backbone=True, unfreeze_last_n=0)
    # Phase 2: unfreeze last 4 blocks
    model._unfreeze_last_n_blocks(4)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.backbone import (build_backbone, EMBEDDING_DIMS,
                             transformer_blocks, trainable_suffix)


class ToadReIDModel(nn.Module):
    """
    DINOv2 backbone + single-layer projection head (Linear → BN) → L2 norm.

    Training mode:  model(imgs) → L2-normed embeddings  →  ArcFaceLoss
    Inference mode: embeddings are unit-norm → cosine / dot-product retrieval

    Args:
        backbone_name:   'dinov2_s' | 'dinov2_b' | 'dinov2_l' |
                         'megadescriptor_l' | 'megadescriptor_b'
        embed_dim:       output embedding dimensionality (default 256)
        freeze_backbone: freeze all backbone weights on construction
        unfreeze_last_n: immediately unfreeze this many ViT blocks from the end
                         (applied after freeze_backbone, so 0 keeps backbone frozen)
    """

    def __init__(
        self,
        backbone_name: str = "dinov2_s",
        embed_dim: int = 256,
        freeze_backbone: bool = True,
        unfreeze_last_n: int = 0,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.embed_dim = embed_dim

        self.backbone = build_backbone(name=backbone_name, frozen=freeze_backbone)
        backbone_dim = EMBEDDING_DIMS.get(backbone_name, 384)

        # Two-layer projection head: backbone_dim → hidden → embed_dim.
        # The intermediate ReLU adds non-linearity for more discriminative
        # embeddings while the final BN + L2-norm keeps cosine retrieval clean.
        hidden_dim = backbone_dim  # e.g. 384 for dinov2_s, 768 for dinov2_b
        self.projector = nn.Sequential(
            nn.Linear(backbone_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, embed_dim),
            nn.BatchNorm1d(embed_dim),
        )

        if unfreeze_last_n > 0:
            self._unfreeze_last_n_blocks(unfreeze_last_n)

    # ── Freeze helpers ────────────────────────────────────────────────────────

    def _unfreeze_last_n_blocks(self, n: int) -> None:
        """Unfreeze the last *n* transformer blocks and the final LayerNorm.

        Swin (MegaDescriptor): blocks are counted across stages; PatchMerging
        layers inside the unfrozen suffix are unfrozen too (see
        models.backbone.trainable_suffix).
        """
        for module in trainable_suffix(self.backbone, n):
            for p in module.parameters():
                p.requires_grad_(True)
        # Final norm after the transformer blocks
        if hasattr(self.backbone, "norm"):
            for p in self.backbone.norm.parameters():
                p.requires_grad_(True)

    def freeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad_(False)

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return L2-normalised embeddings, shape (B, embed_dim)."""
        features = self.backbone(x)          # (B, backbone_dim)
        emb = self.projector(features)        # (B, embed_dim)
        return F.normalize(emb, dim=1)        # unit sphere

    # ── Train / eval mode ─────────────────────────────────────────────────────

    def train_mode(self) -> None:
        """
        Set correct training mode:
          - projector always in train (BN uses batch stats)
          - backbone in train only for the unfrozen blocks; frozen parts stay eval
            (prevents BN running-stat drift and unnecessary Dropout noise)
        """
        self.projector.train()
        # Walk backbone: frozen parameters → eval the parent module; unfrozen → train
        self.backbone.eval()   # default to eval; re-enable only unfrozen blocks
        # NB: recurse=True — a ViT/Swin block holds no direct parameters, so the
        # former recurse=False check never matched. With dropout = drop_path = 0
        # (DINOv2 defaults; MegaDescriptor built with drop_path_rate=0) train
        # and eval mode are numerically identical, so this does not change
        # existing results.
        for block in trainable_suffix(self.backbone, len(transformer_blocks(self.backbone))):
            if any(p.requires_grad for p in block.parameters()):
                block.train()
        if hasattr(self.backbone, "norm"):
            if any(p.requires_grad for p in self.backbone.norm.parameters()):
                self.backbone.norm.train()

    def eval_mode(self) -> None:
        self.eval()
