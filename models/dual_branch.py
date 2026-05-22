"""
dual_branch.py
--------------
Dual-branch re-ID model: a frozen COLOR branch and a frozen MASK branch whose
512-d embeddings are concatenated and passed through a small trainable fusion
head, then L2-normalised for ArcFace / cosine retrieval.

    color img ─▶ ToadReIDModel(color)  ─▶ z_color (512, L2)
                                                       ╲
                                            concat(1024) ─▶ fusion head ─▶ L2 ─▶ z
                                                       ╱
    mask  img ─▶ ToadReIDModel(mask)   ─▶ z_mask  (512, L2)

Both branches are warm-started from the checkpoints produced earlier
(`models/best_model.pt`, `models/mask_gray/best_model.pt`). By default they are
frozen and run under ``torch.no_grad()`` inside ``forward`` — so only the fusion
head consumes training memory/gradients. ``unfreeze_last_n_blocks`` enables an
optional second stage that fine-tunes the last N ViT blocks of each branch.

This is "learned late fusion": strictly more expressive than the fixed-weight
averaging in ``scripts/fuse_eval.py`` (which it can represent as a special case),
while reusing all prior training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.model import ToadReIDModel


class DualBranchReIDModel(nn.Module):
    """
    Args:
        backbone_name:  ViT backbone used by BOTH branches (must match the
                        warm-start checkpoints, e.g. 'dinov2_b').
        branch_dim:     embedding dim of each branch (must match checkpoints, 512).
        embed_dim:      output dim of the fused embedding.
        fusion_hidden:  hidden width of the fusion MLP.
        color_ckpt:     path to the color ToadReIDModel checkpoint, or None
                        (None = build architecture only, for inference reload).
        mask_ckpt:      path to the mask  ToadReIDModel checkpoint, or None.
        freeze_branches: freeze both branches on construction (default True).
    """

    def __init__(
        self,
        backbone_name: str = "dinov2_b",
        branch_dim: int = 512,
        embed_dim: int = 512,
        fusion_hidden: int = 512,
        color_ckpt: str | None = None,
        mask_ckpt: str | None = None,
        freeze_branches: bool = True,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.branch_dim = branch_dim
        self.embed_dim = embed_dim
        self.branches_frozen = freeze_branches

        self.color_branch = self._build_branch(backbone_name, branch_dim, color_ckpt)
        self.mask_branch = self._build_branch(backbone_name, branch_dim, mask_ckpt)

        if freeze_branches:
            for p in self.color_branch.parameters():
                p.requires_grad_(False)
            for p in self.mask_branch.parameters():
                p.requires_grad_(False)
            self.color_branch.eval()
            self.mask_branch.eval()

        # Fusion head: concat(2 * branch_dim) → hidden → embed_dim, then L2-norm.
        self.fusion = nn.Sequential(
            nn.Linear(2 * branch_dim, fusion_hidden),
            nn.BatchNorm1d(fusion_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(fusion_hidden, embed_dim),
            nn.BatchNorm1d(embed_dim),
        )

    @staticmethod
    def _build_branch(backbone_name, branch_dim, ckpt_path):
        branch = ToadReIDModel(
            backbone_name=backbone_name,
            embed_dim=branch_dim,
            freeze_backbone=True,
        )
        if ckpt_path is not None:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            branch.load_state_dict(ckpt["model_state"])
        return branch

    # ── Optional stage-2 fine-tuning ────────────────────────────────────────
    def unfreeze_last_n_blocks(self, n: int) -> None:
        """Unfreeze the last n ViT blocks of BOTH branches (and their norms)."""
        self.branches_frozen = False
        for branch in (self.color_branch, self.mask_branch):
            branch._unfreeze_last_n_blocks(n)

    # ── Forward ─────────────────────────────────────────────────────────────
    def _branch_embed(self, branch, x):
        if self.branches_frozen:
            with torch.no_grad():
                return branch(x)
        return branch(x)

    def forward(self, color_img: torch.Tensor, mask_img: torch.Tensor) -> torch.Tensor:
        z_color = self._branch_embed(self.color_branch, color_img)   # (B, branch_dim) L2
        z_mask = self._branch_embed(self.mask_branch, mask_img)      # (B, branch_dim) L2
        z = torch.cat([z_color, z_mask], dim=1)                      # (B, 2*branch_dim)
        out = self.fusion(z)
        return F.normalize(out, dim=1)

    # ── Train / eval mode (frozen branches stay in eval) ────────────────────
    def train_mode(self) -> None:
        self.fusion.train()
        if self.branches_frozen:
            self.color_branch.eval()
            self.mask_branch.eval()
        else:
            self.color_branch.train_mode()
            self.mask_branch.train_mode()

    def eval_mode(self) -> None:
        self.eval()
