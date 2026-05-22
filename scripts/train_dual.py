import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

"""
train_dual.py
-------------
Step 2: train the DualBranchReIDModel (frozen color + mask branches, warm-started
from prior checkpoints) with ArcFace.

Stage 1 (default): only the fusion head trains — fast, low memory, branches run
under no_grad. Tells us quickly whether *learned* fusion beats the solo mask
model (which fixed-weight late fusion did not).
Stage 2 (optional, --unfreeze-blocks > 0): after the head warms up, the last N
ViT blocks of BOTH branches are unfrozen with a small LR.

Best val Rank-1 checkpoint → <save-dir>/best_model.pt (default models/dual).

Run:
    python -m scripts.train_dual \
        --color-ckpt models/best_model.pt \
        --mask-ckpt  models/mask_gray/best_model.pt
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from Data.paired_dataset import PairedBellyDataset, get_paired_loader
from models.dual_branch import DualBranchReIDModel
from scripts.train import eval_rank1_eer, _device, save_checkpoint

from pytorch_metric_learning.losses import ArcFaceLoss
from pytorch_metric_learning.samplers import MPerClassSampler

MODELS_DIR = Path(__file__).parent.parent / "models"


@torch.no_grad()
def extract_dual(model, loader, device):
    model.eval_mode()
    embs, ids = [], []
    for color, mask, _lab, ind_ids, _eid in tqdm(loader, desc="  embed", leave=False):
        e = model(color.to(device), mask.to(device))
        embs.append(e.cpu().numpy())
        ids.append(ind_ids.numpy())
    return (np.concatenate(embs).astype(np.float32),
            np.concatenate(ids).astype(np.int64))


def train_one_epoch(model, loader, loss_fn, optimizer, device, desc):
    model.train_mode()
    total, n = 0.0, 0
    for color, mask, labels, _ind, _eid in tqdm(loader, desc=desc, leave=False):
        color, mask, labels = color.to(device), mask.to(device), labels.to(device)
        embs = model(color, mask)
        loss = loss_fn(embs, labels)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad] + list(loss_fn.parameters()),
            max_norm=1.0,
        )
        optimizer.step()
        total += loss.item()
        n += 1
    return total / max(n, 1)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Train dual-branch (color + mask) re-ID with ArcFace",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--color-ckpt", default=str(MODELS_DIR / "best_model.pt"))
    p.add_argument("--mask-ckpt", default=str(MODELS_DIR / "mask_gray" / "best_model.pt"))
    p.add_argument("--backbone", default="dinov2_b")
    p.add_argument("--branch-dim", type=int, default=512, help="must match checkpoints")
    p.add_argument("--embed-dim", type=int, default=512, help="fused output dim")
    p.add_argument("--fusion-hidden", type=int, default=512)
    # schedule
    p.add_argument("--warmup-epochs", type=int, default=15,
                   help="fusion-head-only epochs (branches frozen)")
    p.add_argument("--finetune-epochs", type=int, default=0,
                   help="epochs after unfreezing branch blocks (0 = head-only)")
    p.add_argument("--unfreeze-blocks", type=int, default=0,
                   help="ViT blocks to unfreeze per branch in stage 2")
    # optim
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--backbone-lr-factor", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    # arcface
    p.add_argument("--arcface-margin", type=float, default=0.5)
    p.add_argument("--arcface-scale", type=float, default=64.0)
    # data
    p.add_argument("--img-size", type=int, default=518)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--samples-per-class", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--save-dir", default=str(MODELS_DIR / "dual"))
    args = p.parse_args()

    device = _device()
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    if device == "mps" and args.num_workers > 0:
        print(f"[warn] MPS: overriding --num-workers {args.num_workers} → 0")
        args.num_workers = 0

    print(f"Device     : {device}")
    print(f"Branches   : color={args.color_ckpt}")
    print(f"             mask ={args.mask_ckpt}")
    print(f"Fusion     : 2x{args.branch_dim} → {args.fusion_hidden} → {args.embed_dim}")
    print(f"Schedule   : head-only={args.warmup_epochs}  "
          f"finetune={args.finetune_epochs} (unfreeze {args.unfreeze_blocks} blocks/branch)")

    # ── Data ────────────────────────────────────────────────────────────────
    tmp = PairedBellyDataset(split="train", img_size=args.img_size)
    train_labels = [tmp.id2label[r["individual_id"]] for _, r in tmp.df.iterrows()]
    pk = MPerClassSampler(labels=train_labels, m=args.samples_per_class,
                          length_before_new_iter=len(train_labels))

    train_loader = get_paired_loader("train", img_size=args.img_size,
                                     batch_size=args.batch_size,
                                     num_workers=args.num_workers,
                                     augment=True, sampler=pk)
    val_loader = get_paired_loader("val", img_size=args.img_size,
                                   batch_size=args.eval_batch_size,
                                   num_workers=args.num_workers, augment=False)
    train_eval_loader = get_paired_loader("train", img_size=args.img_size,
                                          batch_size=args.eval_batch_size,
                                          num_workers=args.num_workers, augment=False)
    n_classes = len(tmp.id2label)
    print(f"Train      : {len(tmp)} paired captures, {n_classes} individuals")
    print(f"Val        : {len(val_loader.dataset)} paired captures")

    # ── Model & loss ──────────────────────────────────────────────────────────
    model = DualBranchReIDModel(
        backbone_name=args.backbone, branch_dim=args.branch_dim,
        embed_dim=args.embed_dim, fusion_hidden=args.fusion_hidden,
        color_ckpt=args.color_ckpt, mask_ckpt=args.mask_ckpt,
        freeze_branches=True,
    ).to(device)
    loss_fn = ArcFaceLoss(num_classes=n_classes, embedding_size=args.embed_dim,
                          margin=args.arcface_margin, scale=args.arcface_scale).to(device)

    best_rank1, best_eer, global_epoch = 0.0, 1.0, 0

    def run_eval(avg_loss, phase, ep, lr_now):
        nonlocal best_rank1, best_eer
        if device == "mps":
            torch.mps.empty_cache()
        g_e, g_i = extract_dual(model, train_eval_loader, device)
        q_e, q_i = extract_dual(model, val_loader, device)
        rank1, eer = eval_rank1_eer(g_e, g_i, q_e, q_i)
        marker = ""
        if rank1 > best_rank1:
            best_rank1, best_eer = rank1, eer
            save_checkpoint(save_dir / "best_model.pt", model, loss_fn,
                            global_epoch, phase, rank1, eer, args)
            marker = "  ← best"
        print(f"  [P{phase} ep {ep:3d}]  loss={avg_loss:.4f}  "
              f"Rank-1={rank1:.3f}  EER={eer:.3f}  lr={lr_now:.2e}{marker}")

    # ── Phase 1: fusion head only ─────────────────────────────────────────────
    if args.warmup_epochs > 0:
        print(f"\n{'='*60}\nPhase 1 – fusion head ({args.warmup_epochs} epochs, branches frozen)\n{'='*60}")
        head_params = list(model.fusion.parameters()) + list(loss_fn.parameters())
        opt = torch.optim.AdamW(head_params, lr=args.lr, weight_decay=args.weight_decay)
        sch = CosineAnnealingLR(opt, T_max=args.warmup_epochs, eta_min=1e-6)
        for ep in range(1, args.warmup_epochs + 1):
            global_epoch += 1
            avg = train_one_epoch(model, train_loader, loss_fn, opt, device, f"Ep {global_epoch:3d}")
            sch.step()
            if ep % args.eval_every == 0:
                run_eval(avg, 1, ep, opt.param_groups[0]["lr"])

    # ── Phase 2: unfreeze branch blocks ───────────────────────────────────────
    if args.finetune_epochs > 0 and args.unfreeze_blocks > 0:
        print(f"\n{'='*60}\nPhase 2 – fine-tune ({args.finetune_epochs} epochs, "
              f"last {args.unfreeze_blocks} blocks/branch)\n{'='*60}")
        model.unfreeze_last_n_blocks(args.unfreeze_blocks)
        backbone_params = [p for p in model.parameters()
                           if p.requires_grad and not any(p is hp for hp in model.fusion.parameters())]
        head_params = list(model.fusion.parameters()) + list(loss_fn.parameters())
        opt = torch.optim.AdamW([
            {"params": backbone_params, "lr": args.lr * args.backbone_lr_factor, "weight_decay": args.weight_decay},
            {"params": head_params, "lr": args.lr, "weight_decay": args.weight_decay},
        ])
        sch = CosineAnnealingLR(opt, T_max=args.finetune_epochs, eta_min=1e-6)
        for ep in range(1, args.finetune_epochs + 1):
            global_epoch += 1
            avg = train_one_epoch(model, train_loader, loss_fn, opt, device, f"Ep {global_epoch:3d}")
            sch.step()
            if ep % args.eval_every == 0:
                run_eval(avg, 2, ep, opt.param_groups[1]["lr"])

    save_checkpoint(save_dir / "last_model.pt", model, loss_fn, global_epoch,
                    2 if args.finetune_epochs > 0 else 1, best_rank1, best_eer, args)
    print(f"\n{'='*60}\nDone. Best val Rank-1={best_rank1:.3f}  EER={best_eer:.3f}\n"
          f"  → {save_dir/'best_model.pt'}\n{'='*60}")


if __name__ == "__main__":
    main()
