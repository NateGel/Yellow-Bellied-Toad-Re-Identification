# Both env vars must be set before any torch/faiss import.
# PYTORCH_ENABLE_MPS_FALLBACK: ops not yet supported on Apple Silicon MPS
#   (e.g. torch.acos backward used by ArcFace) fall back to CPU silently.
# KMP_DUPLICATE_LIB_OK: faiss-cpu and PyTorch each ship libomp.dylib;
#   without this flag the OS aborts (SIGABRT/SIGSEGV) when faiss first
#   calls into OpenMP inside a process where PyTorch already loaded it.
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

"""
train.py
--------
Fine-tune a pretrained backbone (DINOv2 ViT, or MegaDescriptor Swin for the
benchmark) for yellow-bellied toad re-identification using ArcFace metric
learning. The training recipe is identical for every backbone; only the input
preprocessing (resolution, resize mode, normalisation) is backbone-specific
(models.backbone.BACKBONE_PREPROC) and is stored in the checkpoint.

Strategy
--------
Phase 1 – warm-up  (default 5 epochs, backbone frozen):
    Only the projection head + ArcFace classifier are trained.
    Avoids destroying pretrained features before the head is initialised.

Phase 2 – fine-tune  (default 25 epochs, last N ViT blocks unfrozen):
    Backbone blocks get a 10× smaller LR than the head (differential LR).
    Cosine annealing schedules both phases independently.

Evaluation (every epoch, val split):
    Rank-1 accuracy and EER using cosine k-NN against the full train gallery.
    Best Rank-1 checkpoint → models/best_model.pt

Run:
    python -m scripts.train
    python -m scripts.train --warmup-epochs 0 --finetune-epochs 30 --unfreeze-blocks 6
    python -m scripts.train --backbone dinov2_b --embed-dim 512
    python -m scripts.train --backbone megadescriptor_l --embed-dim 512   # 384², stretch, mean/std 0.5
"""

import argparse
import sys
from pathlib import Path

import faiss
import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from Data.splits import get_loader
from models.backbone import BACKBONE_CONFIGS, preproc_for
from models.model import ToadReIDModel

try:
    from pytorch_metric_learning.losses import ArcFaceLoss
    from pytorch_metric_learning.samplers import MPerClassSampler
except ImportError as e:
    raise ImportError("Install pytorch-metric-learning: pip install pytorch-metric-learning") from e

MODELS_DIR = Path(__file__).parent.parent / "models"


# ── Device ────────────────────────────────────────────────────────────────────

def _device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def set_seed(seed: int) -> None:
    """Seed every RNG the training touches: Python, NumPy (also used by
    pytorch-metric-learning's MPerClassSampler via np.random), torch CPU/CUDA.
    DataLoader workers derive their seeds from torch's RNG, so augmentations
    are seeded as well. cuDNN/SDPA kernels are *not* forced deterministic
    (too slow), so runs with the same seed are close but not bit-identical."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ── Evaluation helpers ────────────────────────────────────────────────────────

@torch.no_grad()
def extract_embeddings(model: ToadReIDModel, loader, device: str):
    """Extract L2-normed embeddings for all images in loader.

    Returns:
        embs:  float32 array (N, embed_dim)
        ids:   int64 array  (N,)  — individual_id values (not consecutive labels)
    """
    model.eval_mode()
    all_embs, all_ids = [], []
    for imgs, _labels, individual_ids, _element_ids in tqdm(loader, desc="  embed", leave=False):
        embs = model(imgs.to(device))
        all_embs.append(embs.cpu().numpy())
        all_ids.append(individual_ids.numpy())
    return (
        np.concatenate(all_embs).astype(np.float32),
        np.concatenate(all_ids).astype(np.int64),
    )


def eval_rank1_eer(
    gallery_embs: np.ndarray,
    gallery_ids: np.ndarray,
    query_embs: np.ndarray,
    query_ids: np.ndarray,
    n_threshold_steps: int = 50,
) -> tuple[float, float]:
    """
    Compute Rank-1 accuracy (closed-set) and EER (open-set).

    Uses an inner-product FAISS index (cosine sim on unit-norm vectors).
    """
    dim = gallery_embs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(gallery_embs)

    gallery_id_set = set(gallery_ids.tolist())
    known_mask = np.array([qid in gallery_id_set for qid in query_ids])

    # ── Rank-1 (closed-set) ───────────────────────────────────────────────────
    rank1 = 0.0
    if known_mask.any():
        kq_embs = query_embs[known_mask]
        kq_ids  = query_ids[known_mask]
        _, k_idx = index.search(kq_embs, 1)
        rank1 = float(np.mean(gallery_ids[k_idx[:, 0]] == kq_ids))

    # ── EER (open-set threshold scan) ─────────────────────────────────────────
    distances, _ = index.search(query_embs, 1)
    best_dist  = distances[:, 0]
    novel_mask = ~known_mask

    thresholds = np.linspace(best_dist.min(), best_dist.max(), n_threshold_steps)
    min_diff, eer = float("inf"), 0.5
    for tau in thresholds:
        accepted = best_dist >= tau
        far = float(accepted[novel_mask].mean()) if novel_mask.any() else float("nan")
        frr = float((~accepted)[known_mask].mean()) if known_mask.any() else float("nan")
        diff = abs(far - frr)
        if diff < min_diff:
            min_diff = diff
            eer = (far + frr) / 2

    return rank1, eer


# ── Training loop ─────────────────────────────────────────────────────────────

def train_one_epoch(
    model: ToadReIDModel,
    loader,
    loss_fn,
    optimizer: torch.optim.Optimizer,
    device: str,
    desc: str,
) -> float:
    model.train_mode()
    total_loss = 0.0
    n_batches = 0

    for imgs, labels, _ind_ids, _elem_ids in tqdm(loader, desc=desc, leave=False):
        imgs   = imgs.to(device)
        labels = labels.to(device)

        embs = model(imgs)
        loss = loss_fn(embs, labels)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(model.parameters()) + list(loss_fn.parameters()),
            max_norm=1.0,
        )
        optimizer.step()

        total_loss += loss.item()
        n_batches  += 1

    return total_loss / max(n_batches, 1)


# ── Checkpoint helpers ────────────────────────────────────────────────────────

def save_checkpoint(path: Path, model, loss_fn, epoch, phase, rank1, eer, args):
    torch.save({
        "epoch":          epoch,
        "phase":          phase,
        "model_state":    model.state_dict(),
        "loss_fn_state":  loss_fn.state_dict(),
        "val_rank1":      rank1,
        "val_eer":        eer,
        "args":           vars(args),
    }, path)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune DINOv2 / MegaDescriptor for toad re-ID with ArcFace",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Model
    parser.add_argument("--backbone",          default="dinov2_s",
                        choices=list(BACKBONE_CONFIGS))
    parser.add_argument("--embed-dim",         type=int, default=256,
                        help="Output embedding dimensionality")
    # Training schedule
    parser.add_argument("--warmup-epochs",     type=int, default=5,
                        help="Backbone-frozen warm-up epochs")
    parser.add_argument("--finetune-epochs",   type=int, default=25,
                        help="Fine-tune epochs (unfrozen backbone blocks)")
    parser.add_argument("--unfreeze-blocks",   type=int, default=4,
                        help="Number of transformer blocks to unfreeze in phase 2 "
                             "(Swin: counted across stages, 24 in total)")
    # Optimiser
    parser.add_argument("--lr",                type=float, default=3e-4)
    parser.add_argument("--backbone-lr-factor",type=float, default=0.1,
                        help="LR multiplier for backbone params in phase 2")
    parser.add_argument("--weight-decay",      type=float, default=1e-4)
    # ArcFace
    parser.add_argument("--arcface-margin",    type=float, default=0.5,
                        help="ArcFace angular margin in radians (~28.6°)")
    parser.add_argument("--arcface-scale",     type=float, default=64.0,
                        help="ArcFace logit scale factor")
    # Data
    parser.add_argument("--kind",              default="color",
                        choices=["color", "gray"])
    parser.add_argument("--img-size",          type=int, default=None,
                        help="Input image size; default per backbone "
                             "(DINOv2: 518, MegaDescriptor-L: 384, -B: 224)")
    parser.add_argument("--resize",            default=None,
                        choices=["letterbox", "stretch"],
                        help="Resize mode; default per backbone "
                             "(DINOv2: letterbox, MegaDescriptor: stretch as on the model card)")
    parser.add_argument("--batch-size",        type=int, default=32)
    parser.add_argument("--eval-batch-size",   type=int, default=16,
                        help="Batch size for embedding extraction during val "
                             "(smaller than train to fit MPS memory at 518²)")
    parser.add_argument("--num-workers",       type=int, default=4)
    parser.add_argument("--samples-per-class", type=int, default=2,
                        help="K in PK sampling: images per identity per batch")
    # Misc
    parser.add_argument("--seed",              type=int, default=None,
                        help="Random seed (None = unseeded, as for the original runs)")
    parser.add_argument("--eval-every",        type=int, default=1,
                        help="Evaluate on val every N epochs")
    parser.add_argument("--save-dir",          default=str(MODELS_DIR))
    args = parser.parse_args()

    # Backbone-specific preprocessing; stored in args → checkpoint, so that
    # extract_embeddings reproduces it exactly.
    pp = preproc_for(args.backbone)
    if args.img_size is None:
        args.img_size = pp["img_size"]
    if args.resize is None:
        args.resize = pp["resize"]
    args.norm_mean = list(pp["mean"])
    args.norm_std  = list(pp["std"])
    preproc = dict(resize=args.resize, mean=args.norm_mean, std=args.norm_std)

    if args.seed is not None:
        set_seed(args.seed)

    device   = _device()
    save_dir = Path(args.save_dir)
    save_dir.mkdir(exist_ok=True)

    # MPS + forked DataLoader workers causes a segfault on macOS.
    # Force single-process loading when running on MPS.
    if device == "mps" and args.num_workers > 0:
        print(f"[warn] MPS device detected: overriding --num-workers {args.num_workers} → 0")
        args.num_workers = 0

    print(f"Device    : {device}")
    print(f"Backbone  : {args.backbone}  embed_dim={args.embed_dim}")
    print(f"Kind      : {args.kind}  img_size={args.img_size}  resize={args.resize}  "
          f"mean={args.norm_mean}  std={args.norm_std}")
    print(f"Schedule  : warm-up={args.warmup_epochs}  "
          f"finetune={args.finetune_epochs}  "
          f"unfreeze_blocks={args.unfreeze_blocks}")
    print(f"LR        : {args.lr}  backbone_factor={args.backbone_lr_factor}")
    print(f"ArcFace   : margin={args.arcface_margin}  scale={args.arcface_scale}")
    print(f"Sampling  : PK (K={args.samples_per_class})")
    print(f"Seed      : {args.seed}")

    # ── Data ──────────────────────────────────────────────────────────────────
    # Build a temporary dataset to extract labels for the PK sampler
    from Data.dataset import BellyPatternDataset, build_transform as _bt
    _tmp_ds = BellyPatternDataset(split="train", kind=args.kind)
    train_labels = [_tmp_ds.id2label[row["individual_id"]]
                    for _, row in _tmp_ds.df.iterrows()]
    pk_sampler = MPerClassSampler(
        labels=train_labels,
        m=args.samples_per_class,
        length_before_new_iter=len(train_labels),
    )

    train_loader = get_loader(
        "train", kind=args.kind, img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers, augment=True,
        sampler=pk_sampler, preproc=preproc,
    )
    val_loader = get_loader(
        "val", kind=args.kind, img_size=args.img_size,
        batch_size=args.eval_batch_size,
        num_workers=args.num_workers, augment=False, preproc=preproc,
    )
    # Separate loader for gallery (no augmentation, deterministic)
    train_eval_loader = get_loader(
        "train", kind=args.kind, img_size=args.img_size,
        batch_size=args.eval_batch_size,
        num_workers=args.num_workers, augment=False, preproc=preproc,
    )

    n_classes = len(train_loader.dataset.id2label)
    n_train   = len(train_loader.dataset)
    n_val     = len(val_loader.dataset)
    print(f"\nTrain     : {n_train} images, {n_classes} individuals")
    print(f"Val       : {n_val} images")

    # ── Model & loss ──────────────────────────────────────────────────────────
    model = ToadReIDModel(
        backbone_name=args.backbone,
        embed_dim=args.embed_dim,
        freeze_backbone=True,
        unfreeze_last_n=0,
    ).to(device)
    n_bb = sum(p.numel() for p in model.backbone.parameters())
    print(f"Backbone params: {n_bb / 1e6:.1f} M")

    loss_fn = ArcFaceLoss(
        num_classes=n_classes,
        embedding_size=args.embed_dim,
        margin=args.arcface_margin,
        scale=args.arcface_scale,
    ).to(device)

    best_rank1 = 0.0
    best_eer   = 1.0
    global_epoch = 0  # tracks total epochs for checkpoint naming

    # ── Phase 1: warm-up (backbone frozen) ────────────────────────────────────
    if args.warmup_epochs > 0:
        print(f"\n{'='*60}")
        print(f"Phase 1 – warm-up  ({args.warmup_epochs} epochs, backbone frozen)")
        print(f"{'='*60}")

        head_params = list(model.projector.parameters()) + list(loss_fn.parameters())
        opt1 = torch.optim.AdamW(head_params, lr=args.lr, weight_decay=args.weight_decay)
        sch1 = CosineAnnealingLR(opt1, T_max=args.warmup_epochs, eta_min=1e-6)

        for ep in range(1, args.warmup_epochs + 1):
            global_epoch += 1
            avg_loss = train_one_epoch(
                model, train_loader, loss_fn, opt1, device,
                desc=f"Ep {global_epoch:3d}",
            )
            sch1.step()
            lr_now = opt1.param_groups[0]["lr"]

            if ep % args.eval_every == 0:
                if device == "mps":
                    torch.mps.empty_cache()
                g_embs, g_ids = extract_embeddings(model, train_eval_loader, device)
                q_embs, q_ids = extract_embeddings(model, val_loader, device)
                rank1, eer    = eval_rank1_eer(g_embs, g_ids, q_embs, q_ids)

                marker = ""
                if rank1 > best_rank1:
                    best_rank1 = rank1
                    best_eer   = eer
                    save_checkpoint(
                        save_dir / "best_model.pt",
                        model, loss_fn, global_epoch, 1, rank1, eer, args,
                    )
                    marker = "  ← best"

                print(
                    f"  [P1 ep {ep:3d}]  loss={avg_loss:.4f}  "
                    f"Rank-1={rank1:.3f}  EER={eer:.3f}  lr={lr_now:.2e}"
                    + marker
                )
            else:
                print(f"  [P1 ep {ep:3d}]  loss={avg_loss:.4f}  lr={lr_now:.2e}")

    # ── Phase 2: fine-tune (unfrozen backbone blocks) ─────────────────────────
    if args.finetune_epochs > 0:
        print(f"\n{'='*60}")
        print(f"Phase 2 – fine-tune  ({args.finetune_epochs} epochs, "
              f"last {args.unfreeze_blocks} blocks unfrozen)")
        print(f"{'='*60}")

        model._unfreeze_last_n_blocks(args.unfreeze_blocks)

        backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
        head_params_p2  = list(model.projector.parameters()) + list(loss_fn.parameters())

        n_backbone_params = sum(p.numel() for p in backbone_params)
        n_head_params     = sum(p.numel() for p in head_params_p2)
        print(f"  Trainable: backbone={n_backbone_params:,}  head+classifier={n_head_params:,}")

        opt2 = torch.optim.AdamW([
            {"params": backbone_params, "lr": args.lr * args.backbone_lr_factor,
             "weight_decay": args.weight_decay},
            {"params": head_params_p2,  "lr": args.lr,
             "weight_decay": args.weight_decay},
        ])
        sch2 = CosineAnnealingLR(opt2, T_max=args.finetune_epochs, eta_min=1e-6)

        for ep in range(1, args.finetune_epochs + 1):
            global_epoch += 1
            avg_loss = train_one_epoch(
                model, train_loader, loss_fn, opt2, device,
                desc=f"Ep {global_epoch:3d}",
            )
            sch2.step()
            lr_head = opt2.param_groups[1]["lr"]

            if ep % args.eval_every == 0:
                if device == "mps":
                    torch.mps.empty_cache()
                g_embs, g_ids = extract_embeddings(model, train_eval_loader, device)
                q_embs, q_ids = extract_embeddings(model, val_loader, device)
                rank1, eer    = eval_rank1_eer(g_embs, g_ids, q_embs, q_ids)

                marker = ""
                if rank1 > best_rank1:
                    best_rank1 = rank1
                    best_eer   = eer
                    save_checkpoint(
                        save_dir / "best_model.pt",
                        model, loss_fn, global_epoch, 2, rank1, eer, args,
                    )
                    marker = "  ← best"

                print(
                    f"  [P2 ep {ep:3d}]  loss={avg_loss:.4f}  "
                    f"Rank-1={rank1:.3f}  EER={eer:.3f}  lr={lr_head:.2e}"
                    + marker
                )
            else:
                print(f"  [P2 ep {ep:3d}]  loss={avg_loss:.4f}  lr={lr_head:.2e}")

    # ── Final checkpoint ──────────────────────────────────────────────────────
    save_checkpoint(
        save_dir / "last_model.pt",
        model, loss_fn, global_epoch,
        phase=2 if args.finetune_epochs > 0 else 1,
        rank1=best_rank1, eer=best_eer, args=args,
    )

    print(f"\n{'='*60}")
    print(f"Training complete")
    print(f"  Best val Rank-1 : {best_rank1:.3f}")
    print(f"  Best val EER    : {best_eer:.3f}")
    print(f"  best_model.pt   → {save_dir / 'best_model.pt'}")
    print(f"  last_model.pt   → {save_dir / 'last_model.pt'}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
