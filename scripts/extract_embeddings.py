"""
extract_embeddings.py
---------------------
Runs all images through the backbone and saves embeddings as numpy arrays.

Without --checkpoint: uses raw frozen DINOv2 backbone (baseline mode).
With    --checkpoint: loads a fine-tuned ToadReIDModel checkpoint and uses
                      the full model (backbone + projection head).

Output filenames:
    embeddings/{split}_{kind}_embeddings.npy        (baseline, no tag)
    embeddings/{split}_{kind}_{tag}_embeddings.npy  (fine-tuned, with tag)
    … same pattern for _labels.npy and _element_ids.npy

Run:
    # baseline (frozen backbone, no tag)
    python -m scripts.extract_embeddings

    # fine-tuned model (tag defaults to checkpoint stem, e.g. "best_model")
    python -m scripts.extract_embeddings --checkpoint models/best_model.pt
    python -m scripts.extract_embeddings --checkpoint models/best_model.pt --splits train val
"""

import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from Data.splits import get_loader
from Data.dataset import resize_op
from models.backbone import BACKBONE_CONFIGS, build_backbone, preproc_for
from models.model import ToadReIDModel

EMB_DIR = Path(__file__).parent.parent / "embeddings"


def _device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_preproc(backbone_name: str, checkpoint_path: str | None) -> dict:
    """Input preprocessing used for extraction.

    Fine-tuned: exactly what train.py stored in the checkpoint args. Old
    checkpoints (before backbone-specific preprocessing existed) store neither
    resize nor mean/std → DINOv2 pipeline (letterbox + ImageNet), i.e. the
    previous behaviour; their stored img_size is used.
    Baseline: backbone default.
    """
    if checkpoint_path is None:
        return preproc_for(backbone_name)
    a = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["args"]
    pp = preproc_for(a["backbone"])
    if "resize" not in a:                     # legacy checkpoint
        pp = preproc_for("dinov2_b")
    pp["img_size"] = a.get("img_size") or pp["img_size"]
    pp["resize"] = a.get("resize") or pp["resize"]
    pp["mean"] = tuple(a.get("norm_mean") or pp["mean"])
    pp["std"] = tuple(a.get("norm_std") or pp["std"])
    return pp


def build_forward_fn(backbone_name: str, checkpoint_path: str | None, device: str):
    """
    Build a forward function that maps a batch of images (on device) to
    L2-normalised numpy embeddings.

    Baseline (checkpoint_path=None):
        Raw frozen DINOv2 backbone → L2 norm → 384-d embeddings.

    Fine-tuned (checkpoint_path given):
        ToadReIDModel (backbone + projection head) loaded from checkpoint
        → L2-normed embed_dim-d embeddings.
    """
    if checkpoint_path is None:
        model = build_backbone(name=backbone_name, frozen=True, device=device)
        model.eval()

        def forward_fn(imgs: torch.Tensor) -> np.ndarray:
            embs = model(imgs)
            return F.normalize(embs, dim=1).cpu().numpy()

        return forward_fn

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    a = ckpt["args"]
    print(f"  backbone={a['backbone']}  embed_dim={a['embed_dim']}  "
          f"checkpoint epoch={ckpt['epoch']}  "
          f"val Rank-1={ckpt['val_rank1']:.3f}  EER={ckpt['val_eer']:.3f}")

    model = ToadReIDModel(
        backbone_name=a["backbone"],
        embed_dim=a["embed_dim"],
        freeze_backbone=True,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval_mode()

    def forward_fn(imgs: torch.Tensor) -> np.ndarray:
        return model(imgs).cpu().numpy()

    return forward_fn


def _build_tta_transforms(img_size: int, preproc: dict):
    """Return a list of deterministic TTA transforms (original + variants).

    Each transform produces a tensor ready for the model.  The caller
    averages the resulting embeddings and re-normalises.
    """
    resize = lambda: resize_op(img_size, preproc["resize"])
    norm = lambda: transforms.Normalize(preproc["mean"], preproc["std"])
    base = [resize(), transforms.ToTensor(), norm()]
    flipped = [resize(), transforms.RandomHorizontalFlip(p=1.0),
               transforms.ToTensor(), norm()]
    # Slight 5-crop-style centre crop (95% of the image) to capture minor
    # translation robustness without heavy augmentation.
    cropped = [resize(),
               transforms.CenterCrop(int(img_size * 0.95)),
               transforms.Resize(img_size),
               transforms.ToTensor(),
               norm()]
    return [transforms.Compose(t) for t in [base, flipped, cropped]]


def extract(split: str, kind: str, forward_fn, batch_size: int,
            num_workers: int, tag: str, tta: bool = False,
            img_size: int = 518, preproc: dict | None = None) -> None:
    preproc = preproc or preproc_for("dinov2_b")
    if not tta:
        loader = get_loader(split, kind=kind, img_size=img_size,
                            batch_size=batch_size,
                            num_workers=num_workers, augment=False,
                            preproc=preproc)
        n = len(loader.dataset)
        tag_str = f" [{tag}]" if tag else ""
        print(f"Extracting [{split}] ({kind}){tag_str} — {n} images …")

        device = _device()
        all_embs, all_labels, all_eids = [], [], []

        with torch.no_grad():
            for imgs, _labels, individual_ids, element_ids in tqdm(loader, desc=split):
                embs = forward_fn(imgs.to(device))
                all_embs.append(embs)
                all_labels.append(individual_ids.numpy())
                all_eids.append(element_ids.numpy())
    else:
        # ── TTA: embed each image under multiple transforms, average ─────
        from Data.dataset import BellyPatternDataset
        tta_transforms = _build_tta_transforms(img_size, preproc)
        tag_str = f" [{tag}]" if tag else ""
        # Build dataset once (no transform); apply TTA transforms manually.
        ds = BellyPatternDataset(split=split, kind=kind, transform=None)
        n = len(ds)
        print(f"Extracting [{split}] ({kind}){tag_str} TTA×{len(tta_transforms)} — {n} images …")

        device = _device()
        all_embs, all_labels, all_eids = [], [], []

        with torch.no_grad():
            for idx in tqdm(range(n), desc=f"{split} TTA"):
                raw_img, _label, ind_id, elem_id = ds[idx]
                # raw_img is a PIL Image (no transform on dataset)
                aug_embs = []
                for tfm in tta_transforms:
                    img_t = tfm(raw_img).unsqueeze(0).to(device)
                    emb = forward_fn(img_t)  # (1, dim)
                    aug_embs.append(emb)
                # Average and re-normalise
                avg = np.mean(aug_embs, axis=0)
                avg = avg / (np.linalg.norm(avg, axis=1, keepdims=True) + 1e-8)
                all_embs.append(avg)
                all_labels.append(np.array([ind_id], dtype=np.int64))
                all_eids.append(np.array([elem_id], dtype=np.int64))

    embs_arr   = np.concatenate(all_embs).astype(np.float32)
    labels_arr = np.concatenate(all_labels).astype(np.int64)
    eids_arr   = np.concatenate(all_eids).astype(np.int64)

    EMB_DIR.mkdir(exist_ok=True)
    stem   = f"{split}_{kind}_{tag}" if tag else f"{split}_{kind}"
    prefix = EMB_DIR / stem
    np.save(f"{prefix}_embeddings.npy",  embs_arr)
    np.save(f"{prefix}_labels.npy",      labels_arr)
    np.save(f"{prefix}_element_ids.npy", eids_arr)

    print(f"  → {embs_arr.shape}  saved to {prefix}_*.npy\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract backbone / fine-tuned embeddings for all splits.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--backbone",    default="dinov2_s",
                        choices=list(BACKBONE_CONFIGS),
                        help="Backbone variant (ignored when --checkpoint is given)")
    parser.add_argument("--checkpoint",  default=None,
                        help="Path to a fine-tuned ToadReIDModel .pt checkpoint; "
                             "when set, backbone and embed_dim are read from the checkpoint")
    parser.add_argument("--tag",         default=None,
                        help="Suffix appended to output filenames, e.g. 'best_model'. "
                             "Defaults to the checkpoint stem when --checkpoint is given, "
                             "or empty string for baseline mode.")
    parser.add_argument("--kind",        default="color", choices=["color", "gray"])
    parser.add_argument("--img-size",    type=int, default=None,
                        help="Input image size; default = training resolution stored "
                             "in the checkpoint (baseline: backbone default)")
    parser.add_argument("--splits",      nargs="+", default=["train", "val", "test"])
    parser.add_argument("--batch-size",  type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--tta",         action="store_true",
                        help="Enable test-time augmentation (original + flip + crop, averaged)")
    args = parser.parse_args()

    # Derive tag automatically when not specified
    if args.tag is None:
        args.tag = Path(args.checkpoint).stem if args.checkpoint else ""

    device = _device()
    print(f"Device: {device}")
    if args.checkpoint:
        print(f"Checkpoint: {args.checkpoint}")

    # MPS + forked DataLoader workers causes a segfault on macOS
    if device == "mps" and args.num_workers > 0:
        print(f"[warn] MPS: overriding --num-workers {args.num_workers} → 0")
        args.num_workers = 0

    forward_fn = build_forward_fn(args.backbone, args.checkpoint, device)
    preproc = resolve_preproc(args.backbone, args.checkpoint)
    if args.img_size is None:
        args.img_size = preproc["img_size"]
    elif args.img_size != preproc["img_size"]:
        print(f"[warn] --img-size {args.img_size} differs from training/default "
              f"resolution {preproc['img_size']}")
    print(f"Preproc: img_size={args.img_size}  resize={preproc['resize']}  "
          f"mean={preproc['mean']}  std={preproc['std']}")

    for split in args.splits:
        extract(split, args.kind, forward_fn, args.batch_size,
                args.num_workers, args.tag, tta=args.tta,
                img_size=args.img_size, preproc=preproc)


if __name__ == "__main__":
    main()
