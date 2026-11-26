"""
eval_megadescriptor.py
----------------------
Reviewer 2 / Major Comment 3: benchmark against a pretrained animal re-ID model.

MegaDescriptor-L-384 (BVRA, Swin-L) is used **frozen / out-of-the-box** — no
training, no fine-tuning, eval() + no_grad. Embeddings are extracted for both
input representations with the *identical* model and preprocessing:

    color : normalised RGB belly crops   (extracted/color_patterns/)
    gray  : binary belly-pattern masks   (extracted/patterns/, loaded as 3
            identical channels via PIL .convert("RGB"))

Preprocessing follows the official model card
(https://huggingface.co/BVRA/MegaDescriptor-L-384):
    Resize((384, 384)) → ToTensor → Normalize(mean=0.5, std=0.5)
No crop, no flip, no TTA, no further geometric transforms.

Evaluation reuses the paper protocol of compare_models.py: train split =
gallery, val (2023) / test (2024) = queries, queries aligned by element_id so
every model in the table is scored on the exact same captures. Closed-set
Rank-1/5/10 + mAP on known queries; open-set EER from max cosine similarity to
the gallery via threshold sweep.

The DINOv2+ArcFace reference rows are read from the existing no-TTA
embeddings ({split}_{color,gray}_best_model_*.npy, as written by
run_step1_mask.sh). If they are missing, only the MegaDescriptor rows are
evaluated.

Fine-tuned MegaDescriptor rows (MegaDescriptor + ArcFace, trained with the
identical DINOv2 recipe by scripts/run_megadescriptor_ft.sh) are added when the
no-TTA embeddings {split}_{color,gray}_<ft-tag>_*.npy exist
(default ft-tag: <tag>_ft, e.g. megadescriptor_l384_ft).

Run (or use scripts/run_megadescriptor.sh):
    python -m scripts.eval_megadescriptor                 # extract + evaluate
    python -m scripts.eval_megadescriptor --skip-extract  # evaluate only
    python -m scripts.eval_megadescriptor --model BVRA/MegaDescriptor-B-224 --img-size 224
"""

import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import csv
import json
import platform
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from Data.dataset import BellyPatternDataset
from scripts.compare_models import load_all
from scripts.extract_embeddings import _device
from scripts.fuse_eval import retrieval_metrics

EMB_DIR = Path(__file__).parent.parent / "embeddings"

DEFAULT_MODEL = "BVRA/MegaDescriptor-L-384"
DEFAULT_IMG_SIZE = 384
# Normalisation from the model card. (The WildlifeTools tutorial shows ImageNet
# mean/std instead; we follow the model card, fixed a priori.)
MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)


def tag_for(model_id: str) -> str:
    """'BVRA/MegaDescriptor-L-384' -> 'megadescriptor_l384'."""
    name = model_id.split("/")[-1].lower()          # megadescriptor-l-384
    head, size, res = name.rsplit("-", 2)
    return f"{head}_{size}{res}"


def build_model(model_id: str, device: str):
    import timm
    model = timm.create_model(f"hf-hub:{model_id}", pretrained=True, num_classes=0)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def build_transform(img_size: int) -> transforms.Compose:
    """Official MegaDescriptor inference transform (model card)."""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


@torch.no_grad()
def extract(model, split: str, kind: str, device: str, img_size: int,
            batch_size: int, num_workers: int, tag: str) -> None:
    ds = BellyPatternDataset(split=split, kind=kind, transform=build_transform(img_size))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers,
                        pin_memory=torch.cuda.is_available())
    print(f"Extracting [{split}] ({kind}) [{tag}] — {len(ds)} images …")

    all_embs, all_labels, all_eids = [], [], []
    for imgs, _labels, individual_ids, element_ids in tqdm(loader, desc=f"{split}/{kind}"):
        embs = F.normalize(model(imgs.to(device)), dim=1)
        all_embs.append(embs.cpu().numpy())
        all_labels.append(individual_ids.numpy())
        all_eids.append(element_ids.numpy())

    EMB_DIR.mkdir(exist_ok=True)
    prefix = EMB_DIR / f"{split}_{kind}_{tag}"
    np.save(f"{prefix}_embeddings.npy", np.concatenate(all_embs).astype(np.float32))
    np.save(f"{prefix}_labels.npy", np.concatenate(all_labels).astype(np.int64))
    np.save(f"{prefix}_element_ids.npy", np.concatenate(all_eids).astype(np.int64))
    print(f"  → saved to {prefix}_*.npy\n")


def _revision(model_id: str) -> str:
    try:
        import huggingface_hub
        return huggingface_hub.model_info(model_id).sha
    except Exception as e:  # offline compute node etc.
        return f"unknown ({type(e).__name__})"


def write_config(model, model_id: str, img_size: int, device: str, tag: str) -> None:
    import faiss
    import huggingface_hub
    import timm
    import torchvision
    cfg = {
        "model": model_id,
        "revision": _revision(model_id),
        "architecture": model.pretrained_cfg.get("architecture", type(model).__name__),
        "embedding_dim": int(model.num_features),
        "weights": "frozen, out-of-the-box (no training / fine-tuning)",
        "preprocessing": f"Resize(({img_size},{img_size}), bilinear) -> ToTensor -> "
                         f"Normalize(mean={MEAN}, std={STD})",
        "mask_input": "binary mask replicated to 3 identical channels",
        "tta": False,
        "similarity": "cosine on L2-normalised embeddings (faiss IndexFlatIP)",
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "timm": timm.__version__,
            "huggingface_hub": huggingface_hub.__version__,
            "faiss": faiss.__version__,
            "numpy": np.__version__,
        },
    }
    path = EMB_DIR / f"{tag}_config.json"
    path.write_text(json.dumps(cfg, indent=2))
    print(f"Config → {path}")


def _have(kind: str, tag: str) -> bool:
    return all((EMB_DIR / f"{s}_{kind}_{tag}_element_ids.npy").exists()
               for s in ("train", "val", "test"))


def evaluate(query_split: str, tag: str, ref_tag: str, k: int = 10,
             ft_tag: str | None = None) -> None:
    specs = [
        ("DINOv2+ArcFace RGB", "color", ref_tag),
        ("DINOv2+ArcFace Mask", "gray", ref_tag),
    ]
    missing = [n for n, kind, t in specs if not _have(kind, t)]
    if missing:
        print(f"[warn] reference embeddings missing ({', '.join(missing)}); "
              f"evaluating MegaDescriptor rows only")
        specs = []
    specs += [
        ("MegaDescriptor RGB", "color", tag),
        ("MegaDescriptor Mask", "gray", tag),
    ]
    if ft_tag:
        for name, kind in (("MegaDescriptor+ArcFace RGB", "color"),
                           ("MegaDescriptor+ArcFace Mask", "gray")):
            if _have(kind, ft_tag):
                specs.append((name, kind, ft_tag))
            else:
                print(f"[info] no fine-tuned embeddings for {name} ({kind}/{ft_tag}); row skipped")
    gallery, g_lab, n_g = load_all("train", specs)
    query, q_lab, n_q = load_all(query_split, specs)

    print(f"\n=== {query_split} — gallery {n_g} captures, {n_q} queries (aligned) ===")
    rows = []
    for name, _kind, _tag in specs:
        m = retrieval_metrics(gallery[name], g_lab, query[name], q_lab, k)
        rows.append({"model": name, "R1": m["r1"], "R5": m["r5"], "R10": m["r10"],
                     "mAP": m["mAP"], "EER": m["eer"]})
    print(f"  ({m['n_known']} known / {m['n_novel']} novel queries)")
    print(f"  {'model':<30}{'R1':>7}{'R5':>7}{'R10':>7}{'mAP':>7}{'EER':>7}")
    for r in rows:
        print(f"  {r['model']:<30}" + "".join(
            f"{100 * r[c]:>7.1f}" for c in ("R1", "R5", "R10", "mAP", "EER")))

    out = EMB_DIR / f"comparison_{tag}_{query_split}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "R1", "R5", "R10", "mAP", "EER"])
        w.writeheader()
        w.writerows(rows)
    print(f"  Saved → {out}")


def main() -> None:
    p = argparse.ArgumentParser(description="Frozen MegaDescriptor baseline (RGB vs mask)",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help="HF hub id; fallback: BVRA/MegaDescriptor-B-224 with --img-size 224")
    p.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE)
    p.add_argument("--ref-tag", default="best_model",
                   help="tag of the no-TTA DINOv2+ArcFace reference embeddings")
    p.add_argument("--ft-tag", default=None,
                   help="tag of the fine-tuned MegaDescriptor+ArcFace embeddings "
                        "(default: <tag>_ft); rows are skipped if absent")
    p.add_argument("--skip-extract", action="store_true")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--k", type=int, default=10)
    args = p.parse_args()
    tag = tag_for(args.model)

    if not args.skip_extract:
        device = _device()
        print(f"Device: {device}  Model: {args.model}  Tag: {tag}")
        # MPS + forked DataLoader workers causes a segfault on macOS
        if device == "mps" and args.num_workers > 0:
            print(f"[warn] MPS: overriding --num-workers {args.num_workers} → 0")
            args.num_workers = 0
        model = build_model(args.model, device)
        for kind in ("color", "gray"):
            for split in ("train", "val", "test"):
                extract(model, split, kind, device, args.img_size,
                        args.batch_size, args.num_workers, tag)
        write_config(model, args.model, args.img_size, device, tag)

    for split in ("val", "test"):
        evaluate(split, tag, args.ref_tag, args.k, args.ft_tag or f"{tag}_ft")


if __name__ == "__main__":
    main()
