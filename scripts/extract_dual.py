import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

"""
extract_dual.py
---------------
Dump fused embeddings from a trained DualBranchReIDModel checkpoint to
embeddings/{split}_dual_{tag}_*.npy, so evaluate_retrieval.py --kind dual can
score them with the same protocol as the single-modality models.

Run:
    python -m scripts.extract_dual --checkpoint models/dual/best_model.pt
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from Data.paired_dataset import get_paired_loader
from models.dual_branch import DualBranchReIDModel
from scripts.train import _device

EMB_DIR = Path(__file__).parent.parent / "embeddings"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="models/dual/best_model.pt")
    p.add_argument("--tag", default=None, help="defaults to checkpoint stem")
    p.add_argument("--img-size", type=int, default=518)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = p.parse_args()

    device = _device()
    if device == "mps" and args.num_workers > 0:
        args.num_workers = 0
    tag = args.tag or Path(args.checkpoint).stem

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    a = ckpt["args"]
    print(f"Device: {device}  checkpoint epoch={ckpt['epoch']}  "
          f"val Rank-1={ckpt['val_rank1']:.3f}")

    # Reconstruct architecture (None ckpts → branches built but reloaded below).
    model = DualBranchReIDModel(
        backbone_name=a["backbone"], branch_dim=a["branch_dim"],
        embed_dim=a["embed_dim"], fusion_hidden=a["fusion_hidden"],
        color_ckpt=None, mask_ckpt=None, freeze_branches=True,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval_mode()

    EMB_DIR.mkdir(exist_ok=True)
    for split in args.splits:
        loader = get_paired_loader(split, img_size=args.img_size,
                                   batch_size=args.batch_size,
                                   num_workers=args.num_workers, augment=False)
        embs, labels, eids = [], [], []
        with torch.no_grad():
            for color, mask, _lab, ind_ids, elem_ids in tqdm(loader, desc=split):
                e = model(color.to(device), mask.to(device))
                embs.append(e.cpu().numpy())
                labels.append(ind_ids.numpy())
                eids.append(elem_ids.numpy())
        embs = np.concatenate(embs).astype(np.float32)
        labels = np.concatenate(labels).astype(np.int64)
        eids = np.concatenate(eids).astype(np.int64)
        prefix = EMB_DIR / f"{split}_dual_{tag}"
        np.save(f"{prefix}_embeddings.npy", embs)
        np.save(f"{prefix}_labels.npy", labels)
        np.save(f"{prefix}_element_ids.npy", eids)
        print(f"  [{split}] {embs.shape} → {prefix}_*.npy")


if __name__ == "__main__":
    main()
