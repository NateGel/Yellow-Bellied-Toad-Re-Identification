"""
fuse_eval.py
------------
Step 1 of the structure-mask-fusion experiment: **late fusion** of two
independently fine-tuned models.

Compares three representations under the identical train-gallery / query
retrieval protocol used by ``evaluate_retrieval.py``:

    1. color-only   — the existing fine-tuned RGB model
    2. mask-only    — the new fine-tuned binary-mask (gray) model
    3. fused        — per-capture concatenation of the two L2-normed
                      embeddings, re-weighted so cosine similarity becomes a
                      convex combination of the color and mask similarities.

Because both branch embeddings are unit-norm, the weighted concatenation

    z = [ sqrt(w) * z_color ,  sqrt(1-w) * z_mask ]          (already unit-norm)

yields  cos(z_a, z_b) = w·cos(color) + (1-w)·cos(mask),  i.e. embedding-level
concat == score-level averaging.  w is swept on the *val* split and the best w
is applied to *test* (no test-set tuning).

Color and mask embeddings are aligned per capture via ``element_id`` (the two
extractions may not share row order, and a capture can have one image kind but
not the other), so only captures present in *both* are compared.

Run (after training the mask model and extracting its embeddings):
    python -m scripts.fuse_eval --query test
    python -m scripts.fuse_eval --query val  --weight 0.5     # fixed w, no sweep
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
from pathlib import Path

import faiss
import numpy as np

from scripts.evaluate_retrieval import (
    rank_accuracy,
    mean_average_precision,
    threshold_scan,
)

EMB_DIR = Path(__file__).parent.parent / "embeddings"


# ── Loading / alignment ─────────────────────────────────────────────────────

def _load(split: str, kind: str, tag: str):
    stem = f"{split}_{kind}_{tag}" if tag else f"{split}_{kind}"
    prefix = str(EMB_DIR / stem)
    embs = np.load(f"{prefix}_embeddings.npy")
    labels = np.load(f"{prefix}_labels.npy")
    eids = np.load(f"{prefix}_element_ids.npy")
    return embs, labels, eids


def _l2(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


def load_aligned(split: str, color_tag: str, mask_tag: str):
    """Return (color_emb, mask_emb, labels) aligned per element_id.

    Both embedding matrices are re-L2-normed defensively. Rows correspond to
    the same physical capture (element_id) and carry the same individual_id.
    """
    c_emb, c_lab, c_eid = _load(split, "color", color_tag)
    m_emb, m_lab, m_eid = _load(split, "gray", mask_tag)

    c_idx = {int(e): i for i, e in enumerate(c_eid)}
    m_idx = {int(e): i for i, e in enumerate(m_eid)}
    common = sorted(set(c_idx) & set(m_idx))

    ci = np.array([c_idx[e] for e in common])
    mi = np.array([m_idx[e] for e in common])

    labels = c_lab[ci]
    assert np.array_equal(labels, m_lab[mi]), "label mismatch after element_id align"

    dropped = (len(c_eid) - len(common)) + (len(m_eid) - len(common))
    if dropped:
        print(f"  [{split}] aligned {len(common)} captures "
              f"(color={len(c_eid)}, mask={len(m_eid)}, unmatched dropped)")
    return _l2(c_emb[ci]), _l2(m_emb[mi]), labels


def fuse(color: np.ndarray, mask: np.ndarray, w: float) -> np.ndarray:
    """Weighted concat of unit embeddings; result is already unit-norm."""
    return np.concatenate(
        [np.sqrt(w) * color, np.sqrt(1.0 - w) * mask], axis=1
    ).astype(np.float32)


# ── Metrics (mirror evaluate_retrieval's protocol) ──────────────────────────

def retrieval_metrics(gallery_emb, gallery_lab, query_emb, query_lab,
                      k_max: int = 10):
    index = faiss.IndexFlatIP(gallery_emb.shape[1])
    index.add(np.ascontiguousarray(gallery_emb))
    distances, indices = index.search(np.ascontiguousarray(query_emb), k_max)

    gset = set(gallery_lab.tolist())
    known = np.array([q in gset for q in query_lab])
    kq_lab, kq_idx = query_lab[known], indices[known]

    r1 = rank_accuracy(kq_lab, gallery_lab, kq_idx, 1)
    r5 = rank_accuracy(kq_lab, gallery_lab, kq_idx, 5)
    r10 = rank_accuracy(kq_lab, gallery_lab, kq_idx, 10)
    mAP = mean_average_precision(kq_lab, gallery_lab, kq_idx)

    scan = threshold_scan(query_lab, gallery_lab, distances[:, 0])
    far = np.array([x[1] for x in scan])
    frr = np.array([x[2] for x in scan])
    i = int(np.argmin(np.abs(far - frr)))
    eer = (scan[i][1] + scan[i][2]) / 2
    return dict(r1=r1, r5=r5, r10=r10, mAP=mAP, eer=eer,
                n_known=int(known.sum()), n_novel=int((~known).sum()))


def _row(name: str, m: dict) -> str:
    return (f"  {name:<14} R1={m['r1']:.3f}  R5={m['r5']:.3f}  "
            f"R10={m['r10']:.3f}  mAP={m['mAP']:.3f}  EER={m['eer']:.3f}")


# ── Main ────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="Late-fusion (color + mask) retrieval eval")
    p.add_argument("--query", default="test", choices=["val", "test"])
    p.add_argument("--color-tag", default="best_model",
                   help="tag of fine-tuned COLOR embeddings (kind=color)")
    p.add_argument("--mask-tag", default="best_model",
                   help="tag of fine-tuned MASK embeddings (kind=gray)")
    p.add_argument("--weight", type=float, default=None,
                   help="fixed color weight w in [0,1]; if omitted, sweep on val")
    p.add_argument("--k", type=int, default=10)
    args = p.parse_args()

    # Gallery is always the train split, aligned across both kinds.
    g_color, g_mask, g_lab = load_aligned("train", args.color_tag, args.mask_tag)
    q_color, q_mask, q_lab = load_aligned(args.query, args.color_tag, args.mask_tag)

    print(f"\nGallery (train): {len(g_lab)} captures, {len(set(g_lab.tolist()))} individuals")
    print(f"Queries ({args.query})  : {len(q_lab)} captures, {len(set(q_lab.tolist()))} individuals")

    # ── Single-modality baselines ───────────────────────────────────────────
    m_color = retrieval_metrics(g_color, g_lab, q_color, q_lab, args.k)
    m_mask = retrieval_metrics(g_mask, g_lab, q_mask, q_lab, args.k)
    print(f"\n── Single modality ({m_color['n_known']} known / "
          f"{m_color['n_novel']} novel queries) ──")
    print(_row("color-only", m_color))
    print(_row("mask-only", m_mask))

    # ── Choose fusion weight ────────────────────────────────────────────────
    if args.weight is not None:
        best_w = args.weight
        print(f"\n── Fusion (fixed w={best_w:.2f}) ──")
    else:
        # Sweep w on the VAL split (never on the query split if query==test).
        sv_color, sv_mask, sv_lab = (
            (q_color, q_mask, q_lab) if args.query == "val"
            else load_aligned("val", args.color_tag, args.mask_tag)
        )
        weights = np.round(np.linspace(0.1, 0.9, 9), 2)
        print("\n── Weight sweep on val (selecting by R1) ──")
        best_w, best_r1 = 0.5, -1.0
        for w in weights:
            # gallery = train, query = val (both fused at weight w)
            mm = retrieval_metrics(fuse(g_color, g_mask, w), g_lab,
                                   fuse(sv_color, sv_mask, w), sv_lab, args.k)
            tag = ""
            if mm["r1"] > best_r1:
                best_r1, best_w = mm["r1"], float(w)
                tag = "  ← best"
            print(f"    w={w:.2f}  val R1={mm['r1']:.3f}  mAP={mm['mAP']:.3f}{tag}")
        print(f"\n── Fusion (best w={best_w:.2f} from val sweep) ──")

    m_fused = retrieval_metrics(fuse(g_color, g_mask, best_w), g_lab,
                                fuse(q_color, q_mask, best_w), q_lab, args.k)
    print(_row(f"fused w={best_w:.2f}", m_fused))

    # ── Verdict ───────────────────────────────────────────────────────────────
    best_single = max(m_color["r1"], m_mask["r1"])
    delta = m_fused["r1"] - best_single
    verdict = "fusion HELPS" if delta > 0 else "fusion does not beat best single modality"
    print(f"\nΔR1 (fused − best single) = {delta:+.3f}  →  {verdict}")


if __name__ == "__main__":
    main()
