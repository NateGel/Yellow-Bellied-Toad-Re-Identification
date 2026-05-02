"""
evaluate_retrieval.py
---------------------
Builds a faiss index from train embeddings, queries val/test, and reports:
  - Rank-1 / Rank-5 / Rank-10 accuracy    (closed-set: known individuals)
  - mAP                                   (closed-set)
  - FAR / FRR curve + EER                 (open-set distance threshold scan)

Saves threshold scan to embeddings/threshold_scan_{query}_{kind}.npy for plotting.

Run:
    python -m scripts.evaluate_retrieval
    python -m scripts.evaluate_retrieval --query test --kind color
"""

# faiss-cpu and PyTorch each ship libomp.dylib; without this the OS aborts
# when faiss initialises OpenMP inside a process where torch already loaded it.
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
from pathlib import Path

import faiss
import numpy as np

from scripts.rerank import rerank

EMB_DIR = Path(__file__).parent.parent / "embeddings"


# ── I/O helpers ──────────────────────────────────────────────────────────────

def load(split: str, kind: str, tag: str = ""):
    stem   = f"{split}_{kind}_{tag}" if tag else f"{split}_{kind}"
    prefix = str(EMB_DIR / stem)
    embs   = np.load(f"{prefix}_embeddings.npy")   # float32 (N, D)
    labels = np.load(f"{prefix}_labels.npy")        # int64   (N,)
    return embs, labels


# ── Metrics ───────────────────────────────────────────────────────────────────

def rank_accuracy(query_labels: np.ndarray, gallery_labels: np.ndarray,
                  indices: np.ndarray, k: int) -> float:
    correct = sum(
        ql in gallery_labels[nn[:k]]
        for ql, nn in zip(query_labels, indices)
    )
    return correct / len(query_labels)


def mean_average_precision(query_labels: np.ndarray, gallery_labels: np.ndarray,
                           indices: np.ndarray) -> float:
    APs = []
    for ql, nn in zip(query_labels, indices):
        relevant = gallery_labels[nn] == ql
        if not relevant.any():
            continue
        n_correct, precisions = 0, []
        for j, hit in enumerate(relevant):
            if hit:
                n_correct += 1
                precisions.append(n_correct / (j + 1))
        APs.append(np.mean(precisions))
    return float(np.mean(APs)) if APs else 0.0


def threshold_scan(query_labels: np.ndarray, gallery_labels: np.ndarray,
                   best_distances: np.ndarray, n_steps: int = 50):
    """
    Sweep threshold τ over the range of best-match cosine similarities.
    Accept a query if its best-match similarity ≥ τ.

    Returns list of (τ, FAR, FRR) tuples.
    """
    train_ids  = set(gallery_labels.tolist())
    known_mask = np.array([ql in train_ids for ql in query_labels])
    novel_mask = ~known_mask

    thresholds = np.linspace(best_distances.min(), best_distances.max(), n_steps)
    results = []
    for tau in thresholds:
        accepted   = best_distances >= tau
        far = float(accepted[novel_mask].mean()) if novel_mask.any() else float("nan")
        frr = float((~accepted)[known_mask].mean()) if known_mask.any() else float("nan")
        results.append((float(tau), far, frr))
    return results


# ── Main evaluation ───────────────────────────────────────────────────────────

def evaluate(query_split: str, kind: str, k_max: int = 10, tag: str = "",
             use_rerank: bool = False) -> None:
    train_embs, train_labels = load("train", kind, tag)
    query_embs, query_labels = load(query_split, kind, tag)

    print(f"\nGallery (train) : {len(train_embs):>5} embeddings, "
          f"{len(set(train_labels.tolist()))} individuals")
    print(f"Queries ({query_split:<5}) : {len(query_embs):>5} embeddings, "
          f"{len(set(query_labels.tolist()))} individuals")

    # Build inner-product index (cosine sim on L2-normed vectors)
    index = faiss.IndexFlatIP(train_embs.shape[1])
    index.add(train_embs)
    distances, indices = index.search(query_embs, k_max)

    if use_rerank:
        print("\n  Applying k-reciprocal re-ranking …")
        distances, indices = rerank(
            query_embs, train_embs, indices, distances,
            k1=20, k2=6, lambda_value=0.3,
        )

    # ── Closed-set evaluation ─────────────────────────────────────────────────
    train_id_set = set(train_labels.tolist())
    known_mask   = np.array([ql in train_id_set for ql in query_labels])
    kq_embs      = query_embs[known_mask]
    kq_labels    = query_labels[known_mask]

    # Re-compute indices with re-ranking applied for known queries
    kq_distances = distances[known_mask]
    kq_indices   = indices[known_mask]

    r1  = rank_accuracy(kq_labels, train_labels, kq_indices, k=1)
    r5  = rank_accuracy(kq_labels, train_labels, kq_indices, k=5)
    r10 = rank_accuracy(kq_labels, train_labels, kq_indices, k=10)
    mAP = mean_average_precision(kq_labels, train_labels, kq_indices)

    n_known = int(known_mask.sum())
    n_novel = int((~known_mask).sum())

    print(f"\n── Closed-set  ({n_known} queries with identity in gallery) ──")
    print(f"  Rank-1  : {r1:.3f}")
    print(f"  Rank-5  : {r5:.3f}")
    print(f"  Rank-10 : {r10:.3f}")
    print(f"  mAP     : {mAP:.3f}")

    # ── Open-set evaluation ───────────────────────────────────────────────────
    print(f"\n── Open-set  ({n_novel} novel / {n_known} known queries) ──")
    best_dist = distances[:, 0]
    scan = threshold_scan(query_labels, train_labels, best_dist)

    far_arr = np.array([x[1] for x in scan])
    frr_arr = np.array([x[2] for x in scan])
    eer_idx = int(np.argmin(np.abs(far_arr - frr_arr)))
    tau_eer, far_eer, frr_eer = scan[eer_idx]
    eer = (far_eer + frr_eer) / 2

    print(f"  EER threshold : {tau_eer:.4f}")
    print(f"  EER FAR       : {far_eer:.3f}")
    print(f"  EER FRR       : {frr_eer:.3f}")
    print(f"  EER           : {eer:.3f}")

    # Save scan for notebook plotting
    stem = f"threshold_scan_{query_split}_{kind}_{tag}" if tag else f"threshold_scan_{query_split}_{kind}"
    scan_path = EMB_DIR / f"{stem}.npy"
    np.save(scan_path, np.array(scan))
    print(f"\nThreshold scan → {scan_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default="val",   choices=["val", "test"])
    parser.add_argument("--kind",  default="color", choices=["color", "gray"])
    parser.add_argument("--k",     type=int, default=10)
    parser.add_argument("--tag",   default="",
                        help="Embedding file suffix, e.g. 'best_model' for fine-tuned embeddings")
    parser.add_argument("--rerank", action="store_true",
                        help="Apply k-reciprocal re-ranking post-processing")
    args = parser.parse_args()
    evaluate(args.query, args.kind, k_max=args.k, tag=args.tag,
             use_rerank=args.rerank)


if __name__ == "__main__":
    main()
