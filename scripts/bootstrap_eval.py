"""
bootstrap_eval.py
-----------------
Retrieval metrics with uncertainty: training-seed variation + 95 % bootstrap
confidence intervals, and paired model differences.

Protocol and metric definitions are *identical* to fuse_eval.retrieval_metrics
(train gallery, val/test queries aligned by element_id, Rank-1/5/10 and
top-10 mAP over known queries, EER over all queries with a 50-step threshold
sweep). The full-sample values are asserted to match retrieval_metrics.

Two sources of variance, reported separately:
  * seeds     — each model can be trained with several seeds (tag contains
                "{seed}"). Point estimate = mean over seeds, ± = SD over seeds.
  * bootstrap — which toads happen to be in the query set. Queries are
                resampled **by individual** (all captures of a toad together,
                since they are not independent), stratified into known / novel
                individuals so their ratio stays fixed. The gallery is fixed.
                In each replicate the metric is averaged over the seeds, so the
                CI is the CI of the seed-mean.
The same resampled query sets are used for every model (paired bootstrap), so
the CI of a difference (e.g. Mask − RGB) is much tighter than comparing two
separate CIs. A difference is significant at 5 % if its CI excludes 0.

Run:
    python -m scripts.bootstrap_eval --query test
    python -m scripts.bootstrap_eval --query val --n-boot 2000 --seeds 0 1 2
    # custom models ("name:kind:tag", tag may contain {seed}) and differences:
    python -m scripts.bootstrap_eval --model "RGB:color:dinov2b_s{seed}" \
        --model "Mask:gray:dinov2b_s{seed}" --diff "Mask|RGB"

Outputs: embeddings/bootstrap_{query}.csv and embeddings/bootstrap_{query}_diffs.csv
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import csv
from pathlib import Path
import sys

import faiss
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.compare_models import load_all
from scripts.fuse_eval import retrieval_metrics

EMB_DIR = Path(__file__).parent.parent / "embeddings"
METRICS = ("R1", "R5", "R10", "mAP", "EER")
N_THRESH = 50  # as in evaluate_retrieval.threshold_scan

# Default table for the paper / Reviewer-2 benchmark. Rows whose embeddings do
# not exist (yet) are skipped.
PRESET_MODELS = [
    ("DINOv2+ArcFace RGB",          "color", "dinov2b_s{seed}"),
    ("DINOv2+ArcFace Mask",         "gray",  "dinov2b_s{seed}"),
    ("MegaDescriptor RGB",          "color", "megadescriptor_l384"),
    ("MegaDescriptor Mask",         "gray",  "megadescriptor_l384"),
    ("MegaDescriptor+ArcFace RGB",  "color", "md_l384_s{seed}"),
    ("MegaDescriptor+ArcFace Mask", "gray",  "md_l384_s{seed}"),
    # original (unseeded) single runs, for reference
    ("DINOv2+ArcFace RGB (orig)",   "color", "best_model"),
    ("DINOv2+ArcFace Mask (orig)",  "gray",  "best_model"),
]
PRESET_DIFFS = [
    ("DINOv2+ArcFace Mask", "DINOv2+ArcFace RGB"),
    ("MegaDescriptor Mask", "MegaDescriptor RGB"),
    ("MegaDescriptor+ArcFace Mask", "MegaDescriptor+ArcFace RGB"),
    ("MegaDescriptor+ArcFace RGB", "DINOv2+ArcFace RGB"),
    ("MegaDescriptor+ArcFace Mask", "DINOv2+ArcFace Mask"),
    ("MegaDescriptor+ArcFace RGB", "MegaDescriptor RGB"),
    ("MegaDescriptor+ArcFace Mask", "MegaDescriptor Mask"),
    ("DINOv2+ArcFace Mask (orig)", "DINOv2+ArcFace RGB (orig)"),
]


# ── Per-query outcomes ──────────────────────────────────────────────────────

def per_query(gallery, g_lab, query, q_lab, k: int = 10) -> dict:
    """Everything the metrics need, per query (computed once, then resampled)."""
    index = faiss.IndexFlatIP(gallery.shape[1])
    index.add(np.ascontiguousarray(gallery))
    dist, idx = index.search(np.ascontiguousarray(query), k)
    rel = g_lab[idx] == q_lab[:, None]                    # (Q, k)
    # top-k AP exactly as evaluate_retrieval.mean_average_precision
    cum = np.cumsum(rel, axis=1)
    prec = cum / np.arange(1, k + 1)
    n_rel = rel.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ap = np.where(n_rel > 0, (prec * rel).sum(axis=1) / n_rel, np.nan)
    return dict(
        hit1=rel[:, :1].any(1), hit5=rel[:, :5].any(1), hit10=rel[:, :10].any(1),
        ap=ap, best=dist[:, 0].astype(np.float64),
    )


def metrics_from(o: dict, known: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """Metrics on the (multi-)set of query indices `sel` (repeats allowed)."""
    ks = sel[known[sel]]
    r1, r5, r10 = (float(o[h][ks].mean()) for h in ("hit1", "hit5", "hit10"))
    ap = o["ap"][ks]
    ap = ap[~np.isnan(ap)]
    mAP = float(ap.mean()) if ap.size else 0.0

    best, kn = o["best"][sel], known[sel]
    taus = np.linspace(best.min(), best.max(), N_THRESH)
    acc = best[None, :] >= taus[:, None]                  # (T, n)
    far = acc[:, ~kn].mean(1) if (~kn).any() else np.full(N_THRESH, np.nan)
    frr = (~acc[:, kn]).mean(1) if kn.any() else np.full(N_THRESH, np.nan)
    i = int(np.argmin(np.abs(far - frr)))
    eer = float((far[i] + frr[i]) / 2)
    return np.array([r1, r5, r10, mAP, eer])


# ── Model specs ─────────────────────────────────────────────────────────────

def _have(kind: str, tag: str) -> bool:
    return all((EMB_DIR / f"{s}_{kind}_{tag}_element_ids.npy").exists()
               for s in ("train", "val", "test"))


def expand(models, seeds):
    """name -> list of (kind, tag) runs that exist on disk."""
    out = {}
    for name, kind, tag in models:
        runs = ([(kind, tag.format(seed=s)) for s in seeds] if "{seed}" in tag
                else [(kind, tag)])
        runs = [r for r in runs if _have(*r)]
        if runs:
            out[name] = runs
        else:
            print(f"[skip] {name}: no embeddings for {kind}/{tag}")
    return out


# ── Main ────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="Seed mean/SD + paired cluster-bootstrap CIs",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--query", default="test", choices=["val", "test"])
    p.add_argument("--model", action="append", default=[],
                   help="'name:kind:tag' (tag may contain {seed}); default: benchmark preset")
    p.add_argument("--diff", action="append", default=[],
                   help="'A|B' → report A − B (default: preset differences)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--boot-seed", type=int, default=12345)
    p.add_argument("--k", type=int, default=10)
    args = p.parse_args()

    models = [tuple(m.split(":")) for m in args.model] or PRESET_MODELS
    diffs = [tuple(d.split("|")) for d in args.diff] or PRESET_DIFFS
    runs = expand(models, args.seeds)
    if not runs:
        sys.exit("no embeddings found")

    # Align every run on the common captures (identical query set everywhere).
    specs = [(f"{n}#{i}", kind, tag) for n, rs in runs.items()
             for i, (kind, tag) in enumerate(rs)]
    gallery, g_lab, n_g = load_all("train", specs)
    query, q_lab, n_q = load_all(args.query, specs)
    known = np.isin(q_lab, g_lab)

    outcomes = {}
    for key, _kind, _tag in specs:
        o = per_query(gallery[key], g_lab, query[key], q_lab, args.k)
        # sanity: full-sample values must equal the paper's metric code
        ref = retrieval_metrics(gallery[key], g_lab, query[key], q_lab, args.k)
        full = metrics_from(o, known, np.arange(n_q))
        refv = np.array([ref["r1"], ref["r5"], ref["r10"], ref["mAP"], ref["eer"]])
        assert np.allclose(full, refv, atol=1e-9), (key, full, refv)
        outcomes[key] = o

    # Cluster (individual) bootstrap, stratified known / novel.
    rng = np.random.default_rng(args.boot_seed)
    by_ind = {}
    for i, lab in enumerate(q_lab):
        by_ind.setdefault(int(lab), []).append(i)
    inds_known = [u for u in by_ind if known[by_ind[u][0]]]
    inds_novel = [u for u in by_ind if not known[by_ind[u][0]]]

    def resample() -> np.ndarray:
        pick = list(rng.choice(inds_known, len(inds_known))) + \
               (list(rng.choice(inds_novel, len(inds_novel))) if inds_novel else [])
        return np.concatenate([by_ind[u] for u in pick])

    names = list(runs)
    point = {n: np.array([metrics_from(outcomes[f"{n}#{i}"], known, np.arange(n_q))
                          for i in range(len(runs[n]))]) for n in names}  # (S, 5)
    boot = {n: np.empty((args.n_boot, len(METRICS))) for n in names}
    for b in range(args.n_boot):
        sel = resample()
        for n in names:
            boot[n][b] = np.mean([metrics_from(outcomes[f"{n}#{i}"], known, sel)
                                  for i in range(len(runs[n]))], axis=0)

    print(f"\n=== {args.query}: gallery {n_g} captures, {n_q} queries "
          f"({int(known.sum())} known / {int((~known).sum())} novel; "
          f"{len(inds_known)} / {len(inds_novel)} individuals) — "
          f"{args.n_boot} bootstrap replicates ===")
    print("    mean over seeds ± SD over seeds [95 % bootstrap CI], in %\n")
    rows = []
    w = max(len(n) for n in names) + 2
    print(f"  {'model':<{w}}{'seeds':>6}  " + "".join(f"{m:<24}" for m in METRICS))
    for n in names:
        cells = []
        for j, m in enumerate(METRICS):
            mean = point[n][:, j].mean()
            sd = point[n][:, j].std(ddof=1) if len(point[n]) > 1 else float("nan")
            lo, hi = np.percentile(boot[n][:, j], [2.5, 97.5])
            rows.append(dict(model=n, metric=m, n_seeds=len(point[n]), mean=mean,
                             seed_sd=sd, ci_lo=lo, ci_hi=hi))
            sd_s = f"±{100 * sd:.1f}" if not np.isnan(sd) else "     "
            cells.append(f"{100 * mean:5.1f}{sd_s:>5} [{100 * lo:4.1f},{100 * hi:5.1f}]")
        print(f"  {n:<{w}}{len(point[n]):>6}  " + "".join(f"{c:<24}" for c in cells))

    drows = []
    print("\n  Paired differences A − B (pp) [95 % CI]   * = CI excludes 0")
    for a, bname in diffs:
        if a not in boot or bname not in boot:
            continue
        d_point = point[a].mean(0) - point[bname].mean(0)
        d_boot = boot[a] - boot[bname]
        cells = []
        for j, m in enumerate(METRICS):
            lo, hi = np.percentile(d_boot[:, j], [2.5, 97.5])
            sig = "*" if (lo > 0 or hi < 0) else " "
            drows.append(dict(a=a, b=bname, metric=m, diff=d_point[j], ci_lo=lo,
                              ci_hi=hi, significant=bool(sig == "*")))
            cells.append(f"{100 * d_point[j]:+5.1f} [{100 * lo:+5.1f},{100 * hi:+5.1f}]{sig}")
        print(f"  {a} − {bname}")
        print("    " + "  ".join(f"{m}: {c}" for m, c in zip(METRICS, cells)))

    out = EMB_DIR / f"bootstrap_{args.query}.csv"
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    if drows:
        with open(EMB_DIR / f"bootstrap_{args.query}_diffs.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(drows[0]))
            wr.writeheader()
            wr.writerows(drows)
    print(f"\n  Saved → {out} (+ _diffs.csv)")


if __name__ == "__main__":
    main()
