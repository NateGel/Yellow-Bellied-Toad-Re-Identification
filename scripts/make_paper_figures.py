"""
make_paper_figures.py
---------------------
Regenerates the three result figures of the paper revision with the
multi-seed numbers (no TTA, aligned query set — same protocol as Table 2):

  Fig_Retrieval_Comparison.png   bar chart R1/R5/R10/mAP/1-EER.
                                 RGB + Mask = mean over seeds 0,1,2
                                 (results/bootstrap_{val,test}.csv),
                                 Dual frozen / fine-tuned = single runs
                                 (results/comparison_{val,test}_notta.csv).
  Fig_CMC_Color_Mask.png         CMC k=1..10. RGB + Mask = per-k mean over
                                 seeds; dual-ft = single run.
  Fig_Similarity_Score_Dist.png  known vs novel max-similarity histograms.
                                 RGB + Mask = seed 0; dual-ft = single run.

Fig. 5 needs only the CSVs. Figs. 6/7 need the embeddings
  embeddings/{train,val,test}_{color,gray}_dinov2b_s{seed}_*.npy  (run_seeds.sh)
  embeddings/{train,val,test}_dual_dual_ft_*.npy                  (run_step2_dual.sh)

Metric definitions follow fuse_eval.retrieval_metrics exactly (train gallery,
top-10 FAISS IP search, Rank-k over known queries, EER from a 50-step
threshold sweep), so values at k=1/5/10 and the EER match Table 2.

Run:
    python -m scripts.make_paper_figures                    # all available figures
    python -m scripts.make_paper_figures --only retrieval
    python -m scripts.make_paper_figures --out figures --seeds 0 1 2 --dist-seed 0
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
from pathlib import Path

import faiss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
RES_DIR = ROOT / "results"
N_THRESH = 50   # as in evaluate_retrieval.threshold_scan / Table 2
K_MAX = 10

SPLIT_TITLE = {"val": "Validation (2023)", "test": "Test (2024)"}
COLORS = {"RGB": "#1565c0", "Mask": "#2e7d32",
          "Dual (frozen)": "#9e9e9e", "Dual (fine-tuned)": "#b71c1c"}

try:
    plt.style.use("seaborn-v0_8-whitegrid")
except OSError:
    plt.style.use("seaborn-whitegrid")
plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 300,
                     "axes.titlesize": 13, "axes.labelsize": 11,
                     "legend.fontsize": 10, "font.size": 11})
PCT = plt.FuncFormatter(lambda y, _: f"{y:.0%}")


# ── Fig. 5: retrieval comparison (CSV only) ─────────────────────────────────

def retrieval_values(split: str) -> dict[str, list[float]]:
    boot = pd.read_csv(RES_DIR / f"bootstrap_{split}.csv")
    comp = pd.read_csv(RES_DIR / f"comparison_{split}_notta.csv").set_index("model")
    out = {}
    for name, row in (("RGB", "DINOv2+ArcFace RGB"), ("Mask", "DINOv2+ArcFace Mask")):
        b = boot[boot["model"] == row].set_index("metric")
        assert int(b.loc["R1", "n_seeds"]) == 3, f"{row}: expected 3 seeds"
        m = b["mean"]
        out[name] = [m["R1"], m["R5"], m["R10"], m["mAP"], 1 - m["EER"]]
    for name, row in (("Dual (frozen)", "dual-branch"), ("Dual (fine-tuned)", "dual-ft")):
        r = comp.loc[row]
        out[name] = [r["R1"], r["R5"], r["R10"], r["mAP"], 1 - r["EER"]]
    return out


def fig_retrieval(out_dir: Path) -> Path:
    labels = ["Rank-1", "Rank-5", "Rank-10", "mAP", "1 − EER"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
    for ax, split in zip(axes, ("val", "test")):
        vals = retrieval_values(split)
        x = np.arange(len(labels))
        n, w = len(vals), 0.20
        for i, (name, v) in enumerate(vals.items()):
            bars = ax.bar(x + (i - (n - 1) / 2) * w, v, w, label=name,
                          color=COLORS[name], alpha=0.93, edgecolor="white")
            for bar, y in zip(bars, v):
                # round like the tables: first to 0.1 %, then half-up to an integer
                lab = f"{int(round(100 * y, 1) + 0.5)}%"
                ax.text(bar.get_x() + bar.get_width() / 2, y + 0.008, lab,
                        ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=11)
        ax.set_ylim(0.45, 1.05)
        ax.set_ylabel("Score (higher = better)")
        ax.set_title(SPLIT_TITLE[split])
        ax.yaxis.set_major_formatter(PCT)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), fontsize=10,
               frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = out_dir / "Fig_Retrieval_Comparison.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ── Embedding-based metrics (Figs. 6, 7) ────────────────────────────────────

def _load(emb_dir: Path, split: str, kind: str, tag: str):
    p = emb_dir / f"{split}_{kind}_{tag}"
    return (np.load(f"{p}_embeddings.npy"), np.load(f"{p}_labels.npy"),
            np.load(f"{p}_element_ids.npy"))


def _l2(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


def load_aligned(emb_dir: Path, split: str, specs: list[tuple[str, str]]):
    """specs: [(kind, tag)]. Returns list of L2-normed embeddings aligned on
    the element_ids common to all specs, plus the shared labels."""
    raw = [_load(emb_dir, split, k, t) for k, t in specs]
    common = sorted(set.intersection(*(set(e.tolist()) for _, _, e in raw)))
    embs, ref = [], None
    for emb, lab, eid in raw:
        pos = {int(e): i for i, e in enumerate(eid)}
        rows = np.array([pos[e] for e in common])
        embs.append(_l2(emb[rows]).astype(np.float32))
        ref = lab[rows] if ref is None else ref
        assert np.array_equal(ref, lab[rows]), "label mismatch across models"
    return embs, ref


def metrics(g_emb, g_lab, q_emb, q_lab):
    index = faiss.IndexFlatIP(g_emb.shape[1])
    index.add(np.ascontiguousarray(g_emb))
    dist, idx = index.search(np.ascontiguousarray(q_emb), K_MAX)
    known = np.isin(q_lab, g_lab)
    hit = g_lab[idx[known]] == q_lab[known][:, None]          # (n_known, K)
    cmc = np.cumsum(hit, axis=1).clip(max=1).mean(axis=0)      # Rank-k, k=1..K
    best = dist[:, 0]
    taus = np.linspace(best.min(), best.max(), N_THRESH)
    far = np.array([(best[~known] >= t).mean() for t in taus])
    frr = np.array([(best[known] < t).mean() for t in taus])
    i = int(np.argmin(np.abs(far - frr)))
    return dict(cmc=cmc, eer=(far[i] + frr[i]) / 2, tau=float(taus[i]),
                best=best, known=known)


def compute_all(emb_dir: Path, seeds: list[int]):
    """Returns {(model, split): [metrics per run]} for RGB/Mask seeds + dual-ft."""
    specs = ([("RGB", "color", f"dinov2b_s{s}") for s in seeds]
             + [("Mask", "gray", f"dinov2b_s{s}") for s in seeds]
             + [("Dual (fine-tuned)", "dual", "dual_ft")])
    missing = [f"{sp}_{k}_{t}" for _, k, t in specs for sp in ("train", "val", "test")
               if not (emb_dir / f"{sp}_{k}_{t}_embeddings.npy").exists()]
    if missing:
        raise FileNotFoundError("missing embeddings in " f"{emb_dir}:\n  " + "\n  ".join(missing))
    g, g_lab = load_aligned(emb_dir, "train", [(k, t) for _, k, t in specs])
    res = {}
    for split in ("val", "test"):
        q, q_lab = load_aligned(emb_dir, split, [(k, t) for _, k, t in specs])
        for (name, _, tag), ge, qe in zip(specs, g, q):
            m = metrics(ge, g_lab, qe, q_lab)
            m["tag"] = tag
            res.setdefault((name, split), []).append(m)
    return res


def fig_cmc(res, out_dir: Path) -> Path:
    ks = np.arange(1, K_MAX + 1)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
    for ax, split in zip(axes, ("val", "test")):
        for name in ("RGB", "Mask", "Dual (fine-tuned)"):
            cmc = np.mean([m["cmc"] for m in res[(name, split)]], axis=0)
            ax.plot(ks, cmc, "o-", color=COLORS[name], linewidth=2, markersize=6,
                    label=name)
            dy = {"Mask": 7, "Dual (fine-tuned)": -13}.get(name, -4)   # avoid overlap at k=1
            ax.annotate(f"{cmc[0]:.1%}", xy=(1, cmc[0]), xytext=(7, dy),
                        textcoords="offset points", fontsize=8.5, color=COLORS[name])
        ax.set_xlabel("Rank k")
        ax.set_ylabel("Rank-k accuracy")
        ax.set_title(SPLIT_TITLE[split])
        ax.set_xticks(ks)
        ax.set_ylim(0.55, 1.02)
        ax.yaxis.set_major_formatter(PCT)
        ax.legend(loc="lower right")
    fig.tight_layout()
    path = out_dir / "Fig_CMC_Color_Mask.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_dist(res, out_dir: Path, seeds: list[int], dist_seed: int) -> Path:
    j = seeds.index(dist_seed)
    rows = [("RGB", j), ("Mask", j), ("Dual (fine-tuned)", 0)]
    fig, axes = plt.subplots(len(rows), 2, figsize=(13, 9))
    for i, (name, r) in enumerate(rows):
        for jj, split in enumerate(("val", "test")):
            ax, m = axes[i, jj], res[(name, split)][r]
            ks, ns = m["best"][m["known"]], m["best"][~m["known"]]
            bins = np.linspace(m["best"].min() - 0.01, min(m["best"].max() + 0.01, 1.0), 40)
            ax.hist(ks, bins=bins, alpha=0.65, color="steelblue", density=True,
                    label=f"Known (n={len(ks)})")
            ax.hist(ns, bins=bins, alpha=0.65, color="tomato", density=True,
                    label=f"Novel (n={len(ns)})")
            ax.axvline(m["tau"], color="black", linestyle="--", linewidth=1.6,
                       label=f"EER={m['eer']:.1%}  (τ={m['tau']:.2f})")
            sfx = f" (seed {dist_seed})" if name in ("RGB", "Mask") else ""
            ax.set_title(f"{name}{sfx} — {SPLIT_TITLE[split]}")
            ax.set_xlabel("Best cosine similarity")
            ax.set_ylabel("Density")
            ax.legend(fontsize=8)
    fig.tight_layout()
    path = out_dir / "Fig_Similarity_Score_Dist.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def check_against_tables(res):
    """CMC at k=1/5/10 and EER (seed means) must reproduce bootstrap_*.csv."""
    for split in ("val", "test"):
        boot = pd.read_csv(RES_DIR / f"bootstrap_{split}.csv")
        for name, row in (("RGB", "DINOv2+ArcFace RGB"), ("Mask", "DINOv2+ArcFace Mask")):
            b = boot[boot["model"] == row].set_index("metric")["mean"]
            runs = res[(name, split)]
            cmc = np.mean([m["cmc"] for m in runs], axis=0)
            eer = np.mean([m["eer"] for m in runs])
            got = dict(R1=cmc[0], R5=cmc[4], R10=cmc[9], EER=eer)
            for k, v in got.items():
                flag = "ok" if abs(v - b[k]) < 1e-9 else f"DIFF (table {b[k]:.4f})"
                print(f"  {split:<4} {name:<5} {k:<4} {v:.4f}  {flag}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--out", default=str(ROOT / "figures"))
    p.add_argument("--emb-dir", default=str(ROOT / "embeddings"))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--dist-seed", type=int, default=0)
    p.add_argument("--only", choices=["retrieval", "cmc", "dist"], default=None)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.only in (None, "retrieval"):
        print("→", fig_retrieval(out))
    if a.only in (None, "cmc", "dist"):
        res = compute_all(Path(a.emb_dir), a.seeds)
        print("Consistency check vs. results/bootstrap_*.csv:")
        check_against_tables(res)
        if a.only in (None, "cmc"):
            print("→", fig_cmc(res, out))
        if a.only in (None, "dist"):
            print("→", fig_dist(res, out, a.seeds, a.dist_seed))


if __name__ == "__main__":
    main()
