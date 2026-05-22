"""
compare_models.py
-----------------
One unified retrieval comparison table for the paper: color-only, mask-only,
and dual-branch, evaluated on the **exact same query set** (captures aligned by
element_id across all models) under the identical train-gallery protocol used
by evaluate_retrieval.py.

Each model is a (name, kind, tag) spec pointing at embeddings/{split}_{kind}_{tag}_*.npy.
Defaults assume the no-TTA embeddings produced by the step-1/step-2 scripts:

    color : color / best_model
    mask  : gray  / best_model
    dual  : dual  / dual_model

Run:
    python -m scripts.compare_models --query test
    python -m scripts.compare_models --query test --dual-tag dual_ft   # a 2nd dual variant
    # add more variants ad hoc:
    python -m scripts.compare_models --query test \
        --extra "dual-ft:dual:dual_ft" --extra "mask-tta:gray:mask_tta"
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import csv
from pathlib import Path

import numpy as np

from scripts.fuse_eval import _load, _l2, retrieval_metrics

EMB_DIR = Path(__file__).parent.parent / "embeddings"


def load_all(split: str, specs: list[tuple[str, str, str]]):
    """Load every model's embeddings for `split`, aligned on the common
    element_ids shared by all models. Returns dict name -> (emb, labels) plus
    the shared labels array."""
    raw = {}
    eid_sets = []
    for name, kind, tag in specs:
        emb, lab, eid = _load(split, kind, tag)
        raw[name] = (emb, lab, {int(e): i for i, e in enumerate(eid)})
        eid_sets.append(set(int(e) for e in eid))

    common = sorted(set.intersection(*eid_sets))
    out = {}
    labels_ref = None
    for name, kind, tag in specs:
        emb, lab, idx = raw[name]
        rows = np.array([idx[e] for e in common])
        out[name] = _l2(emb[rows])
        if labels_ref is None:
            labels_ref = lab[rows]
        else:
            assert np.array_equal(labels_ref, lab[rows]), f"label mismatch for {name}"
    return out, labels_ref, len(common)


def main() -> None:
    p = argparse.ArgumentParser(description="Unified color/mask/dual comparison table")
    p.add_argument("--query", default="test", choices=["val", "test"])
    p.add_argument("--color-tag", default="best_model")
    p.add_argument("--mask-tag", default="best_model")
    p.add_argument("--dual-tag", default="dual_model")
    p.add_argument("--extra", action="append", default=[],
                   help="extra model as 'name:kind:tag' (repeatable)")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--csv", default=None, help="optional path to save the table as CSV")
    args = p.parse_args()

    specs = [
        ("color-only", "color", args.color_tag),
        ("mask-only", "gray", args.mask_tag),
        ("dual-branch", "dual", args.dual_tag),
    ]
    for e in args.extra:
        name, kind, tag = e.split(":")
        specs.append((name, kind, tag))

    gallery, g_lab, n_g = load_all("train", specs)
    query, q_lab, n_q = load_all(args.query, specs)

    print(f"\nGallery (train): {n_g} captures, {len(set(g_lab.tolist()))} individuals")
    print(f"Queries ({args.query})  : {n_q} captures, {len(set(q_lab.tolist()))} individuals "
          f"(identical set across all models)")

    rows = []
    first = retrieval_metrics(gallery[specs[0][0]], g_lab, query[specs[0][0]], q_lab, args.k)
    print(f"\n── Retrieval ({first['n_known']} known / {first['n_novel']} novel queries) ──")
    print(f"  {'model':<14}{'R1':>7}{'R5':>7}{'R10':>7}{'mAP':>8}{'EER':>8}")
    print("  " + "-" * 50)
    for name, _kind, _tag in specs:
        m = retrieval_metrics(gallery[name], g_lab, query[name], q_lab, args.k)
        print(f"  {name:<14}{m['r1']:>7.3f}{m['r5']:>7.3f}{m['r10']:>7.3f}"
              f"{m['mAP']:>8.3f}{m['eer']:>8.3f}")
        rows.append({"model": name, "R1": m["r1"], "R5": m["r5"], "R10": m["r10"],
                     "mAP": m["mAP"], "EER": m["eer"]})

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["model", "R1", "R5", "R10", "mAP", "EER"])
            w.writeheader()
            w.writerows(rows)
        print(f"\nSaved → {args.csv}")


if __name__ == "__main__":
    main()
