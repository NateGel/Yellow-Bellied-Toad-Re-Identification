"""
make_paper_tables.py
--------------------
Result tables for the paper revision, generated from the *same* CSVs as the
figures (scripts/make_paper_figures.py), so tables and figures always match.

  multi-seed rows (mean over seeds 0,1,2) : results/bootstrap_{val,test}.csv
  single-run rows (dual-branch)           : results/comparison_{val,test}_notta.csv

No TTA, aligned query set, metric definitions as in Table 2 of the paper.
Values in %, EER lower = better. As requested, no SD in the paper tables
(SD and 95 % CIs are in results/bootstrap_*.csv).

Run:
    python -m scripts.make_paper_tables          # → results/paper_tables.{md,tex}
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
RES = ROOT / "results"
M = ["R1", "R5", "R10", "mAP", "EER"]
HEAD = ["Rank-1", "Rank-5", "Rank-10", "mAP", "EER"]
SPLITS = {"val": "Validation (2023)", "test": "Test (2024)"}

# (label in paper, source, key, note)
ROWS = [
    ("DINOv2 + ArcFace, RGB",          "boot", "DINOv2+ArcFace RGB",          "mean of 3 seeds"),
    ("DINOv2 + ArcFace, Mask",         "boot", "DINOv2+ArcFace Mask",         "mean of 3 seeds"),
    ("Dual-branch (frozen)",           "comp", "dual-branch",                 "single run"),
    ("Dual-branch (fine-tuned)",       "comp", "dual-ft",                     "single run"),
    ("MegaDescriptor, RGB",            "boot", "MegaDescriptor RGB",          "frozen, deterministic"),
    ("MegaDescriptor, Mask",           "boot", "MegaDescriptor Mask",         "frozen, deterministic"),
    ("MegaDescriptor + ArcFace, RGB",  "boot", "MegaDescriptor+ArcFace RGB",  "mean of 3 seeds"),
    ("MegaDescriptor + ArcFace, Mask", "boot", "MegaDescriptor+ArcFace Mask", "mean of 3 seeds"),
]


def values(split: str) -> list[tuple[str, list[float], str]]:
    boot = pd.read_csv(RES / f"bootstrap_{split}.csv")
    comp = pd.read_csv(RES / f"comparison_{split}_notta.csv").set_index("model")
    out = []
    for label, src, key, note in ROWS:
        if src == "boot":
            b = boot[boot["model"] == key].set_index("metric")
            v = [b.loc[m, "mean"] for m in M]
        else:
            v = [comp.loc[key, m] for m in M]
        out.append((label, [100 * x for x in v], note))
    return out


def main() -> None:
    md, tex = [], []
    for split, title in SPLITS.items():
        rows = values(split)
        md += [f"### {title}", "", "| Model | " + " | ".join(HEAD) + " | Note |",
               "|---|" + "---:|" * len(HEAD) + "---|"]
        md += [f"| {l} | " + " | ".join(f"{x:.1f}" for x in v) + f" | {n} |" for l, v, n in rows]
        md.append("")
        tex += [f"% {title}", r"\begin{tabular}{lrrrrr}", r"\toprule",
                "Model & " + " & ".join(HEAD) + r" \\", r"\midrule"]
        for i, (l, v, _n) in enumerate(rows):
            if i == 4:
                tex.append(r"\midrule")
            tex.append(f"{l} & " + " & ".join(f"{x:.1f}" for x in v) + r" \\")
        tex += [r"\bottomrule", r"\end{tabular}", ""]
    (RES / "paper_tables.md").write_text("\n".join(md))
    (RES / "paper_tables.tex").write_text("\n".join(tex))
    print("\n".join(md))
    print(f"→ {RES / 'paper_tables.md'}\n→ {RES / 'paper_tables.tex'}")


if __name__ == "__main__":
    main()
