"""Generate the LaTeX result tables of the report from results/bootstrap_*.csv
(no hand-typed numbers). Writes complete tabularx blocks: tab_{val,test}.tex,
diff_{val,test}.tex.

    python docs/report/make_tables.py results docs/report
"""
import csv
import sys
from pathlib import Path

res, out = Path(sys.argv[1]), Path(sys.argv[2])
M = ["R1", "R5", "R10", "mAP", "EER"]
HEAD = "Rank-1 & Rank-5 & Rank-10 & mAP & EER"
ROWS = [
    ("DINOv2+ArcFace RGB",          r"DINOv2-B + ArcFace, RGB"),
    ("DINOv2+ArcFace Mask",         r"DINOv2-B + ArcFace, Maske"),
    ("MegaDescriptor RGB",          r"MegaDescriptor (frozen), RGB"),
    ("MegaDescriptor Mask",         r"MegaDescriptor (frozen), Maske"),
    ("MegaDescriptor+ArcFace RGB",  r"\textbf{MegaDescriptor + ArcFace, RGB}"),
    ("MegaDescriptor+ArcFace Mask", r"\textbf{MegaDescriptor + ArcFace, Maske}"),
    None,
    ("DINOv2+ArcFace RGB (orig)",   r"DINOv2-B + ArcFace, RGB (Originalmodell)"),
    ("DINOv2+ArcFace Mask (orig)",  r"DINOv2-B + ArcFace, Maske (Originalmodell)"),
]
DIFFS = [
    ("DINOv2+ArcFace Mask", "DINOv2+ArcFace RGB", r"DINOv2-B + ArcFace: Maske $-$ RGB"),
    ("MegaDescriptor Mask", "MegaDescriptor RGB", r"MegaDescriptor (frozen): Maske $-$ RGB"),
    ("MegaDescriptor+ArcFace Mask", "MegaDescriptor+ArcFace RGB", r"MegaDescriptor + ArcFace: Maske $-$ RGB"),
    None,
    ("MegaDescriptor+ArcFace RGB", "MegaDescriptor RGB", r"MegaDescriptor RGB: fine-tuned $-$ frozen"),
    ("MegaDescriptor+ArcFace Mask", "MegaDescriptor Mask", r"MegaDescriptor Maske: fine-tuned $-$ frozen"),
    None,
    ("MegaDescriptor+ArcFace RGB", "DINOv2+ArcFace RGB", r"RGB, fine-tuned: MegaDescriptor $-$ DINOv2-B"),
    ("MegaDescriptor+ArcFace Mask", "DINOv2+ArcFace Mask", r"Maske, fine-tuned: MegaDescriptor $-$ DINOv2-B"),
]


def pct(x):
    return f"{100 * float(x):.1f}"


def spct(x):
    return f"{100 * float(x):+.1f}".replace("-", "$-$")


def block(colspec, header, lines):
    return "\n".join([
        r"{\small\setlength{\tabcolsep}{4pt}",
        rf"\begin{{tabularx}}{{\textwidth}}{{{colspec}}}",
        r"\toprule", header + r" \\", r"\midrule",
        *lines, r"\bottomrule", r"\end{tabularx}}", ""])


for q in ("val", "test"):
    d = {(r["model"], r["metric"]): r for r in csv.DictReader(open(res / f"bootstrap_{q}.csv"))}
    lines = []
    for row in ROWS:
        if row is None:
            lines.append(r"\midrule")
            continue
        key, label = row
        cells = []
        for m in M:
            r = d[(key, m)]
            sd = f"\\,$\\pm$\\,{pct(r['seed_sd'])}" if int(r["n_seeds"]) > 1 else ""
            cells.append(f"\\cell{{{pct(r['mean'])}{sd}}}{{{pct(r['ci_lo'])}, {pct(r['ci_hi'])}}}")
        lines.append(f"{label} & {d[(key, 'R1')]['n_seeds']} & " + " & ".join(cells) + r" \\")
    (out / f"tab_{q}.tex").write_text(block("@{}Y c c c c c c@{}", "Modell & Seeds & " + HEAD, lines))

    dd = {(r["a"], r["b"], r["metric"]): r for r in csv.DictReader(open(res / f"bootstrap_{q}_diffs.csv"))}
    lines = []
    for row in DIFFS:
        if row is None:
            lines.append(r"\midrule")
            continue
        a, b, label = row
        cells = []
        for m in M:
            r = dd[(a, b, m)]
            top = spct(r["diff"])
            if r["significant"] == "True":
                top = f"\\textbf{{{top}}}"
            cells.append(f"\\cell{{{top}}}{{{spct(r['ci_lo'])}, {spct(r['ci_hi'])}}}")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    (out / f"diff_{q}.tex").write_text(block("@{}Y c c c c c@{}", "Vergleich & " + HEAD, lines))
print("tables ok")
