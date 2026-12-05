"""Build the model-release package (Zenodo) from the local checkpoints.

Copies the best checkpoints under release names, removes machine-specific paths
from the stored training arguments, and writes SHA256SUMS plus the model-card
table (files.md) that docs/zenodo/README.md includes.

    python -m scripts.build_model_release            # → release/zenodo/
    python -m scripts.build_model_release --verify   # only re-check SHA256SUMS

Model weights are not modified: only `args["save_dir"]` (and the dual model's
warm-start paths) are rewritten to repository-relative paths.
"""
import argparse
import hashlib
import shutil
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]

# release name → (source checkpoint, description)
FILES = {}
for bb, src, desc in [("dinov2b", "dinov2b", "DINOv2-B + ArcFace"),
                      ("megadescriptor-l384", "md_l384", "MegaDescriptor-L-384 + ArcFace")]:
    for kind, rep in [("color", "rgb"), ("gray", "mask")]:
        for s in (0, 1, 2):
            FILES[f"{bb}_{rep}_seed{s}.pt"] = (
                f"models/seeds/{src}_{kind}_s{s}/best_model.pt",
                f"{desc}, {'RGB' if rep == 'rgb' else 'Mask'}, seed {s}")
FILES.update({
    "dinov2b_rgb_original.pt":  ("models/best_model.pt",
                                 "DINOv2-B + ArcFace, RGB, original run (warm start of the dual model)"),
    "dinov2b_mask_original.pt": ("models/mask_gray/best_model.pt",
                                 "DINOv2-B + ArcFace, Mask, original run (warm start of the dual model)"),
    "dual-branch_ft.pt":        ("models/dual_ft/best_model.pt",
                                 "Dual-branch RGB + Mask, fine-tuned (single run)"),
})
# repository-relative paths of the warm-start checkpoints after renaming
RENAMED = {"models/best_model.pt": "dinov2b_rgb_original.pt",
           "models/mask_gray/best_model.pt": "dinov2b_mask_original.pt"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def sanitize(args: dict, name: str) -> dict:
    args = dict(args)
    args["save_dir"] = "."
    for k in ("color_ckpt", "mask_ckpt"):
        if k in args:
            args[k] = RENAMED.get(args[k], Path(args[k]).name)
    args["release_name"] = name
    return args


def build(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, (src, desc) in FILES.items():
        ckpt = torch.load(ROOT / src, map_location="cpu", weights_only=False)
        ckpt["args"] = sanitize(ckpt["args"], name)
        torch.save(ckpt, out / name)
        a = ckpt["args"]
        rows.append((name, desc, a["backbone"], a.get("kind", "dual"), a["img_size"],
                     ckpt["epoch"], 100 * ckpt["val_rank1"], (out / name).stat().st_size / 1e6))
        print(f"  {name:36s} ← {src}")

    names = sorted(FILES)
    (out / "SHA256SUMS").write_text("".join(f"{sha256(out / n)}  {n}\n" for n in names))

    lines = ["| File | Model | Backbone | Input | px | Best epoch | Val Rank-1 | MB |",
             "|---|---|---|---|---:|---:|---:|---:|"]
    for n, d, bb, kind, px, ep, r1, mb in rows:
        inp = {"color": "RGB", "gray": "Mask", "dual": "RGB + Mask"}[kind]
        lines.append(f"| `{n}` | {d} | `{bb}` | {inp} | {px} | {ep} | {r1:.1f} | {mb:.0f} |")
    (out / "files.md").write_text("\n".join(lines) + "\n")

    card = (ROOT / "docs/zenodo/README.md").read_text()
    (out / "README.md").write_text(card.replace("<!-- FILES -->", "\n".join(lines)))
    shutil.copy(ROOT / "docs/zenodo/LICENSE.md", out / "LICENSE.md")
    (out / "files.md").unlink()
    print(f"→ {out}  ({sum(r[-1] for r in rows) / 1e3:.2f} GB)")


def verify(out: Path) -> None:
    bad = 0
    for line in (out / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        ok = sha256(out / name) == digest
        bad += not ok
        print(f"  {'ok ' if ok else 'BAD'} {name}")
    if bad:
        raise SystemExit(f"{bad} checksum mismatch(es)")
    print("checksums ok")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=str(ROOT / "release/zenodo"))
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if not a.verify:
        build(Path(a.out))
    verify(Path(a.out))
