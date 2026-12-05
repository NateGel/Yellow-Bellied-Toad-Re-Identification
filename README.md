# HSP_Gelbbauchunke — re-identification of yellow-bellied toads

Individual re-identification of yellow-bellied toads (*Bombina variegata*) from
photographs of their yellow-and-black belly patterns. A pretrained vision
backbone (DINOv2-B) is fine-tuned with ArcFace metric learning; a new capture is
matched against a gallery of known individuals by cosine similarity (FAISS).

The central comparison is the **input representation**: normalised RGB belly
crops vs. **binary belly-pattern masks** of the same captures. Masks are better
for every model tested, including the pretrained animal re-ID model
[MegaDescriptor-L-384](https://huggingface.co/BVRA/MegaDescriptor-L-384), both
frozen and fine-tuned.

## Results

Test set 2024, gallery = all captures 2019–2022, no test-time augmentation, values in %
(EER: lower is better). Trained models: mean over seeds 0, 1, 2.

| Model | Rank-1 | Rank-5 | Rank-10 | mAP | EER |
|---|---:|---:|---:|---:|---:|
| DINOv2-B + ArcFace, RGB | 65.8 | 77.0 | 79.6 | 83.1 | 25.5 |
| DINOv2-B + ArcFace, Mask | **84.2** | **91.7** | **92.9** | 92.5 | **14.0** |
| Dual-branch RGB + Mask (fine-tuned, single run) | 83.0 | 86.2 | 87.2 | **94.0** | 17.4 |
| MegaDescriptor-L-384 (frozen), RGB | 27.7 | 38.8 | 48.9 | 61.4 | 33.5 |
| MegaDescriptor-L-384 (frozen), Mask | 47.9 | 62.8 | 66.0 | 75.2 | 33.4 |
| MegaDescriptor-L-384 + ArcFace, RGB | 47.0 | 59.2 | 63.5 | 74.2 | 30.3 |
| MegaDescriptor-L-384 + ArcFace, Mask | 65.2 | 74.1 | 77.5 | 84.4 | 27.2 |

Full tables (validation + test, all rows): [`results/paper_tables.md`](results/paper_tables.md)
(LaTeX: [`paper_tables.tex`](results/paper_tables.tex)). Standard deviations over seeds, 95 %
bootstrap confidence intervals and paired differences: [`results/bootstrap_test.csv`](results/bootstrap_test.csv),
[`results/bootstrap_test_diffs.csv`](results/bootstrap_test_diffs.csv) (and `_val`). The
Mask − RGB difference is significant for Rank-1/5/10 for all three models. Figures:
[`figures/`](figures/).

## Repository layout

```
Data/
  extract_patterns.py      SQLite export → extracted/{patterns,color_patterns}/ + metadata.csv
  dataset.py               BellyPatternDataset, transforms, temporal split
  splits.py                DataLoader helpers
  paired_dataset.py        RGB + mask pairs with synchronised augmentation (dual-branch)
models/
  backbone.py              DINOv2 / MegaDescriptor backbones (timm) + per-backbone preprocessing
  model.py                 ToadReIDModel: backbone + projection head + L2 norm
  dual_branch.py           DualBranchReIDModel: RGB + mask branches + fusion head
scripts/
  train.py                 ArcFace fine-tuning (single representation)
  train_dual.py            dual-branch fusion training
  extract_embeddings.py    images → L2-normalised embeddings (optional TTA)
  extract_dual.py          dual-branch embeddings
  evaluate_retrieval.py    Rank-k, mAP, EER for one model
  fuse_eval.py             late fusion of RGB + mask embeddings; shared metric code
  compare_models.py        one table for several models on the identical query set
  eval_megadescriptor.py   frozen (and fine-tuned) MegaDescriptor benchmark
  bootstrap_eval.py        mean ± SD over seeds, paired cluster-bootstrap CIs
  make_paper_tables.py     results/paper_tables.{md,tex}
  make_paper_figures.py    figures/*.png
  run_*.sh                 end-to-end runs (see below)
results/                   result CSVs, paper tables, logs, archived embeddings (tracked)
figures/                   paper figures (tracked)
docs/                      benchmark write-up, summary reports (German), report source
notebooks/                 EDA, evaluation and model-comparison notebooks
```

Not tracked (see `.gitignore`): the SQLite database, `extracted/`, the working
`embeddings/` folder and all model checkpoints (`*.pt`).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Used for the reported results: Linux, NVIDIA RTX PRO 5000 (48 GB), Python 3.12,
PyTorch 2.15, timm 1.0.31, pytorch-metric-learning 2.9 (3.x changed the sampler
API and is not supported), faiss-cpu 1.16. Apple Silicon (MPS) also works; see
[Hardware notes](#hardware-notes).

## Data

The images come from the BioMap database and are **not included** in this
repository. Place the SQLite export `project-db_gbu-test-big.sqlite` in `Data/`
and extract the images once:

```bash
python -m Data.extract_patterns
```

This writes `extracted/color_patterns/` (RGB belly crops, 112 × 300 px),
`extracted/patterns/` (binary masks of the same captures) and
`extracted/metadata.csv`. The split is temporal and fixed in `Data/dataset.py`:

| Split | Years | Role | Images | Individuals |
|---|---|---|---:|---:|
| Train | 2019–2022 | training + gallery | 2 368 | 916 |
| Val | 2023 | queries, checkpoint selection | 369 | 243 |
| Test | 2024 | queries | 544 | 380 |

## Method

- **Backbone:** DINOv2 ViT-B/14 (`vit_base_patch14_dinov2.lvd142m`), input 518 px
  (aspect-preserving letterbox), ImageNet normalisation. Masks are fed as three
  identical channels.
- **Head:** Linear → BN → ReLU → Linear → BN → 512-d, L2-normalised.
- **Loss:** ArcFace (margin 0.5, scale 64), PK sampling with K = 4, batch 64.
- **Schedule:** 5 warm-up epochs (backbone frozen, head only), then 40 epochs with the
  last 6 transformer blocks unfrozen (backbone LR × 0.1); AdamW, LR 3e-4, weight
  decay 1e-4, cosine annealing. Best checkpoint by validation Rank-1.
- **Augmentation:** horizontal flip, mild affine (±5°, 2 % shift, scale 0.95–1.05),
  ColorJitter (brightness/contrast 0.15).
- **Dual-branch:** RGB and mask branches warm-started from the single models,
  embeddings concatenated and fused by a small head under one ArcFace loss;
  optionally the last blocks of both branches are fine-tuned (`dual-ft`).
- **MegaDescriptor-L-384** (Swin-L): input `Resize((384, 384))`, normalisation 0.5 as
  on the model card. Frozen, or fine-tuned with exactly the recipe above (6 of 24
  Swin blocks unfrozen, stochastic depth disabled).

`scripts/train.py` defaults to a small debug configuration (DINOv2-S, 256-d); the
paper recipe is given explicitly below.

## Evaluation protocol

Gallery = all train captures; queries = validation or test captures. All models are
evaluated on the identical set of captures (aligned by `element_id`).

- **Closed set** (queries whose individual is in the gallery): Rank-1/5/10 and mAP.
  mAP is computed over the top-10 retrieved images; queries without a correct match
  in the top 10 are not included, so mAP can exceed Rank-10.
- **Open set** (all queries): score = maximum cosine similarity to the gallery; FAR on
  novel and FRR on known queries over a 50-step threshold sweep; EER where FAR ≈ FRR.
- **Uncertainty:** mean ± SD over three training seeds, and 95 % confidence intervals
  from a paired cluster bootstrap (2 000 resamples of query *individuals*, stratified
  into known / novel, gallery fixed, same resamples for all models).

## Reproducing the results

**Tables and figures from the archived embeddings (no GPU needed):**

```bash
python -m scripts.make_paper_tables                                   # reads results/*.csv
python -m scripts.make_paper_figures --emb-dir results/embeddings     # checks itself against the tables

# optional: recompute the bootstrap CSVs (bootstrap_eval reads embeddings/)
mkdir -p embeddings && cp results/embeddings/*.npy embeddings/
python -m scripts.bootstrap_eval --query test && python -m scripts.bootstrap_eval --query val
```

Tables and figures read the same CSVs, so they always match.

**Full pipeline:**

```bash
# 1. single models, original runs (RGB → models/, mask → models/mask_gray/)
python -m scripts.train --backbone dinov2_b --embed-dim 512 --warmup-epochs 5 \
  --finetune-epochs 40 --unfreeze-blocks 6 --batch-size 64 --samples-per-class 4 \
  --kind color --save-dir models
bash scripts/run_step1_mask.sh          # mask model with the same recipe + late fusion

# 2. dual-branch: frozen fusion head, then adaptive variant
bash scripts/run_step2_dual.sh
DUAL_DIR=models/dual_ft TAG=dual_ft FINETUNE_EPOCHS=10 UNFREEZE_BLOCKS=4 \
  bash scripts/run_step2_dual.sh

# 3. frozen MegaDescriptor benchmark (downloads the weights from Hugging Face)
bash scripts/run_megadescriptor.sh

# 4. seeds 0–2 for DINOv2-B and MegaDescriptor-L, RGB and mask (12 trainings, ~16 h)
PYTHON=.venv/bin/python bash scripts/run_seeds.sh
cp embeddings/bootstrap_*.csv results/

# 5. tables, figures, summary report
python -m scripts.make_paper_tables
python -m scripts.make_paper_figures
bash docs/report/build.sh               # needs xelatex
```

`scripts/run_all.sh` runs steps 1–2 (plus TTA variants) in one go;
`scripts/run_megadescriptor_ft.sh` fine-tunes MegaDescriptor once without seeds.
Seeded runs are close but not bit-identical (non-deterministic GPU kernels): a second
run of `run_seeds.sh` reproduced MegaDescriptor exactly and the DINOv2-B means within
2.1 percentage points, without changing any significance result.

## Model checkpoints

All trained checkpoints are archived on Zenodo:
**[doi:10.5281/zenodo.24788657](https://doi.org/10.5281/zenodo.24788657)** (8.3 GB, 15 files).
They are too large for git (DINOv2-B ≈ 350 MB, MegaDescriptor-L ≈ 800 MB each).

| Files | Model |
|---|---|
| `dinov2b_{rgb,mask}_seed{0,1,2}.pt` | DINOv2-B + ArcFace, seeds 0–2 (reported means) |
| `megadescriptor-l384_{rgb,mask}_seed{0,1,2}.pt` | MegaDescriptor-L-384 + ArcFace, seeds 0–2 |
| `dinov2b_{rgb,mask}_original.pt` | original DINOv2-B runs (warm start of the dual model) |
| `dual-branch_ft.pt` | dual-branch RGB + mask, fine-tuned |

Each checkpoint stores its training arguments, including the input preprocessing:

```bash
sha256sum -c SHA256SUMS
python -m scripts.extract_embeddings --checkpoint dinov2b_mask_seed0.pt --kind gray
python -m scripts.extract_dual --checkpoint dual-branch_ft.pt
```

The seed checkpoints reproduce the archived embeddings in `results/embeddings/`
bit-identically. The release package is built with `python -m scripts.build_model_release`
and uploaded with `scripts/zenodo_upload.py` (model card: [`docs/zenodo/`](docs/zenodo/)).

Licences: the fine-tuned MegaDescriptor checkpoints are derived from weights under
CC BY-NC 4.0 (non-commercial); DINOv2 weights are Apache 2.0.

## Hardware notes

- **CUDA:** DINOv2-B at 518 px with batch 64 needs ≈ 31 GB GPU memory
  (MegaDescriptor-L at 384 px ≈ 15 GB); ≈ 1.5 h / 1.1 h per training on an RTX PRO 5000.
- **Apple Silicon (MPS):** `--num-workers` is forced to 0; use `--eval-batch-size 8`
  with 16 GB unified memory. The scripts set `PYTORCH_ENABLE_MPS_FALLBACK=1`
  (some ArcFace ops fall back to CPU) and `KMP_DUPLICATE_LIB_OK=TRUE` (faiss and
  PyTorch both ship `libomp`).

## Notes

- k-reciprocal re-ranking (Zhong et al., CVPR 2017) was tested and dropped: it reduced
  Rank-1, since the gallery has only ~2.6 images per individual.
- Test-time augmentation (`extract_embeddings.py --tta`: original, flip, 95 % centre
  crop) is available, but all reported numbers are without TTA.
