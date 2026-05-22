#!/usr/bin/env bash
#
# run_step1_mask.sh
# -----------------
# Step 1 of the structure-mask-fusion experiment (branch: feature/structure-mask-fusion).
#
# Trains a MASK-ONLY (binary belly-pattern) re-ID model with the *exact* recipe
# that produced the color baseline `models/best_model.pt`, then late-fuses the
# two models and reports color-only vs mask-only vs fused retrieval metrics.
#
# The color baseline is NEVER overwritten: the mask model is written to
# models/mask_gray/ and mask embeddings are tagged identically ("best_model")
# but under kind=gray, so filenames never collide with the color ones.
#
# Prerequisites on the server:
#   - models/best_model.pt          (the existing COLOR checkpoint; gitignored)
#   - extracted/ + extracted/metadata.csv  (run `python -m Data.extract_patterns` once)
#
# Usage:
#   bash scripts/run_step1_mask.sh                # train (skips if already trained) + eval
#   FORCE_TRAIN=1 bash scripts/run_step1_mask.sh  # retrain even if checkpoint exists
#
set -euo pipefail
cd "$(dirname "$0")/.."

# ── Tunables (edit for your server) ─────────────────────────────────────────
NUM_WORKERS="${NUM_WORKERS:-8}"      # original cluster run used 16
BATCH_SIZE="${BATCH_SIZE:-64}"
IMG_SIZE="${IMG_SIZE:-518}"
MASK_DIR="models/mask_gray"
COLOR_CKPT="models/best_model.pt"
# ────────────────────────────────────────────────────────────────────────────

if [[ ! -f "$COLOR_CKPT" ]]; then
  echo "ERROR: color baseline $COLOR_CKPT not found. It is gitignored —"
  echo "       copy it onto the server (or retrain) before running this script."
  exit 1
fi

# ── 1. Train mask-only model (same recipe as best_model) ─────────────────────
if [[ -f "$MASK_DIR/best_model.pt" && "${FORCE_TRAIN:-0}" != "1" ]]; then
  echo "==> $MASK_DIR/best_model.pt exists; skipping training (FORCE_TRAIN=1 to override)."
else
  echo "==> Training mask-only model -> $MASK_DIR/"
  python -m scripts.train \
    --kind gray \
    --backbone dinov2_b --embed-dim 512 \
    --warmup-epochs 5 --finetune-epochs 40 --unfreeze-blocks 6 \
    --lr 3e-4 --backbone-lr-factor 0.1 --weight-decay 1e-4 \
    --arcface-margin 0.5 --arcface-scale 64.0 \
    --img-size "$IMG_SIZE" --batch-size "$BATCH_SIZE" --samples-per-class 4 \
    --num-workers "$NUM_WORKERS" \
    --save-dir "$MASK_DIR"
fi

# ── 2. Extract fine-tuned embeddings for BOTH models (reproducible) ──────────
echo "==> Extracting COLOR embeddings from $COLOR_CKPT"
python -m scripts.extract_embeddings \
  --checkpoint "$COLOR_CKPT" --kind color --tag best_model \
  --img-size "$IMG_SIZE" --num-workers "$NUM_WORKERS" --splits train val test

echo "==> Extracting MASK embeddings from $MASK_DIR/best_model.pt"
python -m scripts.extract_embeddings \
  --checkpoint "$MASK_DIR/best_model.pt" --kind gray --tag best_model \
  --img-size "$IMG_SIZE" --num-workers "$NUM_WORKERS" --splits train val test

# ── 3. Single-modality sanity check on the mask model ────────────────────────
echo "==> Mask-only retrieval (val / test)"
python -m scripts.evaluate_retrieval --query val  --kind gray --tag best_model
python -m scripts.evaluate_retrieval --query test --kind gray --tag best_model

# ── 4. Late-fusion comparison (color vs mask vs fused) ───────────────────────
echo "==> Late-fusion comparison (weight swept on val, applied to test)"
python -m scripts.fuse_eval --query val
python -m scripts.fuse_eval --query test

echo "==> Done. The fused-vs-best-single ΔR1 line is the step-1 verdict."
