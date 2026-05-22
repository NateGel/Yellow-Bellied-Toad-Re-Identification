#!/usr/bin/env bash
#
# run_step2_dual.sh
# -----------------
# Step 2 of the structure-mask-fusion experiment: train the dual-branch model
# (learned fusion of the frozen color + mask branches), then evaluate it on the
# same retrieval protocol as the single-modality models.
#
# Default is the cheap stage-1: only the fusion head trains (branches frozen,
# run under no_grad). Set FINETUNE_EPOCHS / UNFREEZE_BLOCKS to also fine-tune the
# last ViT blocks of each branch (stage 2).
#
# Prerequisites (gitignored — must exist on the server):
#   - models/best_model.pt                 (color branch, step 0)
#   - models/mask_gray/best_model.pt       (mask branch,  step 1)
#   - extracted/ with metadata.csv
#
# Usage:
#   bash scripts/run_step2_dual.sh
#   FORCE_TRAIN=1 EPOCHS=20 bash scripts/run_step2_dual.sh
#   FINETUNE_EPOCHS=10 UNFREEZE_BLOCKS=4 bash scripts/run_step2_dual.sh   # + stage 2
#
set -euo pipefail
cd "$(dirname "$0")/.."

NUM_WORKERS="${NUM_WORKERS:-8}"
BATCH_SIZE="${BATCH_SIZE:-32}"
IMG_SIZE="${IMG_SIZE:-518}"
EPOCHS="${EPOCHS:-15}"                  # fusion-head (stage 1) epochs
FINETUNE_EPOCHS="${FINETUNE_EPOCHS:-0}" # stage-2 epochs (0 = head-only)
UNFREEZE_BLOCKS="${UNFREEZE_BLOCKS:-0}"
COLOR_CKPT="models/best_model.pt"
MASK_CKPT="models/mask_gray/best_model.pt"
DUAL_DIR="${DUAL_DIR:-models/dual}"   # override to keep stage-1 and stage-2 side by side
TAG="${TAG:-dual_model}"              # e.g. DUAL_DIR=models/dual_ft TAG=dual_ft for the adaptive run

for f in "$COLOR_CKPT" "$MASK_CKPT"; do
  [[ -f "$f" ]] || { echo "ERROR: required checkpoint $f not found."; exit 1; }
done

# ── 1. Train dual-branch ─────────────────────────────────────────────────────
if [[ -f "$DUAL_DIR/best_model.pt" && "${FORCE_TRAIN:-0}" != "1" ]]; then
  echo "==> $DUAL_DIR/best_model.pt exists; skipping training (FORCE_TRAIN=1 to override)."
else
  echo "==> Training dual-branch model -> $DUAL_DIR/"
  python -m scripts.train_dual \
    --color-ckpt "$COLOR_CKPT" --mask-ckpt "$MASK_CKPT" \
    --backbone dinov2_b --branch-dim 512 --embed-dim 512 --fusion-hidden 512 \
    --warmup-epochs "$EPOCHS" \
    --finetune-epochs "$FINETUNE_EPOCHS" --unfreeze-blocks "$UNFREEZE_BLOCKS" \
    --lr 3e-4 --backbone-lr-factor 0.1 --weight-decay 1e-4 \
    --arcface-margin 0.5 --arcface-scale 64.0 \
    --img-size "$IMG_SIZE" --batch-size "$BATCH_SIZE" --samples-per-class 4 \
    --num-workers "$NUM_WORKERS" \
    --save-dir "$DUAL_DIR"
fi

# ── 2. Extract fused embeddings ──────────────────────────────────────────────
echo "==> Extracting fused embeddings"
python -m scripts.extract_dual \
  --checkpoint "$DUAL_DIR/best_model.pt" --tag "$TAG" \
  --img-size "$IMG_SIZE" --num-workers "$NUM_WORKERS" --splits train val test

# ── 3. Evaluate dual-branch ──────────────────────────────────────────────────
echo "==> Dual-branch retrieval (val / test)"
python -m scripts.evaluate_retrieval --query val  --kind dual --tag "$TAG"
python -m scripts.evaluate_retrieval --query test --kind dual --tag "$TAG"

echo
echo "==> Compare against the solo models you already have:"
echo "    mask-only :  python -m scripts.evaluate_retrieval --query test --kind gray  --tag mask_tta"
echo "    color-only:  python -m scripts.evaluate_retrieval --query test --kind color --tag color_tta"
echo "    The question: does dual-branch test Rank-1 beat the solo MASK model?"
