#!/usr/bin/env bash
#
# run_megadescriptor.sh — Reviewer 2 / Major Comment 3 benchmark.
# ---------------------------------------------------------------
# Frozen MegaDescriptor-L-384 (no training!) on RGB and binary masks, evaluated
# with the paper's protocol against the no-TTA DINOv2+ArcFace embeddings.
#
# Prerequisites (gitignored): extracted/ with metadata.csv; for the reference
# rows also embeddings/{train,val,test}_{color,gray}_best_model_*.npy (written
# by run_step1_mask.sh). Internet access for the first download of the weights
# from huggingface.co (or a pre-populated HF cache, then HF_HUB_OFFLINE=1).
#
# Usage:
#   bash scripts/run_megadescriptor.sh
#   NUM_WORKERS=16 BATCH_SIZE=64 bash scripts/run_megadescriptor.sh
#   # fallback if L-384 causes problems:
#   MODEL=BVRA/MegaDescriptor-B-224 IMG_SIZE=224 bash scripts/run_megadescriptor.sh
#
# Outputs:
#   embeddings/{split}_{color,gray}_megadescriptor_l384_*.npy
#   embeddings/megadescriptor_l384_config.json   (model revision, versions, preprocessing)
#   embeddings/comparison_megadescriptor_l384_{val,test}.csv
#
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:-BVRA/MegaDescriptor-L-384}"
IMG_SIZE="${IMG_SIZE:-384}"
NUM_WORKERS="${NUM_WORKERS:-8}"
BATCH_SIZE="${BATCH_SIZE:-32}"

mkdir -p embeddings
python -m scripts.eval_megadescriptor \
  --model "$MODEL" --img-size "$IMG_SIZE" \
  --num-workers "$NUM_WORKERS" --batch-size "$BATCH_SIZE" \
  2>&1 | tee "embeddings/megadescriptor_run.log"
