#!/usr/bin/env bash
#
# run_seeds.sh — multi-seed runs + bootstrap CIs (paper revision).
# ----------------------------------------------------------------
# Trains every model of the benchmark with several seeds, using the identical
# ArcFace recipe (the one that produced models/best_model.pt and
# models/mask_gray/best_model.pt), extracts no-TTA embeddings, and finally
# reports mean ± SD over seeds with paired cluster-bootstrap 95 % CIs
# (scripts/bootstrap_eval.py).
#
#   dinov2b  : DINOv2-B/14,        518² letterbox, ImageNet norm
#   md_l384  : MegaDescriptor-L,   384² stretch,   norm 0.5   (model card)
#   × kind   : color (RGB) and gray (binary mask)
#
# Order: seed by seed (all four models per seed), so partial results are
# usable early; the bootstrap table is refreshed after every seed. Finished
# runs are skipped (FORCE_TRAIN=1 retrains).
#
# Prerequisites (gitignored): extracted/ + metadata.csv; for the frozen
# MegaDescriptor rows embeddings/*_megadescriptor_l384_* (run_megadescriptor.sh).
#
# Usage:
#   bash scripts/run_seeds.sh                          # seeds 0 1 2, all models
#   SEEDS="0" BACKBONES="md_l384" bash scripts/run_seeds.sh
#   PYTHON=.venv/bin/python NUM_WORKERS=16 bash scripts/run_seeds.sh
#   EXTRA_ARGS="--warmup-epochs 1 --finetune-epochs 1" bash scripts/run_seeds.sh   # smoke test
#
# Outputs:
#   models/seeds/{dinov2b,md_l384}_{color,gray}_s{seed}/best_model.pt
#   embeddings/{split}_{color,gray}_{dinov2b,md_l384}_s{seed}_*.npy
#   embeddings/bootstrap_{val,test}.csv, embeddings/bootstrap_{val,test}_diffs.csv
#   embeddings/logs/*.log
#
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python}"
SEEDS="${SEEDS:-0 1 2}"
BACKBONES="${BACKBONES:-dinov2b md_l384}"
KINDS="${KINDS:-color gray}"
NUM_WORKERS="${NUM_WORKERS:-12}"
N_BOOT="${N_BOOT:-2000}"
LOG_DIR="embeddings/logs"
mkdir -p "$LOG_DIR" models/seeds

# Identical recipe for every backbone (see models/best_model.pt args).
RECIPE=(--embed-dim 512 --warmup-epochs 5 --finetune-epochs 40 --unfreeze-blocks 6
        --lr 3e-4 --backbone-lr-factor 0.1 --weight-decay 1e-4
        --arcface-margin 0.5 --arcface-scale 64.0
        --batch-size 64 --samples-per-class 4 --eval-batch-size 64)

bb_arg() {  # short name -> train.py --backbone
  case "$1" in
    dinov2b) echo dinov2_b ;;
    md_l384) echo megadescriptor_l ;;
    *) echo "unknown backbone $1" >&2; exit 1 ;;
  esac
}

bootstrap() {
  for q in val test; do
    "$PYTHON" -m scripts.bootstrap_eval --query "$q" --n-boot "$N_BOOT" --seeds $SEEDS \
      2>&1 | tee "$LOG_DIR/bootstrap_${q}.log"
  done
}

for SEED in $SEEDS; do
  for BB in $BACKBONES; do
    for KIND in $KINDS; do
      RUN="${BB}_${KIND}_s${SEED}"
      DIR="models/seeds/$RUN"
      TAG="${BB}_s${SEED}"
      echo "################ $RUN  ($(date '+%F %T')) ################"

      if [[ -f "$DIR/last_model.pt" && "${FORCE_TRAIN:-0}" != "1" ]]; then
        echo "==> $DIR finished; skipping training."
      else
        "$PYTHON" -m scripts.train --backbone "$(bb_arg "$BB")" --kind "$KIND" \
          "${RECIPE[@]}" ${EXTRA_ARGS:-} --seed "$SEED" --num-workers "$NUM_WORKERS" --save-dir "$DIR" \
          2>&1 | tee "$LOG_DIR/train_${RUN}.log"
      fi

      if [[ -f "embeddings/test_${KIND}_${TAG}_element_ids.npy" && "${FORCE_TRAIN:-0}" != "1" ]]; then
        echo "==> embeddings for $RUN exist; skipping extraction."
      else
        # preprocessing (img size, resize, norm) is read from the checkpoint
        "$PYTHON" -m scripts.extract_embeddings --checkpoint "$DIR/best_model.pt" \
          --kind "$KIND" --tag "$TAG" --num-workers "$NUM_WORKERS" --batch-size 64 \
          --splits train val test 2>&1 | tee "$LOG_DIR/extract_${RUN}.log"
      fi
    done
  done
  echo "==> bootstrap after seed $SEED"
  bootstrap
done

echo "DONE ($(date '+%F %T')). Tables: embeddings/bootstrap_{val,test}.csv"
