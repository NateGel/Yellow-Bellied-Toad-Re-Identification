#!/usr/bin/env bash
#
# run_all.sh — overnight master run for the structure-mask-fusion paper.
# ---------------------------------------------------------------------
# Produces every model + every embedding + the final comparison tables, in one
# consistent sweep. Safe to leave running: training steps skip if their
# checkpoint already exists (set FORCE_TRAIN=1 to retrain everything).
#
# Models compared:
#   color-only    models/best_model.pt            (step 0, pre-existing)
#   mask-only     models/mask_gray/best_model.pt  (step 1)
#   dual-branch   models/dual/best_model.pt       (step 2, frozen fusion head)
#   dual-ft       models/dual_ft/best_model.pt    (step 2, adaptive: branches fine-tuned)
#
# For each model we extract BOTH no-TTA and TTA embeddings, then build two
# comparison tables (no-TTA = clean architecture comparison; TTA = best-of-each,
# fair to the color baseline since TTA helps it most).
#
# Prerequisites (gitignored): models/best_model.pt, extracted/ with metadata.csv.
# An env with torch+cuda, faiss, timm, pytorch-metric-learning must be active.
#
# Usage:
#   bash scripts/run_all.sh
#   FORCE_TRAIN=1 NUM_WORKERS=16 bash scripts/run_all.sh
#
set -euo pipefail
cd "$(dirname "$0")/.."

export NUM_WORKERS="${NUM_WORKERS:-8}"
export BATCH_SIZE="${BATCH_SIZE:-32}"
export IMG_SIZE="${IMG_SIZE:-518}"
FT_EPOCHS="${FINETUNE_EPOCHS:-10}"     # adaptive (stage-2) fine-tune epochs
FT_BLOCKS="${UNFREEZE_BLOCKS:-4}"      # ViT blocks unfrozen per branch in stage 2
export FORCE_TRAIN="${FORCE_TRAIN:-0}"

echo "############################################################"
echo "# 1/5  Step 1 — mask-only model + no-TTA color/mask embeds  #"
echo "############################################################"
bash scripts/run_step1_mask.sh

echo "############################################################"
echo "# 2/5  TTA embeddings for color and mask                    #"
echo "############################################################"
python -m scripts.extract_embeddings --checkpoint models/best_model.pt \
  --kind color --tag color_tta --tta --img-size "$IMG_SIZE" \
  --num-workers "$NUM_WORKERS" --splits train val test
python -m scripts.extract_embeddings --checkpoint models/mask_gray/best_model.pt \
  --kind gray --tag mask_tta --tta --img-size "$IMG_SIZE" \
  --num-workers "$NUM_WORKERS" --splits train val test

echo "############################################################"
echo "# 3/5  Step 2a — dual-branch (frozen fusion head)           #"
echo "############################################################"
DUAL_DIR=models/dual TAG=dual_model bash scripts/run_step2_dual.sh
python -m scripts.extract_dual --checkpoint models/dual/best_model.pt \
  --tag dual_model_tta --tta --img-size "$IMG_SIZE" \
  --num-workers "$NUM_WORKERS" --splits train val test

echo "############################################################"
echo "# 4/5  Step 2b — dual-branch ADAPTIVE (branches fine-tuned) #"
echo "############################################################"
DUAL_DIR=models/dual_ft TAG=dual_ft \
  FINETUNE_EPOCHS="$FT_EPOCHS" UNFREEZE_BLOCKS="$FT_BLOCKS" \
  bash scripts/run_step2_dual.sh
python -m scripts.extract_dual --checkpoint models/dual_ft/best_model.pt \
  --tag dual_ft_tta --tta --img-size "$IMG_SIZE" \
  --num-workers "$NUM_WORKERS" --splits train val test

echo "############################################################"
echo "# 5/5  Final comparison tables (val + test)                 #"
echo "############################################################"
echo "=== NO-TTA (clean architecture comparison) ==="
python -m scripts.compare_models --query val \
  --extra "dual-ft:dual:dual_ft" --csv embeddings/comparison_val_notta.csv
python -m scripts.compare_models --query test \
  --extra "dual-ft:dual:dual_ft" --csv embeddings/comparison_test_notta.csv

echo "=== TTA (best-of-each, fair to color baseline) ==="
python -m scripts.compare_models --query val \
  --color-tag color_tta --mask-tag mask_tta --dual-tag dual_model_tta \
  --extra "dual-ft:dual:dual_ft_tta" --csv embeddings/comparison_val_tta.csv
python -m scripts.compare_models --query test \
  --color-tag color_tta --mask-tag mask_tta --dual-tag dual_model_tta \
  --extra "dual-ft:dual:dual_ft_tta" --csv embeddings/comparison_test_tta.csv

echo
echo "DONE. Tables saved to embeddings/comparison_*.csv"
echo "Models: models/best_model.pt (color), models/mask_gray (mask),"
echo "        models/dual (frozen fusion), models/dual_ft (adaptive)."
