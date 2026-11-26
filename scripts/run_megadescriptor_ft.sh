#!/usr/bin/env bash
#
# run_megadescriptor_ft.sh — Reviewer 2 / Major Comment 3, fine-tuned variant.
# --------------------------------------------------------------------------
# Fine-tunes MegaDescriptor-L-384 (Swin-L) with the *identical* ArcFace recipe
# used for DINOv2-B (color: models/best_model.pt, mask: models/mask_gray/,
# see run_step1_mask.sh), once on RGB and once on binary masks, then evaluates
# frozen vs. fine-tuned MegaDescriptor next to DINOv2+ArcFace on the paper
# protocol (same gallery, aligned query set, no TTA).
#
# Identical to the DINOv2 recipe:
#   projection head (Linear→BN→ReLU→Linear→BN, 512-d, L2), ArcFace m=0.5 s=64,
#   PK sampling K=4, batch 64, 5 warm-up epochs (backbone frozen) + 40 fine-tune
#   epochs with the last 6 transformer blocks unfrozen, AdamW lr 3e-4,
#   backbone LR ×0.1, wd 1e-4, cosine annealing, same augmentations,
#   best checkpoint by val Rank-1.
# Backbone-specific (as in the frozen benchmark / model card):
#   input 384×384 via Resize((384,384)) (Swin needs a fixed size),
#   Normalize(mean=0.5, std=0.5), drop_path_rate=0 (DINOv2 has none either).
#   6 of 24 Swin blocks = last 4 of stage 3 + stage-4 PatchMerging + 2 stage-4
#   blocks ≈ 85 M trainable backbone params (DINOv2-B, 6 of 12: ≈ 43 M).
#
# Prerequisites (gitignored): extracted/ with metadata.csv; HF weights download
# on first use (or pre-populated cache + HF_HUB_OFFLINE=1). For the DINOv2
# reference rows: embeddings/{split}_{color,gray}_best_model_*.npy.
#
# Usage:
#   bash scripts/run_megadescriptor_ft.sh
#   FORCE_TRAIN=1 NUM_WORKERS=16 bash scripts/run_megadescriptor_ft.sh
#   KINDS=gray bash scripts/run_megadescriptor_ft.sh          # only the mask model
#   BACKBONE=megadescriptor_b bash scripts/run_megadescriptor_ft.sh   # fallback Swin-B-224
#
# Outputs:
#   models/md_l384_{color,gray}/{best,last}_model.pt
#   embeddings/{split}_{color,gray}_megadescriptor_l384_ft_*.npy
#   embeddings/comparison_megadescriptor_l384_{val,test}.csv  (frozen + fine-tuned rows)
#   embeddings/megadescriptor_l384_ft_{color,gray}_train.log
#
set -euo pipefail
cd "$(dirname "$0")/.."

BACKBONE="${BACKBONE:-megadescriptor_l}"
NUM_WORKERS="${NUM_WORKERS:-8}"
BATCH_SIZE="${BATCH_SIZE:-64}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"
KINDS="${KINDS:-color gray}"

case "$BACKBONE" in
  megadescriptor_l) MODEL_ID="BVRA/MegaDescriptor-L-384"; IMG_SIZE=384; TAG_BASE="megadescriptor_l384"; DIR_BASE="models/md_l384" ;;
  megadescriptor_b) MODEL_ID="BVRA/MegaDescriptor-B-224"; IMG_SIZE=224; TAG_BASE="megadescriptor_b224"; DIR_BASE="models/md_b224" ;;
  *) echo "ERROR: unknown BACKBONE=$BACKBONE"; exit 1 ;;
esac
FT_TAG="${TAG_BASE}_ft"

mkdir -p embeddings

for KIND in $KINDS; do
  SAVE_DIR="${DIR_BASE}_${KIND}"

  # ── 1. Train (same recipe as DINOv2-B best_model / mask_gray) ──────────────
  if [[ -f "$SAVE_DIR/best_model.pt" && "${FORCE_TRAIN:-0}" != "1" ]]; then
    echo "==> $SAVE_DIR/best_model.pt exists; skipping training (FORCE_TRAIN=1 to override)."
  else
    echo "==> Training $BACKBONE ($KIND) -> $SAVE_DIR/"
    python -m scripts.train \
      --kind "$KIND" \
      --backbone "$BACKBONE" --embed-dim 512 \
      --warmup-epochs 5 --finetune-epochs 40 --unfreeze-blocks 6 \
      --lr 3e-4 --backbone-lr-factor 0.1 --weight-decay 1e-4 \
      --arcface-margin 0.5 --arcface-scale 64.0 \
      --img-size "$IMG_SIZE" --batch-size "$BATCH_SIZE" --samples-per-class 4 \
      --eval-batch-size "$EVAL_BATCH_SIZE" \
      --num-workers "$NUM_WORKERS" \
      --save-dir "$SAVE_DIR" \
      2>&1 | tee "embeddings/${FT_TAG}_${KIND}_train.log"
  fi

  # ── 2. No-TTA embeddings (preprocessing is read from the checkpoint) ───────
  echo "==> Extracting $KIND embeddings from $SAVE_DIR/best_model.pt"
  python -m scripts.extract_embeddings \
    --checkpoint "$SAVE_DIR/best_model.pt" --kind "$KIND" --tag "$FT_TAG" \
    --num-workers "$NUM_WORKERS" --batch-size "$EVAL_BATCH_SIZE" \
    --splits train val test
done

# ── 3. Benchmark table: DINOv2+ArcFace | MD frozen | MD+ArcFace ─────────────
have_frozen=1
for s in train val test; do for k in color gray; do
  [[ -f "embeddings/${s}_${k}_${TAG_BASE}_element_ids.npy" ]] || have_frozen=0
done; done
EXTRA=()
[[ "$have_frozen" == "1" ]] && EXTRA+=(--skip-extract)   # else: extract frozen embeddings too

python -m scripts.eval_megadescriptor \
  --model "$MODEL_ID" --img-size "$IMG_SIZE" --ft-tag "$FT_TAG" \
  --num-workers "$NUM_WORKERS" --batch-size 32 "${EXTRA[@]}" \
  2>&1 | tee "embeddings/${FT_TAG}_eval.log"
