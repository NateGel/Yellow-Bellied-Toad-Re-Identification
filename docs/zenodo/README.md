# Yellow-bellied toad re-identification: fine-tuned model checkpoints

Trained checkpoints for individual re-identification of yellow-bellied toads
(*Bombina variegata*) from belly-pattern photographs, comparing RGB belly crops
with binary belly-pattern masks of the same captures. Code, training recipe,
evaluation protocol, result tables and archived embeddings:
https://github.com/NateGel/HSP_Gelbbauchunke

## Files

<!-- FILES -->

`SHA256SUMS` lists the checksums (`sha256sum -c SHA256SUMS`). Best epoch and
validation Rank-1 are the values stored in each checkpoint (checkpoint selection on the
2023 validation queries).

- **Seeds 0, 1, 2:** the runs behind the reported means ± SD (DINOv2-B and
  MegaDescriptor-L-384, RGB and mask, identical recipe).
- **`*_original.pt`:** the first DINOv2-B runs. They are the warm start of the dual
  model and are kept so that `dual-branch_ft.pt` can be traced back.
- **`dual-branch_ft.pt`:** RGB and mask branches with a fusion head; takes both
  representations of a capture as input.

## Test results (2024 queries, gallery = 2019–2022, no TTA, %)

| Model | Rank-1 | Rank-5 | Rank-10 | mAP | EER |
|---|---:|---:|---:|---:|---:|
| DINOv2-B + ArcFace, RGB (mean of 3 seeds) | 65.8 | 77.0 | 79.6 | 83.1 | 25.5 |
| DINOv2-B + ArcFace, Mask (mean of 3 seeds) | 84.2 | 91.7 | 92.9 | 92.5 | 14.0 |
| Dual-branch RGB + Mask, fine-tuned | 83.0 | 86.2 | 87.2 | 94.0 | 17.4 |
| MegaDescriptor-L-384 + ArcFace, RGB (mean of 3 seeds) | 47.0 | 59.2 | 63.5 | 74.2 | 30.3 |
| MegaDescriptor-L-384 + ArcFace, Mask (mean of 3 seeds) | 65.2 | 74.1 | 77.5 | 84.4 | 27.2 |

Per-seed values, standard deviations and bootstrap confidence intervals are in
`results/` of the repository.

## Checkpoint format

A PyTorch dict with `model_state` (backbone + projection head), `loss_fn_state`
(ArcFace class weights of the 916 training individuals), `epoch` (1-based, counted over warm-up and fine-tuning),
`phase`, `val_rank1`, `val_eer` and `args` (all training arguments, including the
input preprocessing: `img_size`, `resize`, `norm_mean`, `norm_std`; the
`*_original.pt` files predate these keys and use the DINOv2 default of 518 px
letterbox with ImageNet normalisation). Only the
machine-specific `save_dir` (and the dual model's warm-start paths) were rewritten
for this release; weights are unchanged.

## Usage

```bash
git clone https://github.com/NateGel/HSP_Gelbbauchunke && cd HSP_Gelbbauchunke
pip install -r requirements.txt
# images: see "Data" in the repository README (not part of this record)

# embeddings → embeddings/{split}_{kind}_{tag}_*.npy; preprocessing is read from the checkpoint
python -m scripts.extract_embeddings --checkpoint dinov2b_mask_seed0.pt --kind gray
python -m scripts.extract_embeddings --checkpoint megadescriptor-l384_rgb_seed0.pt --kind color
python -m scripts.extract_dual --checkpoint dual-branch_ft.pt
```

Use `--kind gray` for the mask models and `--kind color` for the RGB models. The
MegaDescriptor models download the base architecture definition from Hugging Face
(`BVRA/MegaDescriptor-L-384`) on first use.

Tested with Python 3.12, PyTorch 2.15, timm 1.0.31, pytorch-metric-learning 2.9.
On the reference machine, the seed checkpoints reproduce the archived embeddings in
`results/embeddings/` of the repository bit-identically.

## Training data

The images (BioMap database, captures 2019–2024) are not part of this record.

## Licence

See `LICENSE.md`. The MegaDescriptor-based checkpoints are derived from weights
released under CC BY-NC 4.0 and are therefore non-commercial; the DINOv2-based
checkpoints build on weights released under Apache 2.0.
