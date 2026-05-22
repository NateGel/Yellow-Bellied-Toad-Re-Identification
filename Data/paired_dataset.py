"""
paired_dataset.py
-----------------
Dataset that returns the COLOR and MASK (gray) image of the *same* capture,
aligned by element_id, for the dual-branch model.

Augmentation is **synchronised**: the same random geometric transform (flip,
affine) is applied to both images so the two views stay aligned; photometric
jitter is applied to the color image only (a binary mask has no colour).
"""

import random
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
import torchvision.transforms.functional as TF
from torchvision import transforms

from Data.dataset import (
    EXTRACTED, META, SPLIT_MAP, LetterboxResize,
    IMAGENET_MEAN, IMAGENET_STD,
)


class PairedTransform:
    """Letterbox both images; optionally apply synchronised geometric aug and
    color-only photometric jitter; then ToTensor + Normalize both."""

    def __init__(self, img_size: int = 518, augment: bool = False):
        self.letterbox = LetterboxResize(img_size)
        self.augment = augment
        self.jitter = transforms.ColorJitter(brightness=0.15, contrast=0.15)
        self.norm = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    def __call__(self, color: Image.Image, mask: Image.Image):
        color = self.letterbox(color)
        mask = self.letterbox(mask)

        if self.augment:
            # Shared horizontal flip
            if random.random() < 0.5:
                color, mask = TF.hflip(color), TF.hflip(mask)
            # Shared affine (mirrors build_transform: deg=5, translate=2%, scale 0.95–1.05)
            angle, translations, scale, shear = transforms.RandomAffine.get_params(
                degrees=(-5, 5),
                translate=(0.02, 0.02),
                scale_ranges=(0.95, 1.05),
                shears=None,
                img_size=color.size,
            )
            color = TF.affine(color, angle, translations, scale, shear)
            mask = TF.affine(mask, angle, translations, scale, shear)
            # Photometric jitter: color only
            color = self.jitter(color)

        color_t = self.norm(TF.to_tensor(color))
        mask_t = self.norm(TF.to_tensor(mask))
        return color_t, mask_t


class PairedBellyDataset(Dataset):
    """Captures that have BOTH a color and a mask image, for one split.

    Returns: (color_tensor, mask_tensor, label, individual_id, element_id)
    Labels (id2label) are built from the individuals present in this split,
    matching BellyPatternDataset so ArcFace num_classes is consistent.
    """

    def __init__(self, split: str, img_size: int = 518,
                 augment: bool = False, return_raw: bool = False,
                 meta_path: Path = META):
        df = pd.read_csv(meta_path)
        df["year"] = df["year"].astype(str)
        df["split"] = df["year"].map(SPLIT_MAP)
        df = df[df["split"].notna()].copy()
        if split is not None:
            df = df[df["split"] == split]
        # Require both modalities present.
        df = df[(df["has_pattern"] == True) & (df["has_color_pattern"] == True)]
        self.df = df.reset_index(drop=True)

        all_ids = sorted(self.df["individual_id"].unique())
        self.id2label = {uid: i for i, uid in enumerate(all_ids)}
        self.return_raw = return_raw
        self.transform = None if return_raw else PairedTransform(img_size=img_size, augment=augment)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        color = Image.open(EXTRACTED / row["color_pattern_path"]).convert("RGB")
        mask = Image.open(EXTRACTED / row["pattern_path"]).convert("RGB")
        label = self.id2label[row["individual_id"]]
        ids = (label, int(row["individual_id"]), int(row["element_id"]))
        if self.return_raw:
            return color, mask, *ids          # raw PIL images for TTA
        color_t, mask_t = self.transform(color, mask)
        return color_t, mask_t, *ids


def get_paired_loader(
    split: str,
    img_size: int = 518,
    batch_size: int = 32,
    num_workers: int = 4,
    augment: bool = False,
    sampler: Sampler | None = None,
) -> DataLoader:
    ds = PairedBellyDataset(split=split, img_size=img_size,
                            augment=(augment and split == "train"))
    shuffle = (split == "train" and augment) if sampler is None else False
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, sampler=sampler,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
