"""
dataset.py
----------
PyTorch Dataset for belly-pattern images.

Usage:
    from data.dataset import BellyPatternDataset, build_transform

    transform = build_transform(img_size=224, augment=False)
    ds = BellyPatternDataset(split='train', kind='color', transform=transform)
"""

from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

ROOT = Path(__file__).parent.parent
EXTRACTED = ROOT / "extracted"
META = EXTRACTED / "metadata.csv"

SPLIT_MAP = {
    "2019": "train", "2020": "train", "2021": "train", "2022": "train",
    "2023": "val",
    "2024": "test",
    # 2025: excluded (single record)
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


class LetterboxResize:
    """Resize image to fit within (size × size) preserving aspect ratio,
    then zero-pad to make it exactly size × size.

    For the 112×300 belly patterns this yields an ~84×224 image
    centred on a 224×224 black canvas.
    """

    def __init__(self, size: int = 224, fill: int = 0):
        self.size = size
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        scale = self.size / max(w, h)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        img = img.resize((new_w, new_h), Image.BICUBIC)
        pad_w = self.size - new_w
        pad_h = self.size - new_h
        padding = (pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2)
        return ImageOps.expand(img, padding, fill=self.fill)


def build_transform(img_size: int = 224, augment: bool = False) -> transforms.Compose:
    """Standard inference transform; set augment=True for training.

    Training augmentations are designed for fine-grained belly-pattern re-ID:
      - geometric: flip, affine (shift/shear/scale), perspective, rotation
      - photometric: strong colour jitter, Gaussian blur
      - occlusion: random erasing (forces the model to use the whole pattern)
    """
    steps = [LetterboxResize(img_size)]
    if augment:
        steps += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(
                degrees=15,
                translate=(0.05, 0.05),
                scale=(0.9, 1.1),
                shear=5,
            ),
            transforms.RandomPerspective(distortion_scale=0.15, p=0.3),
            transforms.ColorJitter(
                brightness=0.4, contrast=0.4, saturation=0.3, hue=0.05,
            ),
            transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0)),
        ]
    steps += [
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    if augment:
        steps.append(transforms.RandomErasing(p=0.3, scale=(0.02, 0.15)))
    return transforms.Compose(steps)


class BellyPatternDataset(Dataset):
    """
    Loads belly-pattern (grayscale or color) images for one split.

    Args:
        split:     'train' | 'val' | 'test' | None (all records)
        kind:      'color' (color_patterns/) or 'gray' (patterns/)
        meta_path: path to metadata.csv
        transform: torchvision transform pipeline
    """

    def __init__(
        self,
        split: str | None = None,
        kind: str = "color",
        meta_path: Path = META,
        transform=None,
    ):
        df = pd.read_csv(meta_path)
        df["year"] = df["year"].astype(str)
        df["split"] = df["year"].map(SPLIT_MAP)
        df = df[df["split"].notna()].copy()  # drop 2025

        if split is not None:
            df = df[df["split"] == split].reset_index(drop=True)

        path_col = "color_pattern_path" if kind == "color" else "pattern_path"
        has_col  = "has_color_pattern"  if kind == "color" else "has_pattern"
        df = df[df[has_col] == True].reset_index(drop=True)

        self.df = df
        self.path_col = path_col
        self.transform = transform

        # Consistent integer labels across splits
        all_ids = sorted(df["individual_id"].unique())
        self.id2label = {uid: i for i, uid in enumerate(all_ids)}

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = EXTRACTED / row[self.path_col]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = self.id2label[row["individual_id"]]
        return img, label, int(row["individual_id"]), int(row["element_id"])