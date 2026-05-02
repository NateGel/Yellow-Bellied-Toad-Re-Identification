"""
splits.py
---------
Convenience helpers for building DataLoaders per split.
"""

import torch
from torch.utils.data import DataLoader, Sampler

from Data.dataset import BellyPatternDataset, build_transform


def get_loader(
    split: str,
    kind: str = "color",
    img_size: int = 224,
    batch_size: int = 64,
    num_workers: int = 4,
    augment: bool = False,
    sampler: Sampler | None = None,
) -> DataLoader:
    transform = build_transform(img_size=img_size, augment=(augment and split == "train"))
    dataset = BellyPatternDataset(split=split, kind=kind, transform=transform)
    # When a custom sampler is provided, shuffle must be False.
    shuffle = (split == "train" and augment) if sampler is None else False
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),  # MPS does not support pin_memory
        drop_last=False,
    )


def get_all_loaders(
    kind: str = "color",
    img_size: int = 224,
    batch_size: int = 64,
    num_workers: int = 4,
) -> dict[str, DataLoader]:
    return {
        s: get_loader(s, kind=kind, img_size=img_size,
                      batch_size=batch_size, num_workers=num_workers)
        for s in ("train", "val", "test")
    }
