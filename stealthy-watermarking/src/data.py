"""ISIC 2018 Task 3 dataset loader.

The release does NOT bundle data. The dataset is public; download it from one
of the official mirrors (see README.md). Set the environment variable
ISIC_DATA_ROOT to the directory containing the two subfolders below, or pass
the path explicitly when constructing the loaders.

Expected layout under ISIC_DATA_ROOT::

    ISIC_DATA_ROOT/
        ISIC2018_Task3_Training_Input/        # 10,015 .jpg files
        ISIC2018_Task3_Training_GroundTruth/  # 1 .csv file with the multi-class header

The split is an 80/20 stratified random split with split_seed = 42, the same
split used throughout the manuscript.
"""
from __future__ import annotations
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms

from .trigger import IMAGENET_MEAN, IMAGENET_STD


CLASS_NAMES = ['MEL', 'NV', 'BCC', 'AKIEC', 'BKL', 'DF', 'VASC']
NUM_CLASSES = 7
IMG_SIZE = 224
BATCH_SIZE = 32
SPLIT_SEED = 42


def get_data_root(explicit: str | None = None) -> Path:
    """Resolve the dataset root from (1) an explicit argument, (2) the
    ISIC_DATA_ROOT environment variable, or (3) ./data/ISIC2018 as a fallback."""
    if explicit:
        return Path(explicit)
    env = os.environ.get('ISIC_DATA_ROOT')
    if env:
        return Path(env)
    return Path('./data/ISIC2018')


class ISICDataset(Dataset):
    def __init__(self, data_root, transform=None):
        self.data_root = Path(data_root)
        self.image_dir = self.data_root / 'ISIC2018_Task3_Training_Input'
        self.label_dir = self.data_root / 'ISIC2018_Task3_Training_GroundTruth'
        self.transform = transform
        label_files = list(self.label_dir.glob('*.csv'))
        if not label_files:
            raise FileNotFoundError(
                f"No .csv label file found under {self.label_dir}. "
                f"Set ISIC_DATA_ROOT to the directory containing the two ISIC 2018 "
                f"Task 3 subfolders (see src/data.py docstring)."
            )
        self.df = pd.read_csv(label_files[0])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(self.image_dir / f"{row['image']}.jpg").convert('RGB')
        label = int(np.argmax(row[CLASS_NAMES].values.astype(float)))
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def build_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN.flatten().tolist(),
                             std=IMAGENET_STD.flatten().tolist()),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN.flatten().tolist(),
                             std=IMAGENET_STD.flatten().tolist()),
    ])
    return train_tf, val_tf


def build_val_set(data_root=None):
    """Return the val Subset only. Useful for evaluation scripts that do not
    need a train loader (verification, perceptual reconciliation)."""
    data_root = get_data_root(data_root)
    _, val_tf = build_transforms()
    ds = ISICDataset(data_root, transform=val_tf)
    val_size = int(len(ds) * 0.2)
    train_size = len(ds) - val_size
    _, val_ds = random_split(
        ds, [train_size, val_size],
        generator=torch.Generator().manual_seed(SPLIT_SEED),
    )
    val_ds.dataset = ISICDataset(data_root, transform=val_tf)
    return val_ds


def build_loaders(data_root=None, seed_for_loader_shuffle: int = 0,
                  batch_size: int = BATCH_SIZE, num_workers: int = 4):
    data_root = get_data_root(data_root)
    train_tf, val_tf = build_transforms()
    ds = ISICDataset(data_root, transform=train_tf)
    val_size = int(len(ds) * 0.2)
    train_size = len(ds) - val_size
    train_ds, val_ds = random_split(
        ds, [train_size, val_size],
        generator=torch.Generator().manual_seed(SPLIT_SEED),
    )
    val_ds.dataset = ISICDataset(data_root, transform=val_tf)
    g = torch.Generator(); g.manual_seed(seed_for_loader_shuffle)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader
