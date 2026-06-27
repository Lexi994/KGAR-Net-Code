from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets, transforms


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def build_transforms(image_size: int, train: bool):
    if train:
        return transforms.Compose(
            [
                transforms.Resize((image_size + 32, image_size + 32)),
                transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )


def make_imagefolder(path: str | Path, image_size: int, train: bool):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"ImageFolder path does not exist: {path}")
    return datasets.ImageFolder(path, transform=build_transforms(image_size, train=train))


class MultiLabelCSVDataset(Dataset):
    """CSV dataset for Plant Pathology style multi-label classification."""

    def __init__(
        self,
        csv_path: str | Path,
        image_root: str | Path,
        label_cols: Iterable[str] | None = None,
        image_col: str | None = None,
        transform=None,
    ):
        self.csv_path = Path(csv_path)
        self.image_root = Path(image_root)
        self.transform = transform

        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV file does not exist: {self.csv_path}")
        if not self.image_root.exists():
            raise FileNotFoundError(f"Image root does not exist: {self.image_root}")

        self.df = pd.read_csv(self.csv_path)
        self.image_col = image_col or self._infer_image_col(self.df.columns)
        if self.image_col is None:
            raise ValueError("Could not infer image column. Pass --image-col explicitly.")

        if label_cols is None:
            label_cols = [
                c
                for c in self.df.columns
                if c != self.image_col and pd.api.types.is_numeric_dtype(self.df[c])
            ]
        self.label_cols = list(label_cols)
        if not self.label_cols:
            raise ValueError("No label columns were found.")

    @staticmethod
    def _infer_image_col(columns):
        candidates = ["image", "image_id", "image_path", "filename", "file", "path"]
        for col in candidates:
            if col in columns:
                return col
        return None

    def __len__(self):
        return len(self.df)

    def _resolve_path(self, value: str):
        value = str(value)
        path = Path(value)
        if path.is_absolute() and path.exists():
            return path

        candidates = [self.image_root / value]
        if Path(value).suffix.lower() not in IMAGE_EXTENSIONS:
            candidates.extend(self.image_root / f"{value}{ext}" for ext in [".jpg", ".png", ".jpeg"])

        for candidate in candidates:
            if candidate.exists():
                return candidate
        return candidates[0]

    def __getitem__(self, index: int):
        row = self.df.iloc[index]
        image_path = self._resolve_path(row[self.image_col])
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        labels = torch.tensor(row[self.label_cols].astype("float32").values, dtype=torch.float32)
        return image, labels


def make_multilabel_csv(
    csv_path: str | Path,
    image_root: str | Path,
    label_cols: Iterable[str] | None,
    image_col: str | None,
    image_size: int,
    train: bool,
):
    return MultiLabelCSVDataset(
        csv_path=csv_path,
        image_root=image_root,
        label_cols=label_cols,
        image_col=image_col,
        transform=build_transforms(image_size, train=train),
    )

