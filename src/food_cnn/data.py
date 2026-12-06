"""Finding, splitting and loading the images.

The dataset is a folder per class. Every image is converted to RGB and resized to a square
of `task.image_size` pixels with bilinear interpolation (no cropping, as in the thesis),
then kept in memory as uint8. The split is 80/20 and stratified: each class contributes the
same share of its images to the validation set.
"""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .config import CACHE_DIR, DATA_DIR, Task

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}


def find_images(root: Path | str, classes: tuple[str, ...] | list[str]) -> tuple[list[Path], np.ndarray]:
    """All image files of the given class folders, sorted, with integer labels
    (the position of the class in `classes`)."""
    root = Path(root)
    paths: list[Path] = []
    labels: list[int] = []
    for label, name in enumerate(classes):
        folder = root / name
        if not folder.is_dir():
            raise FileNotFoundError(
                f"{folder} not found. Download the data first: python -m food_cnn.download")
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        paths += files
        labels += [label] * len(files)
    return paths, np.array(labels, dtype=np.int64)


def subsample_per_class(labels: np.ndarray, max_per_class: int | None, seed: int) -> np.ndarray:
    """Indices of at most `max_per_class` randomly chosen images of every class."""
    if max_per_class is None:
        return np.arange(len(labels))
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        keep.append(rng.permutation(idx)[:max_per_class])
    return np.sort(np.concatenate(keep))


def stratified_split(labels: np.ndarray, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Train and validation indices. Every class sends round(n_c * val_fraction) of its n_c
    images to validation, chosen at random with `seed`."""
    rng = np.random.default_rng(seed)
    train, val = [], []
    for c in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == c))
        n_val = int(round(len(idx) * val_fraction))
        val.append(idx[:n_val])
        train.append(idx[n_val:])
    return np.sort(np.concatenate(train)), np.sort(np.concatenate(val))


def load_image(path: Path | str, size: int) -> np.ndarray:
    """One image as a (size, size, 3) uint8 RGB array."""
    with Image.open(path) as img:
        img = img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(img, dtype=np.uint8)


def load_images(paths: list[Path], size: int, workers: int = 8) -> np.ndarray:
    """All images as an (N, size, size, 3) uint8 array."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        arrays = list(pool.map(lambda p: load_image(p, size), paths))
    if not arrays:
        return np.zeros((0, size, size, 3), dtype=np.uint8)
    return np.stack(arrays)


@dataclass
class Split:
    """Images and labels of one task, already split."""

    x_train: np.ndarray   # (N, H, W, 3) uint8
    y_train: np.ndarray   # (N,) int64
    x_val: np.ndarray
    y_val: np.ndarray
    classes: tuple[str, ...]

    def counts(self) -> dict[str, tuple[int, int]]:
        """Images per class: (train, validation)."""
        return {name: (int((self.y_train == i).sum()), int((self.y_val == i).sum()))
                for i, name in enumerate(self.classes)}


def load_split(task: Task, data_dir: Path | str = DATA_DIR, max_per_class: int | None = None,
               cache: bool = True) -> Split:
    """Find, resize and split the images of `task`. With `cache`, the resized arrays are
    saved in data/processed/ so the next run skips decoding the JPEGs."""
    paths, labels = find_images(data_dir, task.classes)
    keep = subsample_per_class(labels, max_per_class, task.seed)
    paths = [paths[i] for i in keep]
    labels = labels[keep]

    key = hashlib.sha1("|".join(str(p) for p in paths).encode()).hexdigest()[:12]
    cache_file = CACHE_DIR / f"{task.name}_{task.image_size}px_{key}.npz"
    if cache and cache_file.exists():
        with np.load(cache_file) as f:
            images = f["images"]
    else:
        images = load_images(paths, task.image_size)
        if cache:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache_file, images=images)

    tr, va = stratified_split(labels, task.val_fraction, task.seed)
    return Split(images[tr], labels[tr], images[va], labels[va], task.classes)


def to_tensor(images: np.ndarray) -> torch.Tensor:
    """(N, H, W, 3) uint8 -> (N, 3, H, W) float32 in [0, 1]."""
    return torch.from_numpy(images).permute(0, 3, 1, 2).float().div_(255.0)


class ImageArrayDataset(Dataset):
    """Serves (image, label) pairs from a uint8 array. Images come out as float tensors
    (3, H, W) in [0, 1]; `augment`, if given, is applied to each image tensor."""

    def __init__(self, images: np.ndarray, labels: np.ndarray,
                 augment: Callable[[torch.Tensor], torch.Tensor] | None = None):
        self.images = images
        self.labels = torch.as_tensor(labels)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        x = torch.from_numpy(self.images[i]).permute(2, 0, 1).float().div_(255.0)
        if self.augment is not None:
            x = self.augment(x)
        return x, self.labels[i]


def augmentation():
    """Random flips, rotations, shifts, zoom and shear, applied to training images only.

    Not used in the thesis experiments; available with `--augment` as a remedy for the
    overfitting the thesis observed.
    """
    from torchvision.transforms import v2

    return v2.Compose([
        v2.RandomHorizontalFlip(),
        v2.RandomAffine(degrees=20, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=10),
    ])
