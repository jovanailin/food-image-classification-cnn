"""Settings of the two classification tasks.

Both tasks use the Kaggle "Food Image Classification Dataset". The binary task separates
sushi from cheesecake, the multiclass task ten food categories. Image size, number of
epochs, batch size, split fraction and seed follow the experiments in the thesis.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DATASET_SLUG = "harishkumardatalab/food-image-classification-dataset"
DATASET_URL = f"https://www.kaggle.com/api/v1/datasets/download/{DATASET_SLUG}"
DATASET_PAGE = f"https://www.kaggle.com/datasets/{DATASET_SLUG}"

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "raw" / "food"
CACHE_DIR = REPO_ROOT / "data" / "processed"
RUNS_DIR = REPO_ROOT / "reports" / "runs"
FIGURES_DIR = REPO_ROOT / "reports" / "figures"

# Folder names exactly as they appear in the dataset. The order fixes the integer labels.
MULTICLASS_CLASSES = (
    "Hot Dog", "Sandwich", "Donut", "Fries", "ice_cream",
    "cheesecake", "sushi", "burger", "pizza", "samosa",
)
# sushi = 0, cheesecake = 1, so cheesecake is the positive class.
BINARY_CLASSES = ("sushi", "cheesecake")


def display_name(folder: str) -> str:
    """'ice_cream' -> 'ice cream', 'Hot Dog' -> 'hot dog'."""
    return folder.replace("_", " ").lower()


@dataclass(frozen=True)
class Task:
    name: str
    classes: tuple[str, ...]
    image_size: int
    epochs: int
    batch_size: int = 32
    val_fraction: float = 0.2
    seed: int = 123

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def is_binary(self) -> bool:
        return self.num_classes == 2

    @property
    def labels(self) -> list[str]:
        return [display_name(c) for c in self.classes]


TASKS = {
    "binary": Task("binary", BINARY_CLASSES, image_size=224, epochs=10),
    "multiclass": Task("multiclass", MULTICLASS_CLASSES, image_size=128, epochs=20),
}
