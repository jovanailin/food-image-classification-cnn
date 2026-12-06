"""Training and prediction.

`fit` is a plain PyTorch loop that records the same four numbers per epoch as Keras'
`model.fit`: training loss and accuracy (averaged over the batches of the epoch, with
dropout active) and validation loss and accuracy (after the epoch, in inference mode).
The optimiser is Adam, the loss binary cross-entropy (binary task) or categorical
cross-entropy (multiclass task).
"""

from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class History:
    loss: list[float] = field(default_factory=list)
    accuracy: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_accuracy: list[float] = field(default_factory=list)
    seconds: list[float] = field(default_factory=list)
    setup_seconds: float = 0.0      # one-off work before the epochs (VGG16 feature extraction)

    def to_dict(self) -> dict:
        return asdict(self)


def loss_function(binary: bool) -> nn.Module:
    return nn.BCEWithLogitsLoss() if binary else nn.CrossEntropyLoss()


def _loss_and_correct(logits: torch.Tensor, y: torch.Tensor, binary: bool, criterion: nn.Module):
    if binary:
        logits = logits.squeeze(1)
        loss = criterion(logits, y.float())
        correct = ((logits > 0).long() == y).sum()
    else:
        loss = criterion(logits, y)
        correct = (logits.argmax(1) == y).sum()
    return loss, correct


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, binary: bool) -> tuple[float, float]:
    """Mean loss and accuracy over a data loader, in inference mode."""
    model.eval()
    criterion = loss_function(binary)
    total_loss, total_correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        loss, correct = _loss_and_correct(model(x), y, binary, criterion)
        total_loss += loss.item() * len(y)
        total_correct += int(correct)
        n += len(y)
    return total_loss / n, total_correct / n


def fit(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, *, epochs: int,
        lr: float, device: torch.device, binary: bool,
        log: Callable[[str], None] | None = print) -> History:
    """Train `model` with Adam for `epochs` epochs and return the per-epoch history."""
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.Adam(params, lr=lr, eps=1e-7)     # eps as in Keras
    criterion = loss_function(binary)
    history = History()

    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        model.train()
        total_loss, total_correct, n = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss, correct = _loss_and_correct(model(x), y, binary, criterion)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total_loss += loss.item() * len(y)
            total_correct += int(correct)
            n += len(y)
        val_loss, val_acc = evaluate(model, val_loader, device, binary)
        history.loss.append(total_loss / n)
        history.accuracy.append(total_correct / n)
        history.val_loss.append(val_loss)
        history.val_accuracy.append(val_acc)
        history.seconds.append(time.perf_counter() - start)
        if log:
            log(f"epoch {epoch:2d}/{epochs}  loss {history.loss[-1]:.4f}  acc {history.accuracy[-1]:.4f}"
                f"  val_loss {val_loss:.4f}  val_acc {val_acc:.4f}  ({history.seconds[-1]:.0f}s)")
    return history


@torch.no_grad()
def predict_proba(model: nn.Module, loader: DataLoader, device: torch.device,
                  binary: bool) -> tuple[np.ndarray, np.ndarray]:
    """True labels and predicted probabilities: P(class 1) per image for the binary task,
    a row of class probabilities (softmax) per image for the multiclass task."""
    model.eval().to(device)
    ys, ps = [], []
    for x, y in loader:
        logits = model(x.to(device))
        probs = torch.sigmoid(logits.squeeze(1)) if binary else torch.softmax(logits, dim=1)
        ys.append(y.numpy())
        ps.append(probs.cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)


@torch.no_grad()
def extract_features(backbone: nn.Module, loader: DataLoader, device: torch.device) -> TensorDataset:
    """Run a frozen backbone once over a loader and keep its outputs.

    Training a head on these stored features gives the same result as running the frozen
    backbone in every epoch, because the backbone has no dropout or batch statistics to
    update. It just costs one pass instead of one per epoch.
    """
    backbone.eval().to(device)
    feats, ys = [], []
    for x, y in loader:
        feats.append(backbone(x.to(device)).cpu())
        ys.append(y)
    return TensorDataset(torch.cat(feats), torch.cat(ys))


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, seed: int = 0) -> DataLoader:
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)
