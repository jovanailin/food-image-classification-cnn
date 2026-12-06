"""Figures. One blue for the main series, orange for the second, grey for reference marks."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import auc, roc_curve

BLUE = "#3b6ea5"
GREY = "#9aa5b1"
ORANGE = "#c9733a"
TEXT = "#333333"
MODEL_COLOURS = {"simple": GREY, "deeper": ORANGE, "vgg16": BLUE}
MODEL_LABELS = {"simple": "Model 1: simple CNN", "deeper": "Model 2: deeper CNN",
                "vgg16": "Model 3: VGG16 transfer"}
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", BLUE])
DIVERGING = LinearSegmentedColormap.from_list("orange_blue", [ORANGE, "#f2f2f2", BLUE])


def percent(x: float, decimals: int = 1) -> str:
    """Format a fraction as a percentage, rounding half up: 261 / 400 = 65.25% gives 65.3%.
    (Python's own formatting rounds the binary float, which turns 0.6525 into 65.2%.)"""
    scale = 10 ** (decimals + 2)
    return f"{np.floor(scale * x + 0.5 + 1e-9) / 10 ** decimals:.{decimals}f}%"


def style(ax: plt.Axes) -> plt.Axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT)
    return ax


def plot_history(history: dict, title: str | None = None, axes=None):
    """Accuracy and loss per epoch, training in blue and validation in orange."""
    if axes is None:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    epochs = np.arange(1, len(history["loss"]) + 1)
    for ax, key, name in ((axes[0], "accuracy", "Accuracy"), (axes[1], "loss", "Loss")):
        ax.plot(epochs, history[key], color=BLUE, lw=2, marker="o", ms=4, label="training")
        ax.plot(epochs, history[f"val_{key}"], color=ORANGE, lw=2, marker="o", ms=4, label="validation")
        ax.set(xlabel="Epoch", ylabel=name)
        ax.set_xticks(epochs if len(epochs) <= 10 else epochs[::2])
        style(ax)
    axes[0].legend(frameon=False)
    if title:
        axes[0].figure.suptitle(title, x=0.02, ha="left", fontsize=12)
    axes[0].figure.tight_layout()
    return axes


def plot_confusion(cm, labels: list[str], ax=None, title: str | None = None):
    """Confusion matrix: rows are the actual class, columns the predicted class."""
    cm = np.asarray(cm)
    if ax is None:
        size = 3.2 if len(labels) == 2 else 6.2
        fig, ax = plt.subplots(figsize=(size + 0.6, size))
    ax.imshow(cm, cmap=BLUES, vmin=0, vmax=cm.max())
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            dark = cm[i, j] > 0.55 * cm.max()
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=9 if len(labels) > 2 else 11, color="white" if dark else TEXT)
    ax.set_xticks(range(len(labels)), labels, rotation=45 if len(labels) > 2 else 0,
                  ha="right" if len(labels) > 2 else "center")
    ax.set_yticks(range(len(labels)), labels)
    ax.set(xlabel="Predicted", ylabel="Actual")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, loc="left", fontsize=11)
    return ax


def plot_roc(curves: dict[str, tuple[np.ndarray, np.ndarray]], ax=None, title: str | None = None):
    """Binary ROC curves of several models: {model: (y_true, p_positive)}."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls="--")
    for model, (y, p) in curves.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=MODEL_COLOURS[model], lw=2,
                label=f"{MODEL_LABELS[model]} (AUC {auc(fpr, tpr):.2f})")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.01))
    ax.set_aspect("equal")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    if title:
        ax.set_title(title, loc="left", fontsize=11)
    return style(ax)


def plot_class_auc(aucs: dict[str, list[float]], labels: list[str], ax=None, title: str | None = None):
    """One-vs-rest AUC per class (rows) for several models (dots)."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
    y = np.arange(len(labels))
    for model, values in aucs.items():
        ax.scatter(values, y, s=55, color=MODEL_COLOURS[model], label=MODEL_LABELS[model],
                   zorder=3, edgecolor="white", linewidth=1)
    ax.axvline(0.5, color=GREY, lw=1, ls="--")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set(xlabel="AUC, this class against the other nine", xlim=(0.45, 1.0))
    ax.grid(axis="x", color="#e6e9ed", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower left", fontsize=8.5)
    if title:
        ax.set_title(title, loc="left", fontsize=11)
    return style(ax)


def plot_accuracy_comparison(rows: list[dict], ax=None, title: str | None = None):
    """Validation accuracy per model: thesis (grey) next to this repository (blue).
    rows: dicts with keys task, model, thesis, repo (accuracies in [0, 1])."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(rows))
    w = 0.38
    for offset, key, colour, name in ((-w / 2, "thesis", GREY, "thesis (Keras, Colab)"),
                                       (w / 2, "repo", BLUE, "this repository (PyTorch)")):
        values = [r[key] for r in rows]
        bars = ax.bar(x + offset, values, width=w - 0.04, color=colour, label=name)
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, percent(v, 0), ha="center",
                    va="bottom", fontsize=8.5, color=TEXT)
    ax.set_xticks(x, [f"{r['task']}\n{MODEL_LABELS[r['model']].split(': ')[1]}" for r in rows], fontsize=8.5)
    ax.set(ylabel="Validation accuracy", ylim=(0, 1.2))
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=9)
    if title:
        ax.set_title(title, loc="left", fontsize=11)
    return style(ax)


def plot_samples(images: np.ndarray, labels: np.ndarray, names: list[str], per_class: int = 1,
                 seed: int = 0, ncols: int | None = None):
    """A grid with `per_class` random images of every class."""
    rng = np.random.default_rng(seed)
    picks = []
    for c in range(len(names)):
        idx = np.flatnonzero(labels == c)
        picks += list(rng.choice(idx, size=min(per_class, len(idx)), replace=False))
    ncols = ncols or min(len(picks), 5)
    nrows = int(np.ceil(len(picks) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.0 * ncols, 2.2 * nrows))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, i in zip(np.atleast_1d(axes).ravel(), picks):
        ax.imshow(images[i])
        ax.set_title(names[labels[i]], fontsize=10, color=TEXT)
    fig.tight_layout()
    return fig


def plot_seed_spread(spread: dict[str, list[float]], thesis_values: dict[str, float], ax=None,
                     title: str | None = None):
    """Validation accuracy of repeated runs (blue dots, one per training seed) and the
    thesis value (grey diamond), one row per model."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7.2, 0.9 + 0.75 * len(spread)))
    models = list(spread)
    for row, m in enumerate(models):
        values = spread[m]
        ax.hlines(row, min(values), max(values), color=BLUE, lw=2, alpha=0.35)
        ax.scatter(values, [row] * len(values), s=46, color=BLUE, zorder=3, edgecolor="white",
                   linewidth=1, label="this repository, one dot per seed" if row == 0 else None)
        if m in thesis_values:
            ax.scatter(thesis_values[m], row, s=70, marker="D", color=GREY, zorder=4, edgecolor="white",
                       linewidth=1, label="thesis" if row == 0 else None)
    ax.set_yticks(range(len(models)), [MODEL_LABELS[m] for m in models])
    ax.invert_yaxis()
    ax.set_ylim(len(models) - 0.4, -0.9)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set(xlabel="Validation accuracy")
    ax.grid(axis="x", color="#e6e9ed", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=8.5)
    if title:
        ax.set_title(title, loc="left", fontsize=11)
    return style(ax)
