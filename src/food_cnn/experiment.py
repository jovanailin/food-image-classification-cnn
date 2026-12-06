"""Train and evaluate the models of one task.

    python -m food_cnn.experiment --task binary                  # thesis setup: 3 models, 10 epochs
    python -m food_cnn.experiment --task multiclass              # thesis setup: 3 models, 20 epochs
    python -m food_cnn.experiment --task binary --epochs 2 --max-per-class 100   # quick check

For every model the run writes reports/runs/<task>/<model>/: history.json (loss and accuracy
per epoch), metrics.json (validation metrics and run settings), predictions.npz (validation
labels and predicted probabilities) and two figures. `python -m food_cnn.report` then
collects all runs into reports/results.md.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch

from .config import DATA_DIR, RUNS_DIR, TASKS, Task
from .data import ImageArrayDataset, Split, augmentation, load_split
from .evaluate import metrics
from .models import (DESCRIPTIONS, LEARNING_RATES, MODEL_NAMES, Scale, TransferModel,
                     build_model, count_parameters)
from .plots import percent, plot_confusion, plot_history
from .train import (extract_features, fit, make_loader, pick_device, predict_proba,
                    set_seed)


def train_and_evaluate(name: str, task: Task, split: Split, *, epochs: int, device: torch.device,
                       augment: bool = False, raw_pixels: bool = False, pretrained: bool = True,
                       train_seed: int | None = None, log=print):
    """Train model `name` on `split` and return (model, history, metrics, y_val, probs).

    `train_seed` (default: the task seed) fixes the initial weights, the order of the
    training batches, dropout and augmentation. The split does not depend on it.
    `raw_pixels` feeds a CNN trained from scratch pixel values 0-255 instead of 0-1.
    """
    seed = task.seed if train_seed is None else train_seed
    set_seed(seed)
    model = build_model(name, task, pretrained=pretrained)
    if raw_pixels:
        if isinstance(model, TransferModel):
            raise ValueError("raw_pixels applies to the CNNs trained from scratch only")
        model = torch.nn.Sequential(Scale(255.0), model)
    train_ds = ImageArrayDataset(split.x_train, split.y_train,
                                 augment=augmentation() if augment else None)
    val_ds = ImageArrayDataset(split.x_val, split.y_val)
    bs = task.batch_size

    if isinstance(model, TransferModel) and not augment:
        # The frozen VGG16 base gives the same output for an image in every epoch,
        # so run it once and train the head on the stored feature maps.
        setup_start = time.perf_counter()
        train_ds = extract_features(model.backbone, make_loader(train_ds, bs, shuffle=False), device)
        val_ds = extract_features(model.backbone, make_loader(val_ds, bs, shuffle=False), device)
        setup_seconds = time.perf_counter() - setup_start
        if log:
            log(f"VGG16 features extracted in {setup_seconds:.0f}s")
        net = model.head
    else:
        net = model
        setup_seconds = 0.0

    train_loader = make_loader(train_ds, bs, shuffle=True, seed=seed)
    val_loader = make_loader(val_ds, bs, shuffle=False)
    history = fit(net, train_loader, val_loader, epochs=epochs, lr=LEARNING_RATES[name],
                  device=device, binary=task.is_binary, log=log)
    history.setup_seconds = setup_seconds
    y_val, probs = predict_proba(net, val_loader, device, task.is_binary)
    return model, history, metrics(y_val, probs, task.is_binary), y_val, probs


def save_run(out: Path, task: Task, name: str, history, result: dict, y_val, probs, settings: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "history.json").write_text(json.dumps(history.to_dict(), indent=1))
    (out / "metrics.json").write_text(json.dumps({**settings, **result}, indent=1))
    np.savez_compressed(out / "predictions.npz", y_true=y_val, probs=probs.astype(np.float32))

    plot_history(history.to_dict(), title=f"{DESCRIPTIONS[name]}, {task.name} task")
    plt.savefig(out / "curves.png", dpi=150, bbox_inches="tight")
    plt.close("all")
    plot_confusion(result["confusion_matrix"], task.labels,
                   title=f"{DESCRIPTIONS[name]}, accuracy {percent(result['accuracy'])}")
    plt.savefig(out / "confusion.png", dpi=150, bbox_inches="tight")
    plt.close("all")


def main(argv: list[str] | None = None) -> None:
    matplotlib.use("Agg")      # command line: write figures to files, no window
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=sorted(TASKS), required=True)
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--epochs", type=int, help="default: 10 (binary) or 20 (multiclass), as in the thesis")
    parser.add_argument("--max-per-class", type=int, help="use at most this many images per class")
    parser.add_argument("--augment", action="store_true", help="random flips and affine transforms on training images")
    parser.add_argument("--raw-pixels", action="store_true",
                        help="feed the CNNs pixel values 0-255 instead of 0-1 (not for vgg16)")
    parser.add_argument("--train-seed", type=int, help="seed for weights and batch order (default: 123, the split seed)")
    parser.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=RUNS_DIR)
    parser.add_argument("--save-weights", type=Path, help="folder for the trained weights (*.pt)")
    args = parser.parse_args(argv)

    task = TASKS[args.task]
    epochs = args.epochs or task.epochs
    device = pick_device(args.device)
    print(f"task {task.name}: {task.num_classes} classes, {task.image_size}px, {epochs} epochs, device {device}")

    start = time.perf_counter()
    split = load_split(task, args.data_dir, max_per_class=args.max_per_class)
    print(f"{len(split.y_train)} training and {len(split.y_val)} validation images "
          f"(loaded in {time.perf_counter() - start:.0f}s)")
    for cls, (n_tr, n_va) in split.counts().items():
        print(f"  {cls:12s} {n_tr:5d} {n_va:5d}")

    for name in args.models:
        suffix = ("-augmented" if args.augment else "") + ("-raw-pixels" if args.raw_pixels else "") + \
            (f"-seed{args.train_seed}" if args.train_seed is not None else "")
        print(f"\n== {DESCRIPTIONS[name]}{suffix}")
        model, history, result, y_val, probs = train_and_evaluate(
            name, task, split, epochs=epochs, device=device, augment=args.augment,
            raw_pixels=args.raw_pixels, train_seed=args.train_seed)
        settings = {
            "task": task.name, "model": name, "augment": args.augment, "raw_pixels": args.raw_pixels,
            "epochs": epochs,
            "max_per_class": args.max_per_class, "image_size": task.image_size,
            "batch_size": task.batch_size, "learning_rate": LEARNING_RATES[name], "split_seed": task.seed,
            "train_seed": task.seed if args.train_seed is None else args.train_seed,
            "n_train": int(len(split.y_train)), "trainable_parameters": count_parameters(model),
            "train_seconds": round(sum(history.seconds), 1),
            "feature_extraction_seconds": round(history.setup_seconds, 1), "device": str(device),
            "torch": torch.__version__, "python": platform.python_version(),
        }
        print(f"validation accuracy {result['accuracy']:.4f}, AUC {result['auc']:.4f}")
        save_run(args.out / task.name / f"{name}{suffix}", task, name, history, result, y_val, probs, settings)
        if args.save_weights:
            args.save_weights.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), args.save_weights / f"{task.name}_{name}{suffix}.pt")


if __name__ == "__main__":
    main()
