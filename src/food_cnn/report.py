"""Collect the saved runs into reports/results.md and the comparison figures.

    python -m food_cnn.report

Reads reports/runs/<task>/<model>/ written by `food_cnn.experiment`, puts the numbers next
to the ones reported in the thesis, and writes reports/results.md and reports/figures/*.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from . import thesis
from .config import FIGURES_DIR, REPO_ROOT, RUNS_DIR, TASKS
from .models import DESCRIPTIONS, MODEL_NAMES
from .plots import (percent, plot_accuracy_comparison, plot_class_auc, plot_confusion,
                    plot_history, plot_roc, plot_seed_spread)


def load_runs(runs_dir: Path = RUNS_DIR) -> dict[tuple[str, str], dict]:
    """{(task, run name): {"metrics", "history", "y_true", "probs"}} for every saved run."""
    runs = {}
    for metrics_file in sorted(runs_dir.glob("*/*/metrics.json")):
        folder = metrics_file.parent
        with np.load(folder / "predictions.npz") as pred:
            runs[folder.parent.name, folder.name] = {
                "metrics": json.loads(metrics_file.read_text()),
                "history": json.loads((folder / "history.json").read_text()),
                "y_true": pred["y_true"], "probs": pred["probs"],
            }
    return runs


def _pct(x: float | None) -> str:
    return "" if x is None else percent(x)


def _num(x: float | None) -> str:
    return "" if x is None else f"{x:.2f}"


def seed_runs(runs: dict, task_name: str, name: str) -> list[dict]:
    """Metrics of the thesis-setup runs of one model (no augmentation), one per training seed."""
    found = [r["metrics"] for (t, run_name), r in runs.items()
             if t == task_name and (run_name == name or run_name.startswith(f"{name}-seed"))]
    return sorted(found, key=lambda m: m.get("train_seed", 0))


def seed_table(runs: dict) -> str:
    lines = ["| Task | Model | Seeds | Accuracy per seed | Mean | Range | Mean AUC | Thesis accuracy |",
             "|---|---|---|---|---|---|---|---|"]
    for task_name in TASKS:
        for name in MODEL_NAMES:
            ms = seed_runs(runs, task_name, name)
            if len(ms) < 2:
                continue
            acc = np.array([m["accuracy"] for m in ms])
            lines.append("| " + " | ".join([
                task_name, DESCRIPTIONS[name], ", ".join(str(m["train_seed"]) for m in ms),
                ", ".join(_pct(a) for a in acc), _pct(acc.mean()),
                f"{_pct(acc.min())} to {_pct(acc.max())}",
                _num(np.mean([m["auc"] for m in ms])), _pct(thesis.accuracy(task_name, name)),
            ]) + " |")
    return "\n".join(lines) + "\n" if len(lines) > 2 else ""


def _duration(m: dict) -> str:
    if not m:
        return ""
    text = f"{m['train_seconds'] / 60:.1f} min"
    if m.get("feature_extraction_seconds"):
        text += f" (+ {m['feature_extraction_seconds']:.0f} s)"
    return text


def results_table(runs: dict) -> str:
    lines = []
    for task_name, task in TASKS.items():
        lines += [f"### {task_name.capitalize()} task: {', '.join(task.labels)}", "",
                  f"{task.image_size} x {task.image_size} pixels. Validation set: 20% of the images.", "",
                  "| Model | Trainable parameters | Epochs | Accuracy, thesis | Accuracy, here "
                  "| AUC, thesis | AUC, here | Precision | Recall | F1 | Training time |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for name in MODEL_NAMES:
            for run_name, extra in ((name, ""), (f"{name}-raw-pixels", ", pixels 0-255"),
                                    (f"{name}-augmented", " + augmentation")):
                run = runs.get((task_name, run_name))
                if run is None and run_name != name:
                    continue
                m = run["metrics"] if run else {}
                label = DESCRIPTIONS[name] + extra
                is_thesis_setup = run_name == name
                lines.append("| " + " | ".join([
                    label,
                    f"{thesis.TRAINABLE_PARAMETERS[task_name][name]:,}",
                    str(m.get("epochs", "")),
                    _pct(thesis.accuracy(task_name, name)) if is_thesis_setup else "",
                    _pct(m.get("accuracy")),
                    _num(thesis.auc(task_name, name)) if is_thesis_setup else "",
                    _num(m.get("auc")),
                    _num(m.get("precision")), _num(m.get("recall")), _num(m.get("f1")),
                    _duration(m),
                ]) + " |")
        lines.append("")
    return "\n".join(lines)


def write_figures(runs: dict, out: Path = FIGURES_DIR) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    written = []

    def save(name: str):
        path = out / name
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close("all")
        written.append(path)

    rows = [{"task": t, "model": m, "thesis": thesis.accuracy(t, m),
             "repo": runs[t, m]["metrics"]["accuracy"]}
            for t in TASKS for m in MODEL_NAMES if (t, m) in runs]
    if rows:
        plot_accuracy_comparison(rows, title="Validation accuracy: thesis and this repository")
        save("accuracy_comparison.png")

    binary = {m: (runs["binary", m]["y_true"], runs["binary", m]["probs"])
              for m in MODEL_NAMES if ("binary", m) in runs}
    if binary:
        plot_roc(binary, title="ROC curves, sushi vs cheesecake")
        save("binary_roc.png")

    multi = {m: runs["multiclass", m]["metrics"]["auc_per_class"]
             for m in MODEL_NAMES if ("multiclass", m) in runs}
    if multi:
        plot_class_auc(multi, TASKS["multiclass"].labels, title="AUC per class, ten food classes")
        save("multiclass_class_auc.png")

    for task_name in TASKS:
        spread = {m: [r["accuracy"] for r in seed_runs(runs, task_name, m)] for m in MODEL_NAMES}
        spread = {m: v for m, v in spread.items() if len(v) >= 2}
        if spread:
            plot_seed_spread(spread, {m: thesis.accuracy(task_name, m) for m in spread},
                             title=f"Same model, different training seeds ({task_name} task)")
            save(f"{task_name}_seed_spread.png")

    for task_name, task in TASKS.items():
        names = [m for m in MODEL_NAMES if (task_name, m) in runs]
        if not names:
            continue
        fig, axes = plt.subplots(len(names), 2, figsize=(9, 3.0 * len(names)), squeeze=False)
        for row, m in zip(axes, names):
            plot_history(runs[task_name, m]["history"], axes=row)
            row[0].set_title(DESCRIPTIONS[m], loc="left", fontsize=11)
        fig.tight_layout()
        save(f"{task_name}_curves.png")

        size = 3.0 if task.is_binary else 5.6
        fig, axes = plt.subplots(1, len(names), figsize=(size * len(names) + 0.6, size), squeeze=False)
        for ax, m in zip(axes[0], names):
            acc = runs[task_name, m]["metrics"]["accuracy"]
            plot_confusion(runs[task_name, m]["metrics"]["confusion_matrix"], task.labels, ax=ax,
                           title=f"{DESCRIPTIONS[m]}\naccuracy {percent(acc)}")
        fig.tight_layout()
        save(f"{task_name}_confusion.png")
    return written


def main() -> None:
    matplotlib.use("Agg")      # command line: write figures to files, no window
    runs = load_runs()
    if not runs:
        raise SystemExit(f"No runs in {RUNS_DIR}. Run python -m food_cnn.experiment first.")
    settings = sorted({(r["metrics"]["device"], r["metrics"]["torch"], r["metrics"]["python"])
                       for r in runs.values()})
    text = "\n".join([
        "# Results", "",
        "Written by `python -m food_cnn.report` from the runs in `reports/runs/`.",
        "\"Thesis\" columns are the numbers reported in the thesis (Keras, Google Colab): accuracy is",
        "computed from the confusion matrices printed there, AUC is read from the ROC figures (for the",
        "multiclass task, the mean of the ten per-class AUCs). \"Here\" columns come from the runs in",
        "this repository. Both are measured on a 20% validation split, but not on the same images.",
        "Here every model gets pixel values scaled to 0-1 (VGG16: standardised with the ImageNet",
        "mean and standard deviation). Rows marked \"pixels 0-255\" feed the unscaled values, as the",
        "thesis did for most models (see `thesis.INPUT_SCALING`).", "",
        results_table(runs),
        "Training time is the sum of the epochs. For VGG16 it covers the head only; the time to run",
        "the frozen base once over all images is given in brackets.", "",
        *(["## How much one run varies", "",
           "The same model and split, trained again with different seeds for the initial weights,",
           "the batch order and dropout. Seed 123 is the run in the tables above.", "",
           seed_table(runs)] if seed_table(runs) else []),
        "Runs made with " + "; ".join(f"device {d}, PyTorch {t}, Python {p}" for d, t, p in settings) + ".", "",
    ])
    (REPO_ROOT / "reports" / "results.md").write_text(text)
    for path in write_figures(runs):
        print(path.relative_to(REPO_ROOT))
    print("reports/results.md")


if __name__ == "__main__":
    main()
