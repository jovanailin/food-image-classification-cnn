"""Results reported in the thesis, transcribed from its figures.

The thesis trained the same three models in TensorFlow/Keras on Google Colab. It prints a
confusion matrix and ROC curves for every model on the validation set (20% of the images).
The matrices below are copied from those figures, rows = actual class, columns = predicted
class, in the class order of `config.py`. Accuracies are computed from them; the thesis
itself gives an accuracy in words only for Model 1 of the binary task ("about 65%").
These accuracies equal the final validation accuracies in the thesis training logs.
AUC values are copied from the ROC figure legends.
"""

from __future__ import annotations

import numpy as np

BINARY_CONFUSION = {
    "simple": [[146, 58], [81, 115]],
    "deeper": [[128, 76], [27, 169]],
    "vgg16": [[187, 17], [18, 178]],
}
BINARY_AUC = {"simple": 0.69, "deeper": 0.85, "vgg16": 0.97}

MULTICLASS_CONFUSION = {
    "simple": [
        [89, 40, 29, 60, 25, 17, 22, 4, 4, 4],
        [44, 74, 41, 60, 29, 16, 26, 3, 5, 4],
        [29, 40, 104, 47, 33, 30, 23, 8, 5, 2],
        [26, 31, 35, 127, 25, 11, 20, 3, 5, 3],
        [14, 28, 32, 22, 30, 21, 33, 4, 3, 3],
        [9, 23, 40, 18, 26, 59, 32, 3, 0, 3],
        [22, 25, 29, 20, 37, 14, 46, 4, 4, 5],
        [6, 14, 13, 12, 5, 5, 7, 1, 3, 2],
        [11, 5, 10, 10, 7, 3, 10, 1, 2, 0],
        [3, 7, 5, 10, 4, 2, 5, 0, 0, 4],
    ],
    "deeper": [
        [188, 7, 35, 28, 7, 8, 15, 3, 2, 1],
        [61, 130, 18, 41, 17, 13, 12, 8, 0, 2],
        [49, 13, 202, 8, 17, 11, 16, 3, 2, 0],
        [43, 13, 11, 192, 4, 9, 7, 4, 3, 0],
        [16, 1, 18, 6, 74, 36, 34, 2, 3, 0],
        [9, 0, 11, 2, 39, 130, 20, 1, 0, 1],
        [17, 4, 11, 3, 43, 39, 83, 4, 1, 1],
        [10, 7, 6, 5, 5, 2, 4, 28, 0, 1],
        [17, 3, 4, 3, 3, 7, 3, 2, 17, 0],
        [13, 1, 1, 10, 4, 2, 4, 1, 0, 4],
    ],
    "vgg16": [
        [231, 21, 10, 12, 4, 4, 8, 3, 1, 0],
        [13, 261, 2, 6, 3, 7, 4, 3, 2, 1],
        [8, 8, 284, 3, 7, 3, 6, 1, 1, 0],
        [11, 14, 2, 242, 9, 2, 5, 0, 1, 0],
        [2, 6, 10, 3, 134, 19, 15, 0, 0, 1],
        [3, 13, 6, 3, 25, 145, 14, 2, 2, 0],
        [5, 6, 5, 4, 13, 13, 158, 1, 0, 1],
        [1, 15, 2, 2, 1, 1, 1, 45, 0, 0],
        [3, 9, 4, 2, 2, 0, 3, 0, 36, 0],
        [0, 7, 2, 5, 0, 1, 2, 0, 0, 23],
    ],
}
# One-vs-rest AUC per class, same class order.
MULTICLASS_AUC = {
    "simple": [0.67, 0.67, 0.66, 0.72, 0.58, 0.63, 0.59, 0.55, 0.52, 0.52],
    "deeper": [0.83, 0.88, 0.90, 0.91, 0.82, 0.89, 0.86, 0.90, 0.89, 0.86],
    "vgg16": [0.96, 0.97, 0.99, 0.98, 0.96, 0.96, 0.96, 0.97, 0.98, 0.96],
}

# Trainable parameters printed by Keras model.summary() in the thesis.
TRAINABLE_PARAMETERS = {
    "binary": {"simple": 23_907_521, "deeper": 25_977_633, "vgg16": 6_423_041},
    "multiclass": {"simple": 7_393_610, "deeper": 8_409_866, "vgg16": 2_099_978},
}

# Pixel values each model received in the thesis experiments. The images were loaded with
# Keras' image_dataset_from_directory (values 0-255); two models changed the scale.
INPUT_SCALING = {
    "binary": {"simple": "0-255", "deeper": "0-255", "vgg16": "0-255, no VGG16 preprocessing"},
    "multiclass": {"simple": "0-255", "deeper": "0-1 (Rescaling layer)",
                   "vgg16": "VGG16 preprocess_input"},
}


def confusion(task: str, model: str) -> np.ndarray:
    table = BINARY_CONFUSION if task == "binary" else MULTICLASS_CONFUSION
    return np.array(table[model])


def accuracy(task: str, model: str) -> float:
    cm = confusion(task, model)
    return float(np.trace(cm) / cm.sum())


def auc(task: str, model: str) -> float:
    """Binary: the AUC. Multiclass: the mean of the ten one-vs-rest AUCs."""
    if task == "binary":
        return BINARY_AUC[model]
    return float(np.mean(MULTICLASS_AUC[model]))


def summary() -> list[dict]:
    rows = []
    for task in ("binary", "multiclass"):
        for model in ("simple", "deeper", "vgg16"):
            cm = confusion(task, model)
            rows.append({
                "task": task, "model": model, "n_val": int(cm.sum()),
                "accuracy": accuracy(task, model), "auc": auc(task, model),
            })
    return rows
