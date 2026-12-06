"""Metrics on the validation set.

Binary task (cheesecake = positive class, threshold 0.5):
    accuracy  = (TP + TN) / (TP + TN + FP + FN)
    precision = TP / (TP + FP)
    recall    = TP / (TP + FN)
    F1        = 2 * precision * recall / (precision + recall)
    AUC       = area under the ROC curve (true positive rate against false positive rate)

Multiclass task: accuracy, macro-averaged precision / recall / F1, and one AUC per class
(that class against all others), as in the ROC figures of the thesis, plus their mean.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)


def binary_metrics(y_true: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (p > threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0)
    return {
        "n_val": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "auc": float(roc_auc_score(y_true, p)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def per_class_auc(y_true: np.ndarray, probs: np.ndarray) -> list[float]:
    """One-vs-rest AUC for every class."""
    return [float(roc_auc_score(y_true == c, probs[:, c])) for c in range(probs.shape[1])]


def multiclass_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    k = probs.shape[1]
    y_pred = probs.argmax(1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", labels=list(range(k)), zero_division=0)
    aucs = per_class_auc(y_true, probs)
    return {
        "n_val": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "auc": float(np.mean(aucs)),
        "auc_per_class": aucs,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(k))).tolist(),
    }


def metrics(y_true: np.ndarray, probs: np.ndarray, binary: bool) -> dict:
    return binary_metrics(y_true, probs) if binary else multiclass_metrics(y_true, probs)


__all__ = ["binary_metrics", "multiclass_metrics", "metrics", "per_class_auc", "roc_curve"]
