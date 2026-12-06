import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from food_cnn import thesis
from food_cnn.config import Task
from food_cnn.data import Split, load_split
from food_cnn.evaluate import binary_metrics, multiclass_metrics
from food_cnn.experiment import train_and_evaluate
from food_cnn.train import pick_device


def test_training_learns_a_simple_pattern(image_folder):
    """Class 'b' has a bright square in the middle. A few epochs of Model 1 on CPU are
    enough to fit the training images."""
    task = Task("toy", ("a", "b"), image_size=32, epochs=8, batch_size=4, seed=0)
    split = load_split(task, image_folder, cache=False)
    _, history, result, y_val, probs = train_and_evaluate(
        "simple", task, split, epochs=8, device=pick_device("cpu"), log=None)
    assert len(history.loss) == 8 and len(history.val_accuracy) == 8
    assert history.loss[-1] < history.loss[0]
    assert history.accuracy[-1] == 1.0
    assert result["n_val"] == len(y_val) == 4 and probs.shape == (4,)
    assert 0 <= probs.min() and probs.max() <= 1


def test_multiclass_training_returns_probability_rows():
    """Three classes, Model 2 with batch normalisation, one epoch on CPU."""
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(3), 8)
    x = rng.integers(0, 255, size=(24, 16, 16, 3), dtype=np.uint8)
    val = np.arange(24) % 4 == 0
    task = Task("toy-mc", ("p", "q", "r"), image_size=16, epochs=1, batch_size=8, seed=0)
    split = Split(x[~val], y[~val], x[val], y[val], task.classes)
    _, _, result, y_val, probs = train_and_evaluate(
        "deeper", task, split, epochs=1, device=pick_device("cpu"), log=None)
    assert probs.shape == (6, 3)
    np.testing.assert_allclose(probs.sum(1), 1, atol=1e-5)
    assert len(result["auc_per_class"]) == 3


def test_binary_metrics_by_hand():
    y = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    p = np.array([0.1, 0.6, 0.2, 0.9, 0.8, 0.4, 0.7, 0.3])
    m = binary_metrics(y, p)
    # TP = 3, FN = 2, FP = 1, TN = 2
    assert m["confusion_matrix"] == [[2, 1], [2, 3]]
    assert m["accuracy"] == 5 / 8
    assert m["precision"] == 3 / 4 and m["recall"] == 3 / 5
    assert np.isclose(m["f1"], 2 * 0.75 * 0.6 / 1.35)
    assert np.isclose(m["auc"], roc_auc_score(y, p))


def test_multiclass_metrics():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(3), 20)
    logits = rng.normal(size=(60, 3)) + 2 * np.eye(3)[y]
    probs = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    m = multiclass_metrics(y, probs)
    assert np.isclose(m["accuracy"], np.mean(probs.argmax(1) == y))
    assert len(m["auc_per_class"]) == 3 and np.isclose(m["auc"], np.mean(m["auc_per_class"]))
    assert np.isclose(m["auc_per_class"][1], roc_auc_score(y == 1, probs[:, 1]))
    assert np.array(m["confusion_matrix"]).sum() == 60


@pytest.mark.parametrize("model", ["simple", "deeper", "vgg16"])
def test_thesis_confusion_matrices_are_consistent(model):
    binary = thesis.confusion("binary", model)
    multi = thesis.confusion("multiclass", model)
    # the same validation images were used for every model
    assert binary.sum(1).tolist() == [204, 196]
    assert multi.sum(1).tolist() == [294, 302, 321, 286, 190, 213, 206, 68, 59, 40]
    assert multi.sum() == 1979


def test_thesis_accuracies():
    acc = {(r["task"], r["model"]): r["accuracy"] for r in thesis.summary()}
    assert acc["binary", "simple"] == 261 / 400       # "about 65%" in the thesis text
    assert acc["binary", "vgg16"] == 365 / 400
    assert round(acc["multiclass", "vgg16"], 3) == 0.788


def test_percent_rounds_half_up():
    from food_cnn.plots import percent
    assert percent(261 / 400) == "65.3%"      # Python's own "{:.1%}" gives 65.2%
    assert percent(0.835, 0) == "84%"
    assert percent(0.5) == "50.0%"
