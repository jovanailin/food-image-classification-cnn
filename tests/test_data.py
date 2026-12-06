import numpy as np
import pytest
import torch

from food_cnn.config import TASKS, Task, display_name
from food_cnn.data import (ImageArrayDataset, find_images, load_split, stratified_split,
                           subsample_per_class, to_tensor)


def test_find_images_labels_follow_class_order(image_folder):
    paths, labels = find_images(image_folder, ("b", "a"))
    assert len(paths) == 20
    assert list(labels[:8]) == [0] * 8 and list(labels[8:]) == [1] * 12
    assert all(p.parent.name == ("b" if y == 0 else "a") for p, y in zip(paths, labels))
    assert not any(p.suffix == ".txt" for p in paths)


def test_find_images_missing_folder(image_folder):
    with pytest.raises(FileNotFoundError, match="food_cnn.download"):
        find_images(image_folder, ("a", "missing"))


def test_stratified_split_keeps_class_shares():
    labels = np.repeat([0, 1, 2], [1548, 1000, 244])
    tr, va = stratified_split(labels, 0.2, seed=123)
    assert len(np.intersect1d(tr, va)) == 0
    assert len(tr) + len(va) == len(labels)
    assert [int((labels[va] == c).sum()) for c in range(3)] == [310, 200, 49]


def test_stratified_split_is_reproducible():
    labels = np.repeat([0, 1], [50, 30])
    a = stratified_split(labels, 0.2, seed=1)
    b = stratified_split(labels, 0.2, seed=1)
    c = stratified_split(labels, 0.2, seed=2)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(a[1], c[1])


def test_subsample_per_class():
    labels = np.repeat([0, 1], [50, 3])
    keep = subsample_per_class(labels, 10, seed=0)
    assert np.bincount(labels[keep]).tolist() == [10, 3]
    assert len(subsample_per_class(labels, None, seed=0)) == 53


def test_load_split_shapes(image_folder):
    task = Task("toy", ("a", "b"), image_size=24, epochs=1)
    split = load_split(task, image_folder, cache=False)
    assert split.x_train.shape == (16, 24, 24, 3) and split.x_train.dtype == np.uint8
    assert split.x_val.shape == (4, 24, 24, 3)
    assert split.counts() == {"a": (10, 2), "b": (6, 2)}


def test_tensors_are_channels_first_in_unit_range(image_folder):
    task = Task("toy", ("a", "b"), image_size=16, epochs=1)
    split = load_split(task, image_folder, cache=False)
    x = to_tensor(split.x_train)
    assert x.shape == (16, 3, 16, 16) and x.dtype == torch.float32
    assert 0 <= x.min() and x.max() <= 1
    ds = ImageArrayDataset(split.x_train, split.y_train)
    img, label = ds[0]
    assert torch.equal(img, x[0]) and int(label) == split.y_train[0]


def test_task_settings_match_thesis():
    assert TASKS["binary"].classes == ("sushi", "cheesecake")      # cheesecake = 1
    assert TASKS["binary"].image_size == 224 and TASKS["binary"].epochs == 10
    assert TASKS["multiclass"].num_classes == 10
    assert TASKS["multiclass"].image_size == 128 and TASKS["multiclass"].epochs == 20
    assert display_name("ice_cream") == "ice cream" and display_name("Hot Dog") == "hot dog"
