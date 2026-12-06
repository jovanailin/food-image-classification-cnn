import numpy as np
import pytest
import torch
import torch.nn.functional as F

from food_cnn.ops import (binary_cross_entropy, conv2d, conv_output_size, pool2d, sigmoid, softmax,
                          sparse_categorical_cross_entropy)


@pytest.mark.parametrize("stride,padding", [(1, 0), (1, 1), (2, 0), (2, 1)])
def test_conv2d_matches_torch(stride, padding):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 9, 11))
    w = rng.normal(size=(4, 3, 3, 3))
    b = rng.normal(size=4)
    ours = conv2d(x, w, b, stride=stride, padding=padding)
    ref = F.conv2d(torch.tensor(x)[None], torch.tensor(w), torch.tensor(b),
                   stride=stride, padding=padding)[0].numpy()
    np.testing.assert_allclose(ours, ref, atol=1e-10)


def test_conv2d_is_cross_correlation_by_hand():
    x = np.arange(16, dtype=float).reshape(1, 4, 4)
    w = np.array([[[[1, 0], [0, -1]]]], dtype=float)      # top-left minus bottom-right
    out = conv2d(x, w)
    assert out.shape == (1, 3, 3)
    assert np.all(out == -5)        # x[i, j] - x[i+1, j+1] = -5 everywhere


@pytest.mark.parametrize("mode,ref", [("max", F.max_pool2d), ("avg", F.avg_pool2d)])
def test_pooling_matches_torch(mode, ref):
    x = np.random.default_rng(1).normal(size=(2, 7, 8))
    np.testing.assert_allclose(pool2d(x, 2, mode=mode),
                               ref(torch.tensor(x)[None], 2)[0].numpy(), atol=1e-12)


def test_output_sizes_of_model_1():
    # 224 -> conv 3x3 -> 222 -> pool -> 111 -> conv -> 109 -> pool -> 54
    s = conv_output_size(224, 3)
    assert s == 222
    s = conv_output_size(s // 2, 3)
    assert (s, s // 2) == (109, 54)
    assert conv_output_size(224, 3, padding=1) == 224        # 'same' padding


def test_activations_and_losses():
    assert sigmoid(np.array(0.0)) == 0.5
    p = softmax(np.array([[1.0, 2.0, 3.0]]))
    assert np.isclose(p.sum(), 1) and p.argmax() == 2
    y = np.array([1, 0, 1])
    q = np.array([0.9, 0.2, 0.6])
    expected = -np.mean([np.log(0.9), np.log(0.8), np.log(0.6)])
    assert np.isclose(binary_cross_entropy(y, q), expected)
    torch_bce = F.binary_cross_entropy(torch.tensor(q), torch.tensor(y, dtype=torch.float64)).item()
    assert np.isclose(binary_cross_entropy(y, q), torch_bce)
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    assert np.isclose(sparse_categorical_cross_entropy(np.array([0, 2]), probs),
                      -np.mean(np.log([0.7, 0.8])))
