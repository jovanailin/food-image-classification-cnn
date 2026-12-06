"""Convolution and pooling written out in NumPy, to show what a CNN layer computes.

The models use the PyTorch layers; these functions exist to make the formulas concrete,
and the tests check that they give the same numbers as `torch.nn.functional`.

A convolutional layer in a CNN computes a cross-correlation: the filter slides over the
input without being flipped. For an input x with C channels and a filter w of size
C x k x k, the output at position (i, j) is

    out[i, j] = b + sum_c sum_u sum_v x[c, i*s + u, j*s + v] * w[c, u, v]

with stride s. A layer has F such filters and produces F output channels.
"""

from __future__ import annotations

import numpy as np


def conv_output_size(n: int, kernel: int, padding: int = 0, stride: int = 1) -> int:
    """Output length along one axis: floor((n + 2p - k) / s) + 1."""
    return (n + 2 * padding - kernel) // stride + 1


def conv2d(x: np.ndarray, w: np.ndarray, b: np.ndarray | None = None,
           stride: int = 1, padding: int = 0) -> np.ndarray:
    """Cross-correlation of x (C, H, W) with F filters w (F, C, k_h, k_w). Returns (F, H', W')."""
    if padding:
        x = np.pad(x, ((0, 0), (padding, padding), (padding, padding)))
    n_filters, _, kh, kw = w.shape
    out_h = conv_output_size(x.shape[1], kh, 0, stride)
    out_w = conv_output_size(x.shape[2], kw, 0, stride)
    out = np.zeros((n_filters, out_h, out_w), dtype=np.result_type(x, w, np.float32))
    for i in range(out_h):
        for j in range(out_w):
            patch = x[:, i * stride:i * stride + kh, j * stride:j * stride + kw]   # (C, kh, kw)
            out[:, i, j] = np.tensordot(w, patch, axes=([1, 2, 3], [0, 1, 2]))   # one number per filter
    if b is not None:
        out += np.asarray(b)[:, None, None]
    return out


def pool2d(x: np.ndarray, size: int = 2, stride: int | None = None, mode: str = "max") -> np.ndarray:
    """Max or average pooling of x (C, H, W) over size x size windows."""
    stride = stride or size
    reduce = {"max": np.max, "avg": np.mean}[mode]
    out_h = conv_output_size(x.shape[1], size, 0, stride)
    out_w = conv_output_size(x.shape[2], size, 0, stride)
    out = np.zeros((x.shape[0], out_h, out_w), dtype=np.result_type(x, np.float32))
    for i in range(out_h):
        for j in range(out_w):
            window = x[:, i * stride:i * stride + size, j * stride:j * stride + size]
            out[:, i, j] = reduce(window, axis=(1, 2))
    return out


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(z - z.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def binary_cross_entropy(y: np.ndarray, p: np.ndarray) -> float:
    """-(1/N) sum [y log p + (1 - y) log(1 - p)]"""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def sparse_categorical_cross_entropy(y: np.ndarray, probs: np.ndarray) -> float:
    """-(1/N) sum log p_{i, y_i}, with integer labels y."""
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, None))))
