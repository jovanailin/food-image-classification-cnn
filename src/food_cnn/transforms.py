"""Image transformations from the thesis, written from their formulas in NumPy.

Images are arrays of shape (H, W) or (H, W, C). Geometric transformations work in
coordinates centred on the image, with x to the right and y up, so that the matrices
below read as in a maths textbook:

    rotation by theta   [x', y'] = [[cos t, -sin t], [sin t, cos t]] [x, y]   (counter-clockwise)
    horizontal flip     x' = -x,  y' = y
    horizontal shear    x' = x + sh_x * y,  y' = y                            (positive leans right)
    affine map          [x', y'] = A [x, y] + t                               (any 2x2 A, shift t)

Every output pixel is filled by mapping it back with the inverse matrix and reading the
input there (nearest neighbour or bilinear). Pixels that map outside the image get `fill`.
"""

from __future__ import annotations

import numpy as np

from .ops import conv2d

GRAY_WEIGHTS = (0.2989, 0.5870, 0.1140)


def to_grayscale(img: np.ndarray) -> np.ndarray:
    """I = 0.2989 R + 0.5870 G + 0.1140 B, as float."""
    return img[..., :3].astype(np.float64) @ np.array(GRAY_WEIGHTS)


def _as_float(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float64)


def _restore_dtype(out: np.ndarray, like: np.ndarray) -> np.ndarray:
    if np.issubdtype(like.dtype, np.integer):
        return np.clip(np.rint(out), 0, np.iinfo(like.dtype).max).astype(like.dtype)
    return out.astype(like.dtype)


def bilinear_sample(img: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Read img at fractional positions with bilinear interpolation:

        I = (1-a)(1-b) I00 + a(1-b) I10 + (1-a) b I01 + a b I11

    where a and b are the fractional parts of the column and row positions.
    Positions are clamped to the image.
    """
    h, w = img.shape[:2]
    r = np.clip(rows, 0, h - 1)
    c = np.clip(cols, 0, w - 1)
    r0, c0 = np.floor(r).astype(int), np.floor(c).astype(int)
    r1, c1 = np.minimum(r0 + 1, h - 1), np.minimum(c0 + 1, w - 1)
    a, b = c - c0, r - r0
    if img.ndim == 3:
        a, b = a[..., None], b[..., None]
    f = _as_float(img)
    return ((1 - a) * (1 - b) * f[r0, c0] + a * (1 - b) * f[r0, c1]
            + (1 - a) * b * f[r1, c0] + a * b * f[r1, c1])


def resize_bilinear(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Resize with bilinear interpolation. Output pixel centres are mapped to input
    coordinates with src = (dst + 0.5) * (in / out) - 0.5 (no anti-aliasing)."""
    h, w = img.shape[:2]
    rows = (np.arange(out_h) + 0.5) * (h / out_h) - 0.5
    cols = (np.arange(out_w) + 0.5) * (w / out_w) - 0.5
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    return _restore_dtype(bilinear_sample(img, rr, cc), img)


def warp(img: np.ndarray, matrix: np.ndarray, interpolation: str = "bilinear", fill: float = 0,
         offset: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """Apply the affine map p' = A p + t to an image: A is a 2x2 matrix acting about the
    image centre (y up) and t = `offset` a shift (x right, y up) in pixels."""
    h, w = img.shape[:2]
    cy, cx = (h - 1) / 2, (w - 1) / 2
    rr, cc = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    out_xy = np.stack([cc - cx - offset[0], cy - rr - offset[1]])   # p' - t, as (x, y)
    src_x, src_y = np.tensordot(np.linalg.inv(matrix), out_xy, axes=1)
    src_c, src_r = src_x + cx, cy - src_y                        # back to column / row
    inside = (src_r > -0.5) & (src_r < h - 0.5) & (src_c > -0.5) & (src_c < w - 0.5)
    if interpolation == "nearest":
        out = _as_float(img)[np.clip(np.rint(src_r).astype(int), 0, h - 1),
                             np.clip(np.rint(src_c).astype(int), 0, w - 1)]
    else:
        out = bilinear_sample(img, src_r, src_c)
    mask = inside if img.ndim == 2 else inside[..., None]
    return _restore_dtype(np.where(mask, out, fill), img)


def rotation_matrix(degrees: float) -> np.ndarray:
    t = np.deg2rad(degrees)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def rotate(img: np.ndarray, degrees: float, interpolation: str = "bilinear", fill: float = 0) -> np.ndarray:
    """Rotate counter-clockwise by `degrees` about the centre. The image keeps its size."""
    return warp(img, rotation_matrix(degrees), interpolation, fill)


def flip_horizontal(img: np.ndarray) -> np.ndarray:
    """x' = -x: left and right swap."""
    return warp(img, np.array([[-1.0, 0.0], [0.0, 1.0]]), "nearest")


def shear(img: np.ndarray, shx: float = 0.0, shy: float = 0.0, fill: float = 0) -> np.ndarray:
    """Horizontal shear x' = x + shx * y and / or vertical shear y' = y + shy * x."""
    matrix = np.array([[1.0, shx], [0.0, 1.0]]) @ np.array([[1.0, 0.0], [shy, 1.0]])
    return warp(img, matrix, "bilinear", fill)


def _window_reduce(img: np.ndarray, size: int, reduce, pad_value: float) -> np.ndarray:
    p = size // 2
    pad = ((p, p), (p, p)) + (((0, 0),) if img.ndim == 3 else ())
    padded = np.pad(_as_float(img), pad, constant_values=pad_value)
    h, w = img.shape[:2]
    out = np.full(_as_float(img).shape, pad_value)
    for u in range(size):
        for v in range(size):
            out = reduce(out, padded[u:u + h, v:v + w])
    return out


def erode(img: np.ndarray, size: int = 3) -> np.ndarray:
    """Erosion with a size x size square structuring element B. For a binary image A,
    E(A, B) = {z : B shifted to z lies inside A}; for grey levels it is the minimum
    over the window. Objects shrink and small bright specks disappear."""
    return _restore_dtype(_window_reduce(img, size, np.minimum, np.inf), img)


def dilate(img: np.ndarray, size: int = 3) -> np.ndarray:
    """Dilation: D(A, B) = {z : B shifted to z touches A}; for grey levels the maximum
    over the window. Objects grow and small gaps close."""
    return _restore_dtype(_window_reduce(img, size, np.maximum, -np.inf), img)


def gaussian_kernel(size: int = 5, sigma: float = 1.0) -> np.ndarray:
    """G(x, y) = exp(-(x^2 + y^2) / (2 sigma^2)) / (2 pi sigma^2) on a size x size grid,
    rescaled to sum to 1 (the grid cuts off the tails)."""
    r = np.arange(size) - (size - 1) / 2
    xx, yy = np.meshgrid(r, r)
    g = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2)) / (2 * np.pi * sigma ** 2)
    return g / g.sum()


def gaussian_blur(img: np.ndarray, size: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Convolve every channel with a Gaussian kernel (edges repeated outward)."""
    k = gaussian_kernel(size, sigma)
    p = size // 2
    f = _as_float(img)
    chans = f[None] if f.ndim == 2 else np.moveaxis(f, -1, 0)
    padded = np.pad(chans, ((0, 0), (p, p), (p, p)), mode="edge")
    out = np.stack([conv2d(ch[None], k[None, None])[0] for ch in padded])
    out = out[0] if f.ndim == 2 else np.moveaxis(out, 0, -1)
    return _restore_dtype(out, img)
