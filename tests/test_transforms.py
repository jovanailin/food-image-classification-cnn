import numpy as np
import torch
import torch.nn.functional as F

from food_cnn.transforms import (dilate, erode, flip_horizontal, gaussian_blur, gaussian_kernel,
                                 resize_bilinear, rotate, shear, to_grayscale, warp)

RNG = np.random.default_rng(0)


def test_grayscale_weights():
    img = np.zeros((1, 3, 3), dtype=np.uint8)
    img[0, 0, 0] = img[0, 1, 1] = img[0, 2, 2] = 100
    np.testing.assert_allclose(to_grayscale(img)[0], [29.89, 58.70, 11.40])


def test_resize_bilinear_matches_torch():
    img = RNG.random((13, 17, 3))
    for out_h, out_w in ((26, 34), (7, 9), (13, 5)):
        ours = resize_bilinear(img, out_h, out_w)
        ref = F.interpolate(torch.tensor(img).permute(2, 0, 1)[None], size=(out_h, out_w),
                            mode="bilinear", align_corners=False)[0].permute(1, 2, 0).numpy()
        np.testing.assert_allclose(ours, ref, atol=1e-12)


def test_resize_bilinear_by_hand():
    img = np.array([[0.0, 10.0], [20.0, 30.0]])
    out = resize_bilinear(img, 4, 4)
    # second output pixel of the first row sits a quarter of the way from 0 to 10
    assert np.isclose(out[0, 1], 2.5) and np.isclose(out[1, 1], 7.5)
    assert out[0, 0] == 0 and out[3, 3] == 30


def test_rotation_by_90_degrees_is_np_rot90():
    img = RNG.integers(0, 255, size=(9, 9, 3), dtype=np.uint8)
    np.testing.assert_array_equal(rotate(img, 90, "nearest"), np.rot90(img, 1))
    np.testing.assert_array_equal(rotate(img, 180, "nearest"), np.rot90(img, 2))
    np.testing.assert_array_equal(rotate(img, -90, "nearest"), np.rot90(img, -1))
    np.testing.assert_array_equal(rotate(img, 0), img)


def test_flip_horizontal():
    img = RNG.integers(0, 255, size=(5, 8), dtype=np.uint8)
    np.testing.assert_array_equal(flip_horizontal(img), img[:, ::-1])


def test_shear_moves_rows_proportionally_to_height():
    img = np.zeros((11, 11))
    img[0, 5] = 1.0               # top row, centre column: y = +5, x = 0
    out = shear(img, shx=0.4)     # x' = x + 0.4 * y = 2, so two columns to the right
    assert out[0, 7] == 1.0 and out.sum() == 1.0
    np.testing.assert_array_equal(shear(img, 0.0), img)


def test_erosion_and_dilation_on_a_square():
    a = np.zeros((9, 9), dtype=np.uint8)
    a[2:7, 2:7] = 1                                    # 5 x 5 square
    assert erode(a).sum() == 9 and erode(a)[3:6, 3:6].all()
    assert dilate(a).sum() == 49 and dilate(a)[1:8, 1:8].all()
    np.testing.assert_array_equal(dilate(a), 1 - erode(1 - a))   # duality


def test_gaussian_kernel_and_blur():
    k = gaussian_kernel(5, 1.0)
    assert np.isclose(k.sum(), 1) and k.argmax() == 12 and np.allclose(k, k.T)
    assert np.allclose(k, k[::-1, ::-1])
    flat = np.full((10, 12, 3), 77, dtype=np.uint8)
    np.testing.assert_array_equal(gaussian_blur(flat), flat)
    noisy = RNG.normal(size=(30, 30))
    assert gaussian_blur(noisy, 5, 1.5).std() < noisy.std() / 2


def test_warp_offset_shifts_right_and_up():
    img = np.zeros((7, 7))
    img[3, 3] = 1.0
    out = warp(img, np.eye(2), "nearest", offset=(2, 1))
    assert out[2, 5] == 1.0 and out.sum() == 1.0
