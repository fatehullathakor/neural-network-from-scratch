import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.dataset import parse_idx, validate_mnist
from src.preprocessing import (flatten_images, normalize_images, one_hot_encode,
                               preprocess_digit_image)


def test_normalize_range():
    x = np.array([[0, 128, 255]], dtype=np.uint8)
    out = normalize_images(x)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [[0, 128 / 255, 1]])


def test_flatten_shape():
    assert flatten_images(np.zeros((5, 28, 28))).shape == (5, 784)


def test_one_hot():
    Y = one_hot_encode(np.array([0, 3, 9]))
    assert Y.shape == (3, 10)
    np.testing.assert_array_equal(Y.sum(axis=1), 1)
    assert Y[1, 3] == 1 and Y[2, 9] == 1
    with pytest.raises(ValueError):
        one_hot_encode(np.array([10]))


def _draw_digit_one(size=280, dark_on_light=False, offset=(0, 0)):
    bg, fg = (255, 0) if dark_on_light else (0, 255)
    img = Image.new("L", (size, size), bg)
    d = ImageDraw.Draw(img)
    ox, oy = offset
    d.line([(60 + ox, 40 + oy), (60 + ox, 200 + oy)], fill=fg, width=18)
    return img


@pytest.mark.parametrize("dark_on_light", [False, True])
def test_user_image_matches_mnist_conventions(dark_on_light):
    out = preprocess_digit_image(_draw_digit_one(dark_on_light=dark_on_light))
    assert out.shape == (28, 28) and out.dtype == np.float32
    assert out.min() >= 0 and out.max() == pytest.approx(1.0)
    # background is black: corners are empty
    assert out[0, 0] == 0 and out[-1, -1] == 0
    # digit fits in a 20 px tall box and is centered by center of mass
    rows = np.where(out.max(axis=1) > 0)[0]
    assert rows[-1] - rows[0] + 1 <= 21
    ys, xs = np.indices(out.shape)
    cy, cx = (ys * out).sum() / out.sum(), (xs * out).sum() / out.sum()
    assert abs(cy - 13.5) < 1.0 and abs(cx - 13.5) < 1.0


def test_position_invariance_of_preprocessing():
    a = preprocess_digit_image(_draw_digit_one(offset=(0, 0)))
    b = preprocess_digit_image(_draw_digit_one(offset=(150, 50)))
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_rgba_canvas_input():
    """streamlit-drawable-canvas returns RGBA with transparent background."""
    arr = np.zeros((280, 280, 4), dtype=np.uint8)
    arr[50:230, 120:150] = [255, 255, 255, 255]  # white stroke, opaque
    out = preprocess_digit_image(arr)
    assert out is not None and out.shape == (28, 28)


def test_blank_image_returns_none():
    assert preprocess_digit_image(np.zeros((100, 100), dtype=np.uint8)) is None
    assert preprocess_digit_image(Image.new("L", (100, 100), 255)) is None


def test_parse_idx_roundtrip(tmp_path):
    import gzip
    arr = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
    header = bytes([0, 0, 0x08, 3]) + b"".join(int(s).to_bytes(4, "big") for s in arr.shape)
    p = tmp_path / "x.gz"
    with gzip.open(p, "wb") as f:
        f.write(header + arr.tobytes())
    np.testing.assert_array_equal(parse_idx(p), arr)


def test_parse_idx_rejects_bad_magic(tmp_path):
    import gzip
    p = tmp_path / "bad.gz"
    with gzip.open(p, "wb") as f:
        f.write(bytes([1, 2, 3, 4]))
    with pytest.raises(ValueError):
        parse_idx(p)


def test_validate_mnist_rejects_wrong_shapes():
    with pytest.raises(ValueError):
        validate_mnist(np.zeros((10, 28, 28), np.uint8), np.zeros(10, np.uint8),
                       np.zeros((10, 28, 28), np.uint8), np.zeros(10, np.uint8))


def test_transparent_png_with_black_ink():
    arr = np.zeros((200, 200, 4), dtype=np.uint8)
    arr[40:160, 90:110] = [0, 0, 0, 255]  # black ink, transparent elsewhere
    out = preprocess_digit_image(Image.fromarray(arr, "RGBA"))
    assert out is not None and out[0, 0] == 0 and out.max() == pytest.approx(1.0)


def test_opaque_canvas_with_black_background():
    arr = np.zeros((280, 280, 4), dtype=np.uint8)
    arr[..., 3] = 255
    arr[50:230, 120:150, :3] = 255
    assert preprocess_digit_image(arr) is not None
