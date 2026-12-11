"""Preprocessing for MNIST arrays and for user-drawn / uploaded images.

MNIST conventions (from the original dataset description):
  * white digit (high values) on a black background (0),
  * the digit is size-normalized to fit a 20x20 box, preserving aspect ratio,
  * then centered in a 28x28 image by its center of mass.
User images are transformed the same way so the network sees familiar inputs.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps


def normalize_images(x: np.ndarray) -> np.ndarray:
    """Scale uint8 pixels [0, 255] to float32 [0, 1]."""
    return x.astype(np.float32) / 255.0


def flatten_images(x: np.ndarray) -> np.ndarray:
    """(m, 28, 28) -> (m, 784)."""
    return x.reshape(len(x), -1)


def one_hot_encode(y: np.ndarray, num_classes: int = 10) -> np.ndarray:
    """Integer labels (m,) -> one-hot matrix (m, num_classes)."""
    y = np.asarray(y, dtype=np.int64)
    if y.ndim != 1:
        raise ValueError("labels must be a 1-D array")
    if y.size and (y.min() < 0 or y.max() >= num_classes):
        raise ValueError("label out of range")
    out = np.zeros((y.size, num_classes), dtype=np.float32)
    out[np.arange(y.size), y] = 1.0
    return out


# --------------------------------------------------------------------------- #
# User images -> MNIST-style 28x28
# --------------------------------------------------------------------------- #
def _to_grayscale_array(image) -> np.ndarray:
    """Accept a PIL image or an array (H, W), (H, W, 3) or (H, W, 4) and return
    a float array in [0, 255] with the digit bright on a dark background.

    Images with transparency (e.g. a drawing canvas with a transparent
    background, or a PNG with ink on a transparent layer): the alpha channel
    marks where something was drawn, so it is used as the stroke intensity.
    """
    if isinstance(image, Image.Image):
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
            arr = np.asarray(image.convert("RGBA"), dtype=np.float32)
        else:
            arr = np.asarray(ImageOps.grayscale(image.convert("RGB")), dtype=np.float32)
    else:
        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim == 2 and 0 < arr.max() <= 1.0:
            arr = arr * 255.0

    if arr.ndim == 3:
        if arr.shape[2] == 4 and arr[..., 3].min() < 255:
            return arr[..., 3].copy()  # alpha = ink, already bright-on-dark
        arr = arr[..., :3].mean(axis=2)

    # Decide polarity from the border: MNIST background is black.
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    if border.mean() > 127:
        arr = 255.0 - arr
    return arr


def preprocess_digit_image(image, threshold: float = 30.0) -> np.ndarray | None:
    """Convert any drawn/uploaded digit image to a (28, 28) float array in [0, 1].

    Steps: grayscale -> invert if needed -> crop to bounding box ->
    resize longest side to 20 px (keep aspect) -> paste into 28x28 ->
    shift so the center of mass is at the image center.

    Returns None if the image is blank.
    """
    arr = _to_grayscale_array(image)
    arr[arr < threshold] = 0.0  # remove faint noise / anti-aliasing specks
    rows = np.where(arr.max(axis=1) > 0)[0]
    cols = np.where(arr.max(axis=0) > 0)[0]
    if rows.size == 0 or cols.size == 0:
        return None
    cropped = arr[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]

    h, w = cropped.shape
    scale = 20.0 / max(h, w)
    new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
    digit = Image.fromarray(cropped.astype(np.uint8)).resize((new_w, new_h), Image.LANCZOS)
    digit = np.asarray(digit, dtype=np.float32)

    canvas = np.zeros((28, 28), dtype=np.float32)
    top, left = (28 - new_h) // 2, (28 - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = digit

    # Center of mass shift (integer pixels), as in the original MNIST pipeline.
    total = canvas.sum()
    if total > 0:
        ys, xs = np.indices(canvas.shape)
        cy, cx = (ys * canvas).sum() / total, (xs * canvas).sum() / total
        shift_y, shift_x = int(round(13.5 - cy)), int(round(13.5 - cx))
        canvas = _shift(canvas, shift_y, shift_x)

    canvas = np.clip(canvas, 0, 255)
    if canvas.max() > 0:
        canvas = canvas / canvas.max()  # use full [0, 1] range like MNIST strokes
    return canvas.astype(np.float32)


def _shift(img: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Shift an image by (dy, dx) pixels, filling with zeros (no wrap-around)."""
    out = np.zeros_like(img)
    h, w = img.shape
    src_y = slice(max(0, -dy), min(h, h - dy))
    dst_y = slice(max(0, dy), min(h, h + dy))
    src_x = slice(max(0, -dx), min(w, w - dx))
    dst_x = slice(max(0, dx), min(w, w + dx))
    out[dst_y, dst_x] = img[src_y, src_x]
    return out
