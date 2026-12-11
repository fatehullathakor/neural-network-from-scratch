"""MNIST download, validation, caching, parsing and splitting.

The original MNIST files (IDX format, gzipped) are downloaded from public
mirrors of Yann LeCun's original distribution, verified with MD5 checksums,
parsed manually and cached as a single compressed .npz for fast reloads.
"""
from __future__ import annotations

import gzip
import hashlib
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from .preprocessing import normalize_images, one_hot_encode

# Mirrors of the original MNIST distribution (yann.lecun.com is often rate-limited).
MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "http://yann.lecun.com/exdb/mnist/",
]

# Official file names and their well-known MD5 checksums.
FILES = {
    "train_images": ("train-images-idx3-ubyte.gz", "f68b3c2dcbeaaa9fbdd348bbdeb94873"),
    "train_labels": ("train-labels-idx1-ubyte.gz", "d53e105ee54ea40749a09fcbcd1e9432"),
    "test_images": ("t10k-images-idx3-ubyte.gz", "9fb629c4189551a2d022fa330f9573f3"),
    "test_labels": ("t10k-labels-idx1-ubyte.gz", "ec29112dd5afa0611ce80d1b7f02629c"),
}

EXPECTED_COUNTS = {"train": 60_000, "test": 10_000}
CACHE_NAME = "mnist.npz"


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_mnist(data_dir: Path, verbose: bool = True) -> dict[str, Path]:
    """Download the four MNIST files (skips files that are already valid)."""
    raw_dir = Path(data_dir) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key, (fname, md5) in FILES.items():
        dest = raw_dir / fname
        if dest.exists() and _md5(dest) == md5:
            paths[key] = dest
            continue
        last_error = None
        for mirror in MIRRORS:
            url = mirror + fname
            try:
                if verbose:
                    print(f"Downloading {url}")
                tmp = dest.with_suffix(".part")
                req = urllib.request.Request(url, headers={"User-Agent": "nn-from-scratch/1.0"})
                with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                    shutil.copyfileobj(r, f)
                if _md5(tmp) != md5:
                    tmp.unlink(missing_ok=True)
                    raise ValueError(f"Checksum mismatch for {fname} from {mirror}")
                tmp.replace(dest)
                paths[key] = dest
                break
            except Exception as e:  # try next mirror
                last_error = e
                if verbose:
                    print(f"  failed: {e}")
        else:
            raise RuntimeError(
                f"Could not download {fname} from any mirror. Last error: {last_error}. "
                f"You can place the original file manually in {raw_dir}."
            )
    return paths


def parse_idx(path: Path) -> np.ndarray:
    """Parse an IDX file (the binary format MNIST is distributed in).

    Header: 2 zero bytes, 1 byte dtype code (0x08 = uint8), 1 byte ndim,
    then ndim big-endian int32 dimension sizes, then the raw data.
    """
    with gzip.open(path, "rb") as f:
        data = f.read()
    if data[0] != 0 or data[1] != 0:
        raise ValueError(f"{path} is not a valid IDX file (bad magic number)")
    if data[2] != 0x08:
        raise ValueError(f"{path}: unsupported IDX dtype code {data[2]:#x}")
    ndim = data[3]
    shape = tuple(int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim))
    arr = np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim)
    if arr.size != int(np.prod(shape)):
        raise ValueError(f"{path}: expected {np.prod(shape)} values, found {arr.size}")
    return arr.reshape(shape)


def validate_mnist(x_train, y_train, x_test, y_test) -> None:
    """Sanity-check the raw arrays; raises ValueError on any problem."""
    checks = [
        (x_train.shape == (60_000, 28, 28), f"x_train shape {x_train.shape}"),
        (y_train.shape == (60_000,), f"y_train shape {y_train.shape}"),
        (x_test.shape == (10_000, 28, 28), f"x_test shape {x_test.shape}"),
        (y_test.shape == (10_000,), f"y_test shape {y_test.shape}"),
        (x_train.dtype == np.uint8 and x_test.dtype == np.uint8, "image dtype must be uint8"),
        (set(np.unique(y_train)) == set(range(10)), "train labels must be 0-9"),
        (set(np.unique(y_test)) == set(range(10)), "test labels must be 0-9"),
    ]
    errors = [msg for ok, msg in checks if not ok]
    if errors:
        raise ValueError("MNIST validation failed: " + "; ".join(errors))


def load_mnist_raw(data_dir: Path, verbose: bool = True):
    """Return (x_train, y_train, x_test, y_test) as uint8 arrays, using the cache."""
    data_dir = Path(data_dir)
    cache = data_dir / CACHE_NAME
    if cache.exists():
        with np.load(cache) as d:
            arrays = d["x_train"], d["y_train"], d["x_test"], d["y_test"]
        validate_mnist(*arrays)
        return arrays
    paths = download_mnist(data_dir, verbose=verbose)
    arrays = (
        parse_idx(paths["train_images"]),
        parse_idx(paths["train_labels"]),
        parse_idx(paths["test_images"]),
        parse_idx(paths["test_labels"]),
    )
    validate_mnist(*arrays)
    np.savez_compressed(cache, x_train=arrays[0], y_train=arrays[1], x_test=arrays[2], y_test=arrays[3])
    if verbose:
        print(f"Cached MNIST to {cache}")
    return arrays


@dataclass
class MNISTData:
    """Preprocessed, split dataset ready for the network."""

    X_train: np.ndarray   # (m_train, 784) float32 in [0, 1]
    y_train: np.ndarray   # (m_train,) int labels
    Y_train: np.ndarray   # (m_train, 10) one-hot
    X_val: np.ndarray
    y_val: np.ndarray
    Y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    Y_test: np.ndarray

    def summary(self) -> dict:
        return {
            "train": len(self.X_train),
            "validation": len(self.X_val),
            "test": len(self.X_test),
            "features": self.X_train.shape[1],
            "classes": self.Y_train.shape[1],
        }


def load_mnist(data_dir: Path, val_size: int = 6_000, seed: int = 42,
               train_subset: int | None = None, verbose: bool = True) -> MNISTData:
    """Load, normalize, flatten, one-hot encode and split MNIST.

    The validation set is a stratified, seeded split of the *official training
    set only*. The official 10k test set is never used for training,
    model selection or early stopping (no data leakage).
    """
    x_train, y_train, x_test, y_test = load_mnist_raw(data_dir, verbose=verbose)

    X_tr, X_val, y_tr, y_val = train_test_split(
        x_train, y_train, test_size=val_size, random_state=seed, stratify=y_train
    )
    if train_subset is not None and train_subset < len(X_tr):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X_tr), size=train_subset, replace=False)
        X_tr, y_tr = X_tr[idx], y_tr[idx]

    prep = lambda x: normalize_images(x).reshape(len(x), -1)  # noqa: E731
    return MNISTData(
        X_train=prep(X_tr), y_train=y_tr.astype(np.int64), Y_train=one_hot_encode(y_tr),
        X_val=prep(X_val), y_val=y_val.astype(np.int64), Y_val=one_hot_encode(y_val),
        X_test=prep(x_test), y_test=y_test.astype(np.int64), Y_test=one_hot_encode(y_test),
    )
