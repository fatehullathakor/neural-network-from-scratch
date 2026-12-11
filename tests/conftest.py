import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def toy_batch(rng):
    """Small random batch: 8 samples, 784 features, one-hot labels."""
    X = rng.random((8, 784))
    y = rng.integers(0, 10, size=8)
    Y = np.eye(10)[y]
    return X, Y, y
