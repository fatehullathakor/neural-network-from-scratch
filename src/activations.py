"""Activation functions and their derivatives, written with plain NumPy.

Shapes: every function works element-wise (ReLU) or row-wise (softmax) on a
matrix of shape (batch_size, n_units).
"""
from __future__ import annotations

import numpy as np


def relu(z: np.ndarray) -> np.ndarray:
    """ReLU(z) = max(0, z), applied element-wise."""
    return np.maximum(0.0, z)


def relu_derivative(z: np.ndarray) -> np.ndarray:
    """dReLU/dz = 1 if z > 0 else 0.

    The derivative is undefined at exactly 0; we use 0 there (the common
    convention, also used by major frameworks).
    """
    return (z > 0).astype(z.dtype)


def softmax(z: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis.

    softmax(z)_k = exp(z_k) / sum_j exp(z_j)

    Subtracting max(z) from every logit does not change the result
    (the factor exp(-max) cancels in numerator and denominator) but keeps
    exp() from overflowing for large logits.
    """
    shifted = z - np.max(z, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


ACTIVATIONS = {"relu": relu}
DERIVATIVES = {"relu": relu_derivative}
