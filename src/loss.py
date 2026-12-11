"""Categorical cross-entropy loss, implemented manually."""
from __future__ import annotations

import numpy as np

EPSILON = 1e-12  # keeps log() away from log(0) = -inf


def cross_entropy(probs: np.ndarray, y_one_hot: np.ndarray) -> float:
    """Mean categorical cross-entropy.

    L = -(1/m) * sum_i sum_k y_ik * log(p_ik)

    Args:
        probs: softmax outputs, shape (m, K); rows sum to 1.
        y_one_hot: one-hot targets, shape (m, K).
    """
    m = probs.shape[0]
    clipped = np.clip(probs, EPSILON, 1.0)
    return float(-np.sum(y_one_hot * np.log(clipped)) / m)


def softmax_cross_entropy_gradient(probs: np.ndarray, y_one_hot: np.ndarray) -> np.ndarray:
    """Gradient of the mean loss w.r.t. the output logits Z.

    Combining softmax and cross-entropy gives the famously simple result
        dL/dZ = (P - Y) / m
    (derivation in docs/mathematics.md).
    """
    m = probs.shape[0]
    return (probs - y_one_hot) / m
