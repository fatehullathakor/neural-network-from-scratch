"""Parameter update rules (manual gradient descent).

`SGD` is the baseline used for every reported result: plain (mini-batch)
gradient descent,  theta <- theta - lr * dL/dtheta.

`Momentum` is an optional, separate extension and is never used unless
explicitly selected with `--optimizer momentum`.
"""
from __future__ import annotations

import numpy as np


class SGD:
    """Vanilla gradient descent. With mini-batches this is mini-batch GD."""

    def __init__(self, learning_rate: float = 0.1):
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        self.learning_rate = learning_rate

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        """Update parameters in place."""
        for key in params:
            params[key] -= self.learning_rate * grads[key]


class Momentum(SGD):
    """Optional: gradient descent with classical momentum.

    v <- beta * v - lr * grad ;  theta <- theta + v
    """

    def __init__(self, learning_rate: float = 0.05, beta: float = 0.9):
        super().__init__(learning_rate)
        self.beta = beta
        self.velocity: dict[str, np.ndarray] = {}

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        for key in params:
            if key not in self.velocity:
                self.velocity[key] = np.zeros_like(params[key])
            self.velocity[key] = self.beta * self.velocity[key] - self.learning_rate * grads[key]
            params[key] += self.velocity[key]


def get_optimizer(name: str, learning_rate: float, momentum: float = 0.9) -> SGD:
    name = name.lower()
    if name == "sgd":
        return SGD(learning_rate)
    if name == "momentum":
        return Momentum(learning_rate, momentum)
    raise ValueError(f"Unknown optimizer '{name}' (choose 'sgd' or 'momentum')")
