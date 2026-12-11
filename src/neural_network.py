"""A fully connected neural network implemented from scratch with NumPy.

Conventions (used consistently in code, tests and docs):

* Samples are stored as **rows**: an input batch X has shape (m, 784).
* Layer l has weights W[l] of shape (n_{l-1}, n_l) and bias b[l] of shape (1, n_l).
* Forward pass for a hidden layer:   Z[l] = A[l-1] @ W[l] + b[l];  A[l] = ReLU(Z[l])
* Output layer:                      Z[L] = A[L-1] @ W[L] + b[L];  A[L] = softmax(Z[L])

No autodiff is used anywhere: `backward()` applies the chain rule by hand.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .activations import relu, relu_derivative, softmax
from .loss import cross_entropy, softmax_cross_entropy_gradient


class NeuralNetwork:
    """Multi-layer perceptron: ReLU hidden layers + softmax output."""

    def __init__(self, layer_sizes: list[int], seed: int | None = 42):
        if len(layer_sizes) < 2:
            raise ValueError("Need at least an input and an output layer")
        self.layer_sizes = [int(s) for s in layer_sizes]
        self.num_layers = len(layer_sizes) - 1  # layers that have weights
        self.seed = seed
        self.params: dict[str, np.ndarray] = {}
        self.initialize_parameters(seed)

    # ------------------------------------------------------------------ #
    # Initialization
    # ------------------------------------------------------------------ #
    def initialize_parameters(self, seed: int | None = None) -> None:
        """He initialization: W ~ N(0, 2 / fan_in), b = 0.

        He init keeps the variance of activations roughly constant through
        ReLU layers (ReLU zeroes half its inputs, so variance is doubled to
        compensate), which avoids vanishing/exploding signals at the start.
        """
        rng = np.random.default_rng(seed)
        for l in range(1, self.num_layers + 1):
            fan_in, fan_out = self.layer_sizes[l - 1], self.layer_sizes[l]
            self.params[f"W{l}"] = rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))
            self.params[f"b{l}"] = np.zeros((1, fan_out))

    @property
    def num_parameters(self) -> int:
        return int(sum(p.size for p in self.params.values()))

    def parameter_breakdown(self) -> list[dict]:
        """Per-layer parameter counts: weights = n_in * n_out, biases = n_out."""
        rows = []
        for l in range(1, self.num_layers + 1):
            n_in, n_out = self.layer_sizes[l - 1], self.layer_sizes[l]
            rows.append({
                "layer": l,
                "shape": f"{n_in} -> {n_out}",
                "weights": n_in * n_out,
                "biases": n_out,
                "total": n_in * n_out + n_out,
                "activation": "softmax" if l == self.num_layers else "relu",
            })
        return rows

    # ------------------------------------------------------------------ #
    # Forward propagation
    # ------------------------------------------------------------------ #
    def forward(self, X: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Run the forward pass and keep the intermediate values for backprop.

        Returns:
            probs: (m, 10) class probabilities.
            cache: {"A0": X, "Z1": ..., "A1": ..., ..., "ZL": ..., "AL": probs}
        """
        if X.ndim != 2 or X.shape[1] != self.layer_sizes[0]:
            raise ValueError(f"Expected input of shape (m, {self.layer_sizes[0]}), got {X.shape}")
        cache = {"A0": X}
        A = X
        for l in range(1, self.num_layers + 1):
            Z = A @ self.params[f"W{l}"] + self.params[f"b{l}"]   # weighted sum + bias
            A = softmax(Z) if l == self.num_layers else relu(Z)   # activation
            cache[f"Z{l}"] = Z
            cache[f"A{l}"] = A
        return A, cache

    # ------------------------------------------------------------------ #
    # Backpropagation
    # ------------------------------------------------------------------ #
    def backward(self, y_one_hot: np.ndarray, cache: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Compute dL/dW and dL/db for every layer using the chain rule.

        Output layer (softmax + cross-entropy):  dZ[L] = (A[L] - Y) / m
        For every layer l (going backwards):
            dW[l]   = A[l-1].T @ dZ[l]
            db[l]   = sum over batch of dZ[l]
            dA[l-1] = dZ[l] @ W[l].T
            dZ[l-1] = dA[l-1] * ReLU'(Z[l-1])
        """
        L = self.num_layers
        grads: dict[str, np.ndarray] = {}
        dZ = softmax_cross_entropy_gradient(cache[f"A{L}"], y_one_hot)
        for l in range(L, 0, -1):
            A_prev = cache[f"A{l - 1}"]
            grads[f"W{l}"] = A_prev.T @ dZ
            grads[f"b{l}"] = np.sum(dZ, axis=0, keepdims=True)
            if l > 1:
                dA_prev = dZ @ self.params[f"W{l}"].T
                dZ = dA_prev * relu_derivative(cache[f"Z{l - 1}"])
        return grads

    # ------------------------------------------------------------------ #
    # Convenience
    # ------------------------------------------------------------------ #
    def compute_loss(self, X: np.ndarray, y_one_hot: np.ndarray) -> float:
        probs, _ = self.forward(X)
        return cross_entropy(probs, y_one_hot)

    def predict_proba(self, X: np.ndarray, batch_size: int = 10_000) -> np.ndarray:
        X = np.atleast_2d(X)
        out = [self.forward(X[i:i + batch_size])[0] for i in range(0, len(X), batch_size)]
        return np.vstack(out)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def get_parameters(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.params.items()}

    def set_parameters(self, params: dict[str, np.ndarray]) -> None:
        for k in self.params:
            if params[k].shape != self.params[k].shape:
                raise ValueError(f"Shape mismatch for {k}: {params[k].shape} vs {self.params[k].shape}")
            self.params[k] = params[k].copy()

    # ------------------------------------------------------------------ #
    # Persistence (plain NumPy .npz)
    # ------------------------------------------------------------------ #
    def save(self, path: str | Path, metadata: dict | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"layer_sizes": self.layer_sizes, **(metadata or {})}
        np.savez(path, **self.params, metadata=np.array(json.dumps(meta)))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "NeuralNetwork":
        path = Path(path)
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"]))
            model = cls(meta["layer_sizes"], seed=None)
            model.set_parameters({k: data[k] for k in model.params})
        model.metadata = meta
        return model

    def __repr__(self) -> str:
        arch = " -> ".join(map(str, self.layer_sizes))
        return f"NeuralNetwork({arch}, params={self.num_parameters:,})"
