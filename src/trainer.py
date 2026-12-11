"""Training loop: mini-batch gradient descent with early stopping and checkpoints."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .loss import cross_entropy
from .metrics import accuracy
from .neural_network import NeuralNetwork
from .optimizer import get_optimizer
from .utils import format_seconds


def evaluate_split(model: NeuralNetwork, X: np.ndarray, Y: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Return (loss, accuracy) on a full split."""
    probs = model.predict_proba(X)
    return cross_entropy(probs, Y), accuracy(y, np.argmax(probs, axis=1))


def train(
    model: NeuralNetwork,
    X_train, Y_train, y_train,
    X_val, Y_val, y_val,
    learning_rate: float = 0.1,
    epochs: int = 30,
    batch_size: int = 64,
    seed: int = 42,
    patience: int | None = 5,
    min_delta: float = 1e-4,
    optimizer: str = "sgd",
    momentum: float = 0.9,
    checkpoint_path: str | Path | None = None,
    checkpoint_metadata: dict | None = None,
    verbose: bool = True,
) -> dict:
    """Train `model` in place and return the training history.

    * Each epoch the training set is shuffled with a seeded RNG (reproducible).
    * After each epoch, loss/accuracy are measured on train and validation sets.
    * The parameters with the lowest validation loss are checkpointed and
      restored at the end (best-weight restoration).
    * Early stopping: stop after `patience` epochs without a val-loss
      improvement larger than `min_delta`. `patience=None` disables it.
    """
    opt = get_optimizer(optimizer, learning_rate, momentum)
    rng = np.random.default_rng(seed)
    m = X_train.shape[0]
    history = {k: [] for k in ("epoch", "train_loss", "train_acc", "val_loss", "val_acc", "epoch_time")}
    best = {"val_loss": np.inf, "epoch": 0, "params": model.get_parameters()}
    epochs_without_improvement = 0
    stopped_early = False
    total_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        perm = rng.permutation(m)                      # batch shuffling
        for start in range(0, m, batch_size):
            idx = perm[start:start + batch_size]
            _, cache = model.forward(X_train[idx])     # forward propagation
            grads = model.backward(Y_train[idx], cache)  # backpropagation
            opt.step(model.params, grads)              # gradient descent update

        train_loss, train_acc = evaluate_split(model, X_train, Y_train, y_train)
        val_loss, val_acc = evaluate_split(model, X_val, Y_val, y_val)
        dt = time.perf_counter() - t0
        for k, v in zip(history, (epoch, train_loss, train_acc, val_loss, val_acc, dt)):
            history[k].append(float(v) if k != "epoch" else v)

        improved = val_loss < best["val_loss"] - min_delta
        if improved:
            best.update(val_loss=val_loss, epoch=epoch, params=model.get_parameters())
            epochs_without_improvement = 0
            if checkpoint_path:
                model.save(checkpoint_path, {**(checkpoint_metadata or {}), "best_epoch": epoch,
                                              "val_loss": val_loss, "val_acc": val_acc})
        else:
            epochs_without_improvement += 1

        if verbose:
            flag = " *" if improved else ""
            print(f"Epoch {epoch:3d}/{epochs} | train loss {train_loss:.4f} acc {train_acc:.4f} | "
                  f"val loss {val_loss:.4f} acc {val_acc:.4f} | {format_seconds(dt)}{flag}")

        if not np.isfinite(train_loss):
            raise FloatingPointError("Training diverged (non-finite loss). Try a lower learning rate.")
        if patience is not None and epochs_without_improvement >= patience:
            stopped_early = True
            if verbose:
                print(f"Early stopping: no val-loss improvement for {patience} epochs.")
            break

    model.set_parameters(best["params"])  # best-weight restoration
    total = time.perf_counter() - total_start
    if verbose:
        print(f"Restored best weights from epoch {best['epoch']} (val loss {best['val_loss']:.4f}). "
              f"Total time {format_seconds(total)}")
    history.update(best_epoch=best["epoch"], best_val_loss=float(best["val_loss"]),
                   stopped_early=stopped_early, total_time=total)
    return history
