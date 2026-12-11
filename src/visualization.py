"""Matplotlib / Seaborn figures. Every function plots data it is given;
nothing here invents numbers."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

PALETTE = {"train": "#2563eb", "val": "#f97316", "baseline": "#94a3b8", "improved": "#7c3aed",
           "good": "#16a34a", "bad": "#dc2626"}
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False})


def _save(fig, path: str | Path | None):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
    return fig


def plot_sample_images(images, labels, n=24, cols=8, path=None, title="Sample MNIST digits", seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(images), size=n, replace=False)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.3, rows * 1.5))
    for ax, i in zip(axes.flat, idx):
        ax.imshow(images[i].reshape(28, 28), cmap="gray")
        ax.set_title(f"label {labels[i]}", fontsize=9)
        ax.axis("off")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle(title, fontsize=13, weight="bold")
    return _save(fig, path)


def plot_class_distribution(splits: dict[str, np.ndarray], path=None):
    """splits: {"train": y_train, "validation": y_val, "test": y_test}"""
    fig, ax = plt.subplots(figsize=(9, 4))
    width = 0.8 / len(splits)
    colors = ["#2563eb", "#f97316", "#16a34a", "#7c3aed"]
    for i, (name, y) in enumerate(splits.items()):
        counts = np.bincount(y, minlength=10)
        ax.bar(np.arange(10) + (i - (len(splits) - 1) / 2) * width, counts, width,
               label=f"{name} (n={len(y):,})", color=colors[i % 4])
    ax.set_xticks(range(10))
    ax.set_xlabel("Digit")
    ax.set_ylabel("Number of images")
    ax.set_title("Class distribution per split", weight="bold")
    ax.legend()
    return _save(fig, path)


def plot_architecture(layer_sizes: list[int], path=None, title=None, max_drawn=12):
    """Draw a neuron/connection diagram; large layers are drawn truncated with '...'."""
    fig, ax = plt.subplots(figsize=(2.6 * len(layer_sizes) + 1, 6))
    ax.axis("off")
    xs = np.linspace(0, 1, len(layer_sizes))
    positions = []
    for li, (x, n) in enumerate(zip(xs, layer_sizes)):
        shown = min(n, max_drawn)
        ys = np.linspace(0.12, 0.88, shown) if shown > 1 else np.array([0.5])
        positions.append((x, ys, n > shown))
    for (x0, ys0, _), (x1, ys1, _) in zip(positions[:-1], positions[1:]):
        for y0 in ys0:
            for y1 in ys1:
                ax.plot([x0, x1], [y0, y1], color="#cbd5e1", lw=0.4, zorder=1)
    names = ["Input"] + [f"Hidden {i}" for i in range(1, len(layer_sizes) - 1)] + ["Output"]
    acts = ["pixels / 255"] + ["ReLU"] * (len(layer_sizes) - 2) + ["Softmax"]
    colors = ["#2563eb"] + ["#7c3aed"] * (len(layer_sizes) - 2) + ["#f97316"]
    for li, ((x, ys, truncated), n) in enumerate(zip(positions, layer_sizes)):
        if truncated:
            mid = len(ys) // 2
            ys_draw = np.delete(ys, mid)
            ax.text(x, ys[mid], "⋮", ha="center", va="center", fontsize=16, color="#475569")
        else:
            ys_draw = ys
        ax.scatter([x] * len(ys_draw), ys_draw, s=160, color=colors[li], edgecolor="white", zorder=3)
        ax.text(x, 0.97, names[li], ha="center", fontsize=11, weight="bold")
        ax.text(x, 0.02, f"{n} neurons\n{acts[li]}", ha="center", va="bottom", fontsize=9, color="#334155")
    for li in range(1, len(layer_sizes)):
        n_in, n_out = layer_sizes[li - 1], layer_sizes[li]
        ax.text((xs[li - 1] + xs[li]) / 2, 0.92, f"W{li}: {n_in}×{n_out}\n+ b{li}: {n_out}",
                ha="center", fontsize=8, color="#475569",
                bbox=dict(boxstyle="round", fc="white", ec="#e2e8f0"))
    total = sum(layer_sizes[i] * layer_sizes[i + 1] + layer_sizes[i + 1] for i in range(len(layer_sizes) - 1))
    ax.set_title(title or f"Architecture {' → '.join(map(str, layer_sizes))}  ({total:,} trainable parameters)",
                 weight="bold")
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(-0.02, 1.02)
    return _save(fig, path)


def plot_training_curves(history: dict, path=None, title="Training history"):
    epochs = history["epoch"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    a1.plot(epochs, history["train_loss"], "o-", ms=3, color=PALETTE["train"], label="Training loss")
    a1.plot(epochs, history["val_loss"], "o-", ms=3, color=PALETTE["val"], label="Validation loss")
    a2.plot(epochs, np.array(history["train_acc"]) * 100, "o-", ms=3, color=PALETTE["train"], label="Training accuracy")
    a2.plot(epochs, np.array(history["val_acc"]) * 100, "o-", ms=3, color=PALETTE["val"], label="Validation accuracy")
    best = history.get("best_epoch")
    for ax in (a1, a2):
        if best:
            ax.axvline(best, ls="--", color="#64748b", lw=1, label=f"Best epoch ({best})")
        ax.set_xlabel("Epoch")
        ax.legend()
    a1.set_ylabel("Cross-entropy loss")
    a1.set_title("Loss vs. epochs", weight="bold")
    a2.set_ylabel("Accuracy (%)")
    a2.set_title("Accuracy vs. epochs", weight="bold")
    fig.suptitle(title, fontsize=13, weight="bold")
    fig.tight_layout()
    return _save(fig, path)


def plot_confusion_matrix(cm, path=None, title="Confusion matrix (test set)", normalize=False):
    cm = np.asarray(cm)
    data = cm / cm.sum(axis=1, keepdims=True) if normalize else cm
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    sns.heatmap(data, annot=True, fmt=".2f" if normalize else "d", cmap="Blues", cbar=True, ax=ax,
                annot_kws={"fontsize": 8}, linewidths=0.5, linecolor="white", square=True)
    ax.set_xlabel("Predicted digit")
    ax.set_ylabel("True digit")
    ax.set_title(title, weight="bold")
    return _save(fig, path)


def plot_per_class_metrics(report: dict, path=None, title="Per-class performance (test set)"):
    classes = list(report["per_class"].keys())
    metrics = ["precision", "recall", "f1"]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    width = 0.27
    for i, (m, c) in enumerate(zip(metrics, ["#2563eb", "#f97316", "#7c3aed"])):
        vals = [report["per_class"][k][m] * 100 for k in classes]
        ax.bar(np.arange(10) + (i - 1) * width, vals, width, label=m.capitalize() if m != "f1" else "F1-score", color=c)
    lo = min(report["per_class"][k][m] for k in classes for m in metrics) * 100
    ax.set_ylim(max(0, lo - 5), 100.5)
    ax.set_xticks(range(10))
    ax.set_xlabel("Digit")
    ax.set_ylabel("Score (%)")
    ax.set_title(title, weight="bold")
    ax.legend(loc="lower right")
    return _save(fig, path)


def plot_predictions(images, y_true, y_pred, confidences, path=None, n=20, cols=10, title="Predictions", seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(images), size=min(n, len(images)), replace=False)
    rows = int(np.ceil(len(idx) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.35, rows * 1.7), squeeze=False)
    for ax, i in zip(axes.flat, idx):
        ok = y_true[i] == y_pred[i]
        ax.imshow(images[i].reshape(28, 28), cmap="gray")
        ax.set_title(f"pred {y_pred[i]} ({confidences[i]:.0%})\ntrue {y_true[i]}", fontsize=8,
                     color=PALETTE["good"] if ok else PALETTE["bad"])
        ax.axis("off")
    for ax in list(axes.flat)[len(idx):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=13, weight="bold")
    fig.tight_layout()
    return _save(fig, path)


def plot_model_comparison(results: dict[str, dict], path=None):
    """results: {name: {"test_accuracy":..., "macro_f1":..., "test_loss":..., "parameters":...}}"""
    names = list(results)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    specs = [("test_accuracy", "Test accuracy (%)", 100), ("macro_f1", "Macro F1 (%)", 100), ("test_loss", "Test loss", 1)]
    colors = [PALETTE.get(n, "#64748b") for n in names]
    for ax, (key, label, scale) in zip(axes, specs):
        vals = [results[n][key] * scale for n in names]
        bars = ax.bar(names, vals, color=colors)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}" if scale == 100 else f"{v:.4f}",
                    ha="center", va="bottom", fontsize=10, weight="bold")
        ax.set_title(label, weight="bold")
        if scale == 100:
            ax.set_ylim(min(vals) - 5, 100)
    params = ", ".join(f"{n}: {results[n]['parameters']:,} params" for n in names)
    fig.suptitle(f"Baseline vs. improved network ({params})", fontsize=12, weight="bold")
    fig.tight_layout()
    return _save(fig, path)


def plot_history_comparison(histories: dict[str, dict], path=None):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    for name, h in histories.items():
        c = PALETTE.get(name, None)
        a1.plot(h["epoch"], h["val_loss"], "o-", ms=3, color=c, label=f"{name} (val)")
        a1.plot(h["epoch"], h["train_loss"], "--", color=c, alpha=0.6, label=f"{name} (train)")
        a2.plot(h["epoch"], np.array(h["val_acc"]) * 100, "o-", ms=3, color=c, label=f"{name} (val)")
        a2.plot(h["epoch"], np.array(h["train_acc"]) * 100, "--", color=c, alpha=0.6, label=f"{name} (train)")
    a1.set_title("Loss vs. epochs", weight="bold")
    a2.set_title("Accuracy vs. epochs", weight="bold")
    a1.set_ylabel("Cross-entropy loss")
    a2.set_ylabel("Accuracy (%)")
    for ax in (a1, a2):
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, path)


def plot_confidence_histogram(confidences, correct, path=None):
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(0, 1, 26)
    ax.hist(confidences[correct], bins=bins, alpha=0.75, color=PALETTE["good"], label=f"correct (n={correct.sum():,})")
    ax.hist(confidences[~correct], bins=bins, alpha=0.85, color=PALETTE["bad"], label=f"incorrect (n={(~correct).sum():,})")
    ax.set_yscale("log")
    ax.set_xlabel("Confidence (max softmax probability)")
    ax.set_ylabel("Count (log scale)")
    ax.set_title("Prediction confidence: correct vs. incorrect", weight="bold")
    ax.legend()
    return _save(fig, path)
