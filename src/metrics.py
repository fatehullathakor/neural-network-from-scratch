"""Classification metrics implemented manually with NumPy.

scikit-learn is used only as an *independent cross-check* of these numbers
(see `crosscheck_with_sklearn`), never for the model itself.
"""
from __future__ import annotations

import numpy as np


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 10) -> np.ndarray:
    """cm[i, j] = number of samples with true class i predicted as class j."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def precision_recall_f1(cm: np.ndarray) -> dict[str, np.ndarray]:
    """Per-class precision, recall, F1 and support from a confusion matrix."""
    tp = np.diag(cm).astype(float)
    predicted = cm.sum(axis=0).astype(float)   # column sums
    actual = cm.sum(axis=1).astype(float)      # row sums = support
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return {"precision": precision, "recall": recall, "f1": f1, "support": actual.astype(int)}


def classification_report(y_true, y_pred, num_classes: int = 10) -> dict:
    """Full report: per-class metrics, macro & weighted averages, accuracy."""
    cm = confusion_matrix(y_true, y_pred, num_classes)
    prf = precision_recall_f1(cm)
    support = prf["support"]
    weights = support / support.sum()
    report = {
        "per_class": {
            str(k): {
                "precision": float(prf["precision"][k]),
                "recall": float(prf["recall"][k]),
                "f1": float(prf["f1"][k]),
                "support": int(support[k]),
                # Per-class accuracy = fraction of class-k samples classified correctly (= recall).
                "accuracy": float(prf["recall"][k]),
            }
            for k in range(num_classes)
        },
        "macro_avg": {m: float(np.mean(prf[m])) for m in ("precision", "recall", "f1")},
        "weighted_avg": {m: float(np.sum(prf[m] * weights)) for m in ("precision", "recall", "f1")},
        "accuracy": accuracy(y_true, y_pred),
        "confusion_matrix": cm.tolist(),
    }
    return report


def format_report(report: dict) -> str:
    """Human-readable text table (similar layout to sklearn's report)."""
    lines = [f"{'class':>12} {'precision':>10} {'recall':>10} {'f1-score':>10} {'support':>10}"]
    for k, r in report["per_class"].items():
        lines.append(f"{k:>12} {r['precision']:>10.4f} {r['recall']:>10.4f} {r['f1']:>10.4f} {r['support']:>10d}")
    total = sum(r["support"] for r in report["per_class"].values())
    lines.append("")
    lines.append(f"{'accuracy':>12} {'':>10} {'':>10} {report['accuracy']:>10.4f} {total:>10d}")
    for name in ("macro_avg", "weighted_avg"):
        r = report[name]
        lines.append(f"{name.replace('_', ' '):>12} {r['precision']:>10.4f} {r['recall']:>10.4f} {r['f1']:>10.4f} {total:>10d}")
    return "\n".join(lines)


def top_confusions(cm: np.ndarray, k: int = 10) -> list[dict]:
    """Most frequent (true -> predicted) mistakes."""
    off = cm.copy()
    np.fill_diagonal(off, 0)
    flat = np.argsort(off.ravel())[::-1][:k]
    return [
        {"true": int(i), "predicted": int(j), "count": int(off[i, j])}
        for i, j in (np.unravel_index(f, off.shape) for f in flat) if off[i, j] > 0
    ]


def crosscheck_with_sklearn(y_true, y_pred, report: dict) -> dict:
    """Recompute key metrics with scikit-learn and report the max abs difference."""
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=list(range(10)), average=None, zero_division=0)
    ours = np.array([[report["per_class"][str(k)][m] for m in ("precision", "recall", "f1")] for k in range(10)])
    diff = float(np.max(np.abs(ours - np.stack([p, r, f], axis=1))))
    acc_diff = abs(accuracy_score(y_true, y_pred) - report["accuracy"])
    return {"max_abs_diff_per_class": diff, "accuracy_diff": float(acc_diff), "agrees": diff < 1e-9 and acc_diff < 1e-12}
