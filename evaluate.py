"""Evaluate trained models on the held-out official MNIST test set (10,000 images)
and generate all metric files and figures.

    python evaluate.py                    # evaluates baseline + improved, makes all figures
    python evaluate.py --models improved
"""
from __future__ import annotations

import argparse
import csv

import numpy as np

import config
from src.dataset import load_mnist
from src.loss import cross_entropy
from src.metrics import (classification_report, crosscheck_with_sklearn,
                         format_report, top_confusions)
from src.neural_network import NeuralNetwork
from src.utils import load_json, save_json
from src import visualization as viz

# Typical reasons for frequent MNIST confusions (used to annotate the actual top confusions).
CONFUSION_EXPLANATIONS = {
    frozenset({4, 9}): "An open-top 4 and a 9 differ only by whether the top loop is closed.",
    frozenset({3, 5}): "3 and 5 share the same lower curve; a short top bar on a 5 looks like a 3.",
    frozenset({7, 2}): "A 7 with a curved stem or a crossbar resembles a 2 with a flat base.",
    frozenset({3, 8}): "A 3 whose left side is partially closed looks like an 8.",
    frozenset({5, 8}): "A 5 with a closed lower loop resembles an 8.",
    frozenset({2, 8}): "A loopy 2 with a closed lower loop can resemble an 8.",
    frozenset({9, 7}): "A 9 with a small or open loop looks like a 7.",
    frozenset({1, 7}): "A 1 with a serif/flag at the top resembles a 7.",
    frozenset({6, 0}): "A 6 with a large loop and short stem resembles a 0.",
    frozenset({6, 5}): "A 5 with a closed bottom loop can look like a 6.",
    frozenset({4, 1}): "A thin, slanted 4 with a small crossbar can look like a 1.",
    frozenset({2, 3}): "The upper curves of 2 and 3 are nearly identical.",
    frozenset({8, 9}): "An 8 with a small lower loop resembles a 9 (and vice versa).",
    frozenset({0, 8}): "A narrow 0 pinched in the middle looks like an 8.",
    frozenset({6, 4}): "A closed-top 4 can resemble a 6 written at an angle.",
    frozenset({7, 4}): "An open 4 with a short vertical stroke can look like a 7.",
}
GENERIC = ("The network sees only raw pixels with no notion of strokes or shape; similar pixel "
           "layouts, unusual handwriting styles, slant and thickness cause confusion.")


def evaluate_model(name: str, data) -> dict:
    model = NeuralNetwork.load(config.model_path(name))
    probs = model.predict_proba(data.X_test)
    y_pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    correct = y_pred == data.y_test
    report = classification_report(data.y_test, y_pred)
    check = crosscheck_with_sklearn(data.y_test, y_pred, report)
    cm = np.array(report["confusion_matrix"])
    confusions = top_confusions(cm, 10)
    for c in confusions:
        c["explanation"] = CONFUSION_EXPLANATIONS.get(frozenset({c["true"], c["predicted"]}), GENERIC)
    result = {
        "model": name,
        "architecture": model.layer_sizes,
        "parameters": model.num_parameters,
        "test_samples": int(len(data.y_test)),
        "test_accuracy": report["accuracy"],
        "test_loss": cross_entropy(probs, data.Y_test),
        "correct_predictions": int(correct.sum()),
        "incorrect_predictions": int((~correct).sum()),
        "macro_f1": report["macro_avg"]["f1"],
        "weighted_f1": report["weighted_avg"]["f1"],
        "mean_confidence_correct": float(conf[correct].mean()),
        "mean_confidence_incorrect": float(conf[~correct].mean()) if (~correct).any() else None,
        "classification_report": report,
        "top_confusions": confusions,
        "sklearn_crosscheck": check,
        "training": {k: model.metadata.get(k) for k in ("best_epoch", "best_val_loss", "val_acc", "config")},
    }
    print(f"\n=== {name} ({' -> '.join(map(str, model.layer_sizes))}, {model.num_parameters:,} params) ===")
    print(f"Test accuracy: {result['test_accuracy']:.4f} | Test loss: {result['test_loss']:.4f} | "
          f"correct {result['correct_predictions']} / incorrect {result['incorrect_predictions']}")
    print(format_report(report))
    print(f"scikit-learn cross-check agrees: {check['agrees']} (max diff {check['max_abs_diff_per_class']:.2e})")
    print("Top confusions:", ", ".join(f"{c['true']}->{c['predicted']} ({c['count']})" for c in confusions[:5]))

    # ---- persist results ----
    save_json(result, config.METRICS_DIR / f"{name}_evaluation.json")
    with open(config.METRICS_DIR / f"{name}_per_class_metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["digit", "precision", "recall", "f1", "accuracy", "support"])
        for k, r in report["per_class"].items():
            w.writerow([k, f"{r['precision']:.6f}", f"{r['recall']:.6f}", f"{r['f1']:.6f}", f"{r['accuracy']:.6f}", r["support"]])
    np.savez_compressed(config.METRICS_DIR / f"{name}_test_predictions.npz",
                        y_true=data.y_test, y_pred=y_pred, probs=probs.astype(np.float32))
    (config.METRICS_DIR / f"{name}_classification_report.txt").write_text(format_report(report) + "\n")

    # ---- figures ----
    fd = config.FIGURES_DIR
    viz.plot_confusion_matrix(cm, fd / f"{name}_confusion_matrix.png", title=f"{name}: confusion matrix (test set)")
    viz.plot_per_class_metrics(report, fd / f"{name}_per_class_metrics.png", title=f"{name}: per-class performance (test set)")
    viz.plot_predictions(data.X_test, data.y_test, y_pred, conf, fd / f"{name}_sample_predictions.png",
                         title=f"{name}: predicted vs. actual (random test samples)")
    wrong = np.where(~correct)[0]
    viz.plot_predictions(data.X_test[wrong], data.y_test[wrong], y_pred[wrong], conf[wrong],
                         fd / f"{name}_misclassified.png", n=30, title=f"{name}: misclassified test digits")
    viz.plot_confidence_histogram(conf, correct, fd / f"{name}_confidence_histogram.png")
    viz.plot_architecture(model.layer_sizes, fd / f"{name}_architecture.png")
    import matplotlib.pyplot as plt
    plt.close("all")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", default=["baseline", "improved"])
    args = p.parse_args()
    data = load_mnist(config.DATA_DIR, val_size=config.VALIDATION_SIZE, seed=config.DEFAULT_SEED)

    # Dataset figures
    viz.plot_sample_images(data.X_test, data.y_test, path=config.FIGURES_DIR / "mnist_samples.png",
                           title="Sample MNIST test digits")
    viz.plot_class_distribution({"train": data.y_train, "validation": data.y_val, "test": data.y_test},
                                path=config.FIGURES_DIR / "class_distribution.png")

    results = {}
    for name in args.models:
        if not config.model_path(name).exists():
            print(f"Skipping '{name}': no trained model at {config.model_path(name)} (run train.py first)")
            continue
        results[name] = evaluate_model(name, data)

    if len(results) >= 2:
        summary = {n: {k: r[k] for k in ("architecture", "parameters", "test_accuracy", "test_loss", "macro_f1",
                                          "weighted_f1", "correct_predictions", "incorrect_predictions")}
                   for n, r in results.items()}
        save_json(summary, config.METRICS_DIR / "model_comparison.json")
        with open(config.METRICS_DIR / "model_comparison.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model", "architecture", "parameters", "test_accuracy", "test_loss", "macro_f1", "weighted_f1"])
            for n, r in summary.items():
                w.writerow([n, "-".join(map(str, r["architecture"])), r["parameters"], f"{r['test_accuracy']:.4f}",
                            f"{r['test_loss']:.4f}", f"{r['macro_f1']:.4f}", f"{r['weighted_f1']:.4f}"])
        viz.plot_model_comparison(summary, config.FIGURES_DIR / "model_comparison.png")
        histories = {}
        for n in results:
            hp = config.HISTORY_DIR / f"{n}_history.json"
            if hp.exists():
                histories[n] = load_json(hp)
        if histories:
            viz.plot_history_comparison(histories, config.FIGURES_DIR / "history_comparison.png")
        print("\nModel comparison:")
        for n, r in summary.items():
            print(f"  {n:10s} acc={r['test_accuracy']:.4f} loss={r['test_loss']:.4f} macroF1={r['macro_f1']:.4f} "
                  f"params={r['parameters']:,}")
    print(f"\nMetrics saved to {config.METRICS_DIR}\nFigures saved to {config.FIGURES_DIR}")


if __name__ == "__main__":
    main()
