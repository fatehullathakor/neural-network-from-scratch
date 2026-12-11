from pathlib import Path

import numpy as np
import pytest

from src.metrics import (classification_report, confusion_matrix,
                         crosscheck_with_sklearn, top_confusions)
from src.neural_network import NeuralNetwork
from src.trainer import train

ROOT = Path(__file__).resolve().parents[1]


def test_save_and_load_roundtrip(tmp_path, toy_batch):
    X, _, _ = toy_batch
    net = NeuralNetwork([784, 32, 16, 10], seed=5)
    path = net.save(tmp_path / "m.npz", {"note": "test"})
    loaded = NeuralNetwork.load(path)
    assert loaded.layer_sizes == net.layer_sizes
    assert loaded.metadata["note"] == "test"
    np.testing.assert_array_equal(loaded.predict_proba(X), net.predict_proba(X))


def test_predictions_are_valid(toy_batch):
    X, _, _ = toy_batch
    net = NeuralNetwork([784, 32, 10])
    p = net.predict_proba(X)
    pred = net.predict(X)
    assert pred.shape == (8,) and pred.dtype.kind == "i"
    assert np.all((0 <= pred) & (pred <= 9))
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    np.testing.assert_array_equal(pred, p.argmax(axis=1))
    assert net.predict(X[0]).shape == (1,)  # single sample works


def test_overfit_small_sample():
    """Sanity check: the network must be able to memorise 50 samples."""
    rng = np.random.default_rng(0)
    X = rng.random((50, 784))
    y = rng.integers(0, 10, 50)
    Y = np.eye(10)[y]
    net = NeuralNetwork([784, 64, 10], seed=0)
    hist = train(net, X, Y, y, X, Y, y, learning_rate=0.1, epochs=200, batch_size=10,
                 patience=None, verbose=False)
    assert hist["train_acc"][-1] == 1.0
    assert hist["train_loss"][-1] < 0.05


def test_loss_decreases_and_training_is_reproducible():
    rng = np.random.default_rng(1)
    X = rng.random((300, 784))
    y = (X[:, :392].sum(axis=1) > X[:, 392:].sum(axis=1)).astype(int)  # learnable rule
    Y = np.eye(10)[y]

    def run():
        net = NeuralNetwork([784, 32, 10], seed=3)
        return net, train(net, X, Y, y, X, Y, y, learning_rate=0.05, epochs=8,
                          batch_size=32, seed=11, patience=None, verbose=False)

    net_a, h_a = run()
    net_b, h_b = run()
    assert h_a["train_loss"][-1] < h_a["train_loss"][0]
    assert h_a["train_loss"] == h_b["train_loss"]
    np.testing.assert_array_equal(net_a.params["W1"], net_b.params["W1"])


def test_early_stopping_restores_best_weights(tmp_path):
    rng = np.random.default_rng(2)
    X, Xv = rng.random((100, 784)), rng.random((40, 784))
    y, yv = rng.integers(0, 10, 100), rng.integers(0, 10, 40)  # random labels -> val loss rises
    net = NeuralNetwork([784, 64, 10], seed=0)
    ckpt = tmp_path / "best.npz"
    h = train(net, X, np.eye(10)[y], y, Xv, np.eye(10)[yv], yv, learning_rate=0.2,
              epochs=100, batch_size=10, patience=3, checkpoint_path=ckpt, verbose=False)
    assert h["stopped_early"] and len(h["epoch"]) < 100
    assert h["best_epoch"] == int(np.argmin(h["val_loss"])) + 1
    restored_val = net.compute_loss(Xv, np.eye(10)[yv])
    assert restored_val == pytest.approx(min(h["val_loss"]))
    np.testing.assert_array_equal(NeuralNetwork.load(ckpt).params["W1"], net.params["W1"])


def test_metrics_match_hand_computation_and_sklearn():
    y_true = np.array([0, 0, 1, 1, 2, 2, 2, 3, 4, 5, 6, 7, 8, 9])
    y_pred = np.array([0, 1, 1, 1, 2, 0, 2, 3, 4, 5, 6, 7, 8, 8])
    cm = confusion_matrix(y_true, y_pred)
    assert cm[0, 1] == 1 and cm[2, 0] == 1 and cm[9, 8] == 1 and cm.sum() == 14
    rep = classification_report(y_true, y_pred)
    assert rep["accuracy"] == pytest.approx(11 / 14)
    assert rep["per_class"]["1"]["precision"] == pytest.approx(2 / 3)
    assert rep["per_class"]["2"]["recall"] == pytest.approx(2 / 3)
    assert crosscheck_with_sklearn(y_true, y_pred, rep)["agrees"]
    assert top_confusions(cm, 3)[0]["count"] == 1


@pytest.mark.skipif(not (ROOT / "models" / "improved_model.npz").exists(), reason="model not trained yet")
def test_saved_improved_model_loads_and_predicts():
    net = NeuralNetwork.load(ROOT / "models" / "improved_model.npz")
    assert net.layer_sizes == [784, 128, 64, 10]
    p = net.predict_proba(np.zeros((1, 784)))
    assert p.shape == (1, 10) and np.isclose(p.sum(), 1)
