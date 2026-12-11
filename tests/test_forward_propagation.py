import numpy as np
import pytest

from src.loss import cross_entropy
from src.neural_network import NeuralNetwork


@pytest.mark.parametrize("sizes", [[784, 10, 10], [784, 128, 64, 10]])
def test_parameter_shapes_and_count(sizes):
    net = NeuralNetwork(sizes, seed=1)
    expected = 0
    for l in range(1, len(sizes)):
        assert net.params[f"W{l}"].shape == (sizes[l - 1], sizes[l])
        assert net.params[f"b{l}"].shape == (1, sizes[l])
        expected += sizes[l - 1] * sizes[l] + sizes[l]
    assert net.num_parameters == expected


def test_known_parameter_counts():
    assert NeuralNetwork([784, 10, 10]).num_parameters == 7_960
    assert NeuralNetwork([784, 128, 64, 10]).num_parameters == 109_386


def test_he_initialization_statistics():
    net = NeuralNetwork([784, 512, 10], seed=0)
    W = net.params["W1"]
    assert abs(W.mean()) < 0.002
    assert abs(W.std() - np.sqrt(2 / 784)) / np.sqrt(2 / 784) < 0.02
    assert np.all(net.params["b1"] == 0)


def test_seed_reproducibility():
    a, b = NeuralNetwork([784, 32, 10], seed=7), NeuralNetwork([784, 32, 10], seed=7)
    for k in a.params:
        np.testing.assert_array_equal(a.params[k], b.params[k])
    c = NeuralNetwork([784, 32, 10], seed=8)
    assert not np.allclose(a.params["W1"], c.params["W1"])


def test_forward_shapes_and_cache(toy_batch):
    X, _, _ = toy_batch
    net = NeuralNetwork([784, 128, 64, 10])
    probs, cache = net.forward(X)
    assert probs.shape == (8, 10)
    assert cache["Z1"].shape == cache["A1"].shape == (8, 128)
    assert cache["Z2"].shape == cache["A2"].shape == (8, 64)
    assert cache["Z3"].shape == (8, 10)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)
    assert np.all(cache["A1"] >= 0) and np.all(cache["A2"] >= 0)


def test_forward_matches_manual_computation():
    net = NeuralNetwork([3, 2, 2], seed=None)
    net.params["W1"] = np.array([[0.1, -0.2], [0.4, 0.3], [-0.5, 0.2]])
    net.params["b1"] = np.array([[0.1, -0.1]])
    net.params["W2"] = np.array([[0.7, -0.3], [0.2, 0.5]])
    net.params["b2"] = np.array([[0.0, 0.1]])
    X = np.array([[1.0, 2.0, 0.5]])
    probs, _ = net.forward(X)
    z1 = X @ net.params["W1"] + net.params["b1"]
    a1 = np.maximum(0, z1)
    z2 = a1 @ net.params["W2"] + net.params["b2"]
    expected = np.exp(z2) / np.exp(z2).sum()
    np.testing.assert_allclose(probs, expected)


def test_forward_rejects_wrong_input_shape():
    with pytest.raises(ValueError):
        NeuralNetwork([784, 10, 10]).forward(np.zeros((2, 100)))


def test_cross_entropy_known_values():
    Y = np.array([[0, 1, 0], [1, 0, 0]], dtype=float)
    P = np.array([[0.2, 0.7, 0.1], [0.5, 0.25, 0.25]])
    expected = -(np.log(0.7) + np.log(0.5)) / 2
    assert cross_entropy(P, Y) == pytest.approx(expected)


def test_cross_entropy_handles_zero_probability():
    Y = np.array([[1.0, 0.0]])
    loss = cross_entropy(np.array([[0.0, 1.0]]), Y)
    assert np.isfinite(loss) and loss > 20


def test_untrained_loss_near_log10(toy_batch):
    X, Y, _ = toy_batch
    net = NeuralNetwork([784, 64, 10], seed=0)
    net.params["W2"] *= 0.01  # near-uniform outputs
    assert net.compute_loss(X, Y) == pytest.approx(np.log(10), rel=0.05)
