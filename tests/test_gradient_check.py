"""Numerical gradient checking with central finite differences.

For a parameter theta:  dL/dtheta ~ (L(theta + eps) - L(theta - eps)) / (2 eps)
The analytic gradients from backpropagation must agree to a small relative error.
"""
import numpy as np
import pytest

from src.neural_network import NeuralNetwork


def numerical_gradient(net, X, Y, key, eps=1e-5, max_entries=None, rng=None):
    param = net.params[key]
    grad = np.zeros_like(param)
    indices = list(np.ndindex(param.shape))
    if max_entries and len(indices) > max_entries:
        chosen = rng.choice(len(indices), size=max_entries, replace=False)
        indices = [indices[i] for i in chosen]
    for idx in indices:
        orig = param[idx]
        param[idx] = orig + eps
        plus = net.compute_loss(X, Y)
        param[idx] = orig - eps
        minus = net.compute_loss(X, Y)
        param[idx] = orig
        grad[idx] = (plus - minus) / (2 * eps)
    return grad, indices


def relative_error(a, b):
    return np.linalg.norm(a - b) / max(np.linalg.norm(a) + np.linalg.norm(b), 1e-12)


@pytest.mark.parametrize("sizes", [[6, 5, 4], [7, 6, 5, 3], [10, 8, 8, 8, 4]])
def test_full_gradient_check_small_networks(sizes):
    rng = np.random.default_rng(1)
    net = NeuralNetwork(sizes, seed=2)
    for k in net.params:  # non-zero biases so every code path is exercised
        if k.startswith("b"):
            net.params[k] = rng.normal(0, 0.1, net.params[k].shape)
    X = rng.normal(size=(5, sizes[0]))
    Y = np.eye(sizes[-1])[rng.integers(0, sizes[-1], 5)]
    _, cache = net.forward(X)
    analytic = net.backward(Y, cache)
    for key in net.params:
        numeric, _ = numerical_gradient(net, X, Y, key)
        err = relative_error(analytic[key], numeric)
        assert err < 1e-7, f"{key}: relative error {err:.2e}"


def test_gradient_check_mnist_sized_network():
    """Spot-check 40 random entries per parameter of the real 784-128-64-10 network."""
    rng = np.random.default_rng(3)
    net = NeuralNetwork([784, 128, 64, 10], seed=4)
    X = rng.random((4, 784))
    Y = np.eye(10)[rng.integers(0, 10, 4)]
    _, cache = net.forward(X)
    analytic = net.backward(Y, cache)
    for key in net.params:
        numeric, idx = numerical_gradient(net, X, Y, key, max_entries=40, rng=rng)
        a = np.array([analytic[key][i] for i in idx])
        n = np.array([numeric[i] for i in idx])
        assert relative_error(a, n) < 1e-6, key
