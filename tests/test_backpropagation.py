import numpy as np

from src.neural_network import NeuralNetwork
from src.optimizer import SGD, Momentum, get_optimizer


def test_gradient_shapes_match_parameters(toy_batch):
    X, Y, _ = toy_batch
    net = NeuralNetwork([784, 128, 64, 10])
    _, cache = net.forward(X)
    grads = net.backward(Y, cache)
    assert set(grads) == set(net.params)
    for k in net.params:
        assert grads[k].shape == net.params[k].shape


def test_output_layer_gradient_formula(toy_batch):
    """dW_L = A_{L-1}^T (P - Y) / m and db_L = mean(P - Y)."""
    X, Y, _ = toy_batch
    net = NeuralNetwork([784, 16, 10], seed=3)
    P, cache = net.forward(X)
    grads = net.backward(Y, cache)
    m = X.shape[0]
    np.testing.assert_allclose(grads["W2"], cache["A1"].T @ (P - Y) / m)
    np.testing.assert_allclose(grads["b2"], (P - Y).sum(axis=0, keepdims=True) / m)


def test_bias_gradient_of_output_sums_to_zero(toy_batch):
    # Each row of (P - Y) sums to 0 because both P and Y rows sum to 1.
    X, Y, _ = toy_batch
    net = NeuralNetwork([784, 16, 10])
    _, cache = net.forward(X)
    assert abs(net.backward(Y, cache)["b2"].sum()) < 1e-12


def test_dead_relu_units_get_zero_gradient(toy_batch):
    X, Y, _ = toy_batch
    net = NeuralNetwork([784, 4, 10])
    net.params["b1"][:] = -1e6  # all hidden units dead
    _, cache = net.forward(X)
    grads = net.backward(Y, cache)
    assert np.all(grads["W1"] == 0) and np.all(grads["b1"] == 0)


def test_sgd_update_rule():
    params = {"W": np.array([1.0, 2.0])}
    SGD(0.5).step(params, {"W": np.array([0.2, -0.4])})
    np.testing.assert_allclose(params["W"], [0.9, 2.2])


def test_momentum_update_rule():
    params = {"W": np.array([1.0])}
    opt = Momentum(0.1, beta=0.9)
    opt.step(params, {"W": np.array([1.0])})   # v = -0.1
    opt.step(params, {"W": np.array([1.0])})   # v = -0.09 - 0.1 = -0.19
    np.testing.assert_allclose(params["W"], [1.0 - 0.1 - 0.19])
    assert isinstance(get_optimizer("sgd", 0.1), SGD)


def test_one_gradient_step_reduces_loss(toy_batch):
    X, Y, _ = toy_batch
    net = NeuralNetwork([784, 32, 10], seed=0)
    before = net.compute_loss(X, Y)
    _, cache = net.forward(X)
    SGD(0.05).step(net.params, net.backward(Y, cache))
    assert net.compute_loss(X, Y) < before
