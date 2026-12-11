import numpy as np

from src.activations import relu, relu_derivative, softmax


def test_relu_values():
    z = np.array([[-2.0, -0.5, 0.0, 0.5, 3.0]])
    np.testing.assert_array_equal(relu(z), [[0, 0, 0, 0.5, 3.0]])


def test_relu_derivative_values():
    z = np.array([[-2.0, 0.0, 1e-8, 4.0]])
    np.testing.assert_array_equal(relu_derivative(z), [[0, 0, 1, 1]])


def test_softmax_rows_sum_to_one(rng):
    p = softmax(rng.normal(size=(50, 10)) * 10)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(p >= 0)


def test_softmax_known_value():
    p = softmax(np.array([[1.0, 2.0, 3.0]]))
    expected = np.exp([1, 2, 3]) / np.exp([1, 2, 3]).sum()
    np.testing.assert_allclose(p[0], expected)


def test_softmax_numerically_stable_for_huge_logits():
    p = softmax(np.array([[1000.0, 1001.0, 1002.0], [-1000.0, 0.0, 1000.0]]))
    assert np.all(np.isfinite(p))
    np.testing.assert_allclose(p[0], softmax(np.array([[0.0, 1.0, 2.0]]))[0])
    np.testing.assert_allclose(p[1], [0, 0, 1], atol=1e-12)


def test_softmax_shift_invariance(rng):
    z = rng.normal(size=(4, 10))
    np.testing.assert_allclose(softmax(z), softmax(z + 123.4))
