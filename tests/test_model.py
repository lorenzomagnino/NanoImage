"""Tests for NeuralNetwork."""

import numpy as np
import pytest

from nanoimage.model import NeuralNetwork


@pytest.fixture
def small_net() -> NeuralNetwork:
    return NeuralNetwork([784, 32, 10], activation="approx_relu", seed=0)


def test_forward_shape(small_net: NeuralNetwork) -> None:
    x = np.random.default_rng(1).random(784)
    _, post = small_net.run(x)
    assert post[-1].shape == (10, 1)


def test_softmax_sums_to_one(small_net: NeuralNetwork) -> None:
    x = np.random.default_rng(2).random(784)
    _, post = small_net.run(x)
    assert abs(float(np.sum(post[-1])) - 1.0) < 1e-6


def test_gradient_input_shape(small_net: NeuralNetwork) -> None:
    rng = np.random.default_rng(3)
    x = rng.random(784)
    y = np.eye(10)[3]
    _, _, dx = small_net.derivatives(x, y)
    assert dx.shape == (784, 1)


def test_sgd_decreases_loss(small_net: NeuralNetwork) -> None:
    x = np.zeros(784)
    x[0] = 1.0
    y = np.eye(10)[0]
    losses = [small_net.sgd(x, y, lr=0.01) for _ in range(20)]
    assert losses[-1] < losses[0]


def test_classify_returns_valid_class(small_net: NeuralNetwork) -> None:
    x = np.random.default_rng(5).random(784)
    cls, conf = small_net.classify(x)
    assert 0 <= cls <= 9
    assert 0.0 < conf <= 1.0


def test_relu_activation() -> None:
    net = NeuralNetwork([784, 32, 10], activation="relu", seed=42)
    x = np.random.default_rng(6).random(784)
    _, post = net.run(x)
    assert abs(float(np.sum(post[-1])) - 1.0) < 1e-6
