"""Tests for FGSM attacks."""

import numpy as np
import pytest

from nanoimage.attacks import (
    evaluate_robustness,
    fgsm,
    find_min_epsilon_binary,
    find_min_epsilon_linear,
)
from nanoimage.model import NeuralNetwork


@pytest.fixture
def net() -> NeuralNetwork:
    return NeuralNetwork([784, 32, 10], activation="approx_relu", seed=7)


def test_fgsm_output_shape(net: NeuralNetwork) -> None:
    x = np.random.default_rng(0).random(784)
    y = np.eye(10)[3]
    adv = fgsm(net, x, y, 0.01)
    assert adv.shape == x.shape


def test_fgsm_clipped(net: NeuralNetwork) -> None:
    x = np.random.default_rng(1).random(784)
    y = np.eye(10)[5]
    adv = fgsm(net, x, y, 0.5)
    assert float(np.min(adv)) >= 0.0
    assert float(np.max(adv)) <= 1.0


def test_linear_vs_binary_epsilon(net: NeuralNetwork) -> None:
    # Find an image that the net classifies correctly
    rng = np.random.default_rng(42)
    for _ in range(20):
        x = rng.random(784)
        cls, _ = net.classify(x)
        y = np.eye(10)[cls]
        eps_lin = find_min_epsilon_linear(net, x, y, step=0.01, max_eps=0.3)
        eps_bin = find_min_epsilon_binary(net, x, y, max_eps=0.3, tol=1e-4)
        if eps_lin is not None and eps_bin is not None:
            # binary search should find eps <= linear + one step
            assert eps_bin <= eps_lin + 0.011
            return
    pytest.skip("Could not find suitable test image")


def test_evaluate_robustness_keys(net: NeuralNetwork) -> None:
    X = np.random.default_rng(8).random((10, 784))
    y = np.eye(10)[np.arange(10) % 10]
    results = evaluate_robustness(net, X, y, epsilon=0.01)
    assert "clean_accuracy" in results
    assert "adv_accuracy" in results
    assert "n_samples" in results
    assert results["n_samples"] == 10.0
