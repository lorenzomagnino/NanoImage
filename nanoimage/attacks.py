"""FGSM attack and epsilon search utilities."""

from __future__ import annotations

import numpy as np
from numpy import ndarray

from nanoimage.model import NeuralNetwork


def fgsm(model: NeuralNetwork, x: ndarray, y: ndarray, epsilon: float) -> ndarray:
    """Fast Gradient Sign Method attack.

    Args:
        model: trained NeuralNetwork
        x: input image (784,) or (784,1)
        y: one-hot label (10,) or (10,1)
        epsilon: perturbation magnitude

    Returns:
        Perturbed image clipped to [0, 1], same shape as x.
    """
    orig_shape = x.shape
    _, _, dx = model.derivatives(x, y)
    adv = x.reshape(orig_shape) + epsilon * np.sign(dx.reshape(orig_shape))
    return np.clip(adv, 0.0, 1.0)


def find_min_epsilon_linear(
    model: NeuralNetwork,
    x: ndarray,
    y: ndarray,
    step: float = 0.001,
    max_eps: float = 0.3,
) -> float | None:
    """Find minimum epsilon using linear search.

    Returns None if no misclassification found within max_eps.
    """
    true_class = int(np.argmax(y))
    if model.classify(x)[0] != true_class:
        return 0.0
    eps = 0.0
    while eps <= max_eps:
        eps += step
        adv = fgsm(model, x, y, eps)
        if model.classify(adv)[0] != true_class:
            return eps
    return None


def find_min_epsilon_binary(
    model: NeuralNetwork,
    x: ndarray,
    y: ndarray,
    max_eps: float = 0.3,
    tol: float = 1e-5,
) -> float | None:
    """Find minimum epsilon using binary search.

    Returns None if no misclassification found at max_eps.
    """
    true_class = int(np.argmax(y))
    if model.classify(x)[0] != true_class:
        return 0.0
    adv_max = fgsm(model, x, y, max_eps)
    if model.classify(adv_max)[0] == true_class:
        return None
    lo, hi = 0.0, max_eps
    while hi - lo > 2 * tol:
        mid = (lo + hi) / 2.0
        adv = fgsm(model, x, y, mid)
        if model.classify(adv)[0] == true_class:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def evaluate_robustness(
    model: NeuralNetwork,
    X: ndarray,
    y: ndarray,
    epsilon: float,
) -> dict[str, float]:
    """Evaluate model accuracy before and after FGSM attack.

    Args:
        model: trained NeuralNetwork
        X: (N, 784) images
        y: (N, 10) one-hot labels
        epsilon: FGSM epsilon

    Returns:
        dict with keys: clean_accuracy, adv_accuracy, n_samples
    """
    n = len(X)
    clean_correct = 0
    adv_correct = 0
    for i in range(n):
        true_class = int(np.argmax(y[i]))
        pred, _ = model.classify(X[i])
        if pred == true_class:
            clean_correct += 1
        adv = fgsm(model, X[i], y[i], epsilon)
        adv_pred, _ = model.classify(adv)
        if adv_pred == true_class:
            adv_correct += 1
    return {
        "clean_accuracy": clean_correct / n,
        "adv_accuracy": adv_correct / n,
        "n_samples": float(n),
    }
