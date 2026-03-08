"""Training utilities."""

from __future__ import annotations

import numpy as np
from numpy import ndarray

from nanoimage.attacks import fgsm
from nanoimage.model import NeuralNetwork


def train_standard(
    model: NeuralNetwork,
    X: ndarray,
    y: ndarray,
    lr: float,
    epochs: int,
    sampling: str = "linear",
) -> list[float]:
    """Train model on clean data."""
    return model.train(X, y, lr=lr, epochs=epochs, sampling=sampling)


def train_adversarial(
    model: NeuralNetwork,
    X: ndarray,
    y: ndarray,
    lr: float,
    epochs: int,
    epsilon: float,
    sampling: str = "linear",
) -> list[float]:
    """Augment training set with FGSM examples then train."""
    adv_images = []
    adv_labels = []
    true_classes = np.argmax(y, axis=1)
    for i in range(len(X)):
        adv = fgsm(model, X[i], y[i], epsilon)
        pred, _ = model.classify(adv)
        if pred != true_classes[i]:
            adv_images.append(adv.reshape(1, -1))
            adv_labels.append(y[i].reshape(1, -1))

    if adv_images:
        X_aug = np.concatenate([X] + adv_images, axis=0)
        y_aug = np.concatenate([y] + adv_labels, axis=0)
    else:
        X_aug, y_aug = X, y

    return model.train(X_aug, y_aug, lr=lr, epochs=epochs, sampling=sampling)
