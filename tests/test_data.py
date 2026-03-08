"""Tests for MNIST data loading."""

import numpy as np
import pytest


def test_mnist_shapes() -> None:
    pytest.importorskip("urllib")
    from nanoimage.data import load_mnist

    X_train, y_train, X_test, y_test = load_mnist()
    assert X_train.shape == (60000, 784)
    assert y_train.shape == (60000, 10)
    assert X_test.shape == (10000, 784)
    assert y_test.shape == (10000, 10)


def test_mnist_pixel_range() -> None:
    from nanoimage.data import load_mnist

    X_train, _, X_test, _ = load_mnist()
    assert float(X_train.min()) >= 0.0
    assert float(X_train.max()) <= 1.0
    assert float(X_test.min()) >= 0.0
    assert float(X_test.max()) <= 1.0


def test_mnist_dtypes() -> None:
    from nanoimage.data import load_mnist

    X_train, y_train, X_test, y_test = load_mnist()
    assert X_train.dtype == np.float64
    assert X_test.dtype == np.float64


def test_mnist_one_hot() -> None:
    from nanoimage.data import load_mnist

    _, y_train, _, y_test = load_mnist()
    assert np.all(y_train.sum(axis=1) == 1)
    assert np.all(y_test.sum(axis=1) == 1)
