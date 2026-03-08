"""MNIST download and preprocessing."""

from __future__ import annotations

import gzip
import os
import struct
import urllib.request

import numpy as np
from numpy import ndarray

MNIST_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "nanoimage", "mnist")


def _download(filename: str) -> bytes:
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, filename)
    if not os.path.exists(path):
        url = MNIST_URL + filename
        urllib.request.urlretrieve(url, path)
    with gzip.open(path, "rb") as f:
        return f.read()


def _parse_images(data: bytes) -> ndarray:
    offset = 16
    magic, n, rows, cols = struct.unpack_from(">IIII", data, 0)
    assert magic == 2051
    pixels = np.frombuffer(data, dtype=np.uint8, offset=offset)
    return pixels.reshape(n, rows * cols).astype(np.float64) / 255.0


def _parse_labels(data: bytes) -> ndarray:
    magic, n = struct.unpack_from(">II", data, 0)
    assert magic == 2049
    labels = np.frombuffer(data, dtype=np.uint8, offset=8)
    one_hot = np.eye(10, dtype=np.int64)[labels]
    return one_hot


def load_mnist() -> tuple[ndarray, ndarray, ndarray, ndarray]:
    """Download and return MNIST as numpy arrays.

    Returns:
        X_train: (60000, 784) float64 in [0, 1]
        y_train: (60000, 10) int64 one-hot
        X_test:  (10000, 784) float64 in [0, 1]
        y_test:  (10000, 10) int64 one-hot
    """
    X_train = _parse_images(_download(FILES["train_images"]))
    y_train = _parse_labels(_download(FILES["train_labels"]))
    X_test = _parse_images(_download(FILES["test_images"]))
    y_test = _parse_labels(_download(FILES["test_labels"]))
    return X_train, y_train, X_test, y_test
