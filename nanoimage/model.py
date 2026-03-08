"""Neural network implementation using pure NumPy."""

from __future__ import annotations

import numpy as np
from numpy import ndarray


def _relu(x: ndarray) -> ndarray:
    return np.maximum(0.0, x)


def _relu_deriv(x: ndarray) -> ndarray:
    return (x > 0).astype(x.dtype)


def _approx_relu(x: ndarray) -> ndarray:
    a = 1e-4
    return (x + np.sqrt(x**2 + a**2)) / 2.0


def _approx_relu_deriv(x: ndarray) -> ndarray:
    return 0.5 * (1.0 + x / np.sqrt(x**2 + 1e-8))


def _softmax(x: ndarray) -> ndarray:
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


def _create_layer(n_in: int, n_out: int, rng: np.random.Generator) -> tuple[ndarray, ndarray]:
    w = rng.standard_normal((n_out, n_in)) / np.sqrt(n_in)
    b = np.zeros((n_out, 1))
    return w, b


class NeuralNetwork:
    """Fully-connected neural network with configurable activations."""

    def __init__(
        self, layers: list[int], activation: str = "approx_relu", seed: int = 31416
    ) -> None:
        rng = np.random.default_rng(seed)
        self.layers = layers
        self.activation = activation
        self.weights = []
        self.biases = []
        for i in range(len(layers) - 1):
            w, b = _create_layer(layers[i], layers[i + 1], rng)
            self.weights.append(w)
            self.biases.append(b)

    def _act(self, x: ndarray) -> ndarray:
        if self.activation == "relu":
            return _relu(x)
        return _approx_relu(x)

    def _act_deriv(self, x: ndarray) -> ndarray:
        if self.activation == "relu":
            return _relu_deriv(x)
        return _approx_relu_deriv(x)

    def run(self, x: ndarray) -> tuple[list[ndarray], list[ndarray]]:
        """Forward pass.

        Returns:
            pre_acts: list of pre-activation values (one per layer)
            post_acts: list of post-activation values (one per layer)
        """
        x = x.reshape(-1, 1)
        n = len(self.layers)
        pre = [np.zeros((s, 1)) for s in self.layers]
        post = [np.zeros((s, 1)) for s in self.layers]
        post[0] = x
        for i in range(n - 2):
            pre[i + 1] = self.weights[i] @ post[i] + self.biases[i]
            post[i + 1] = self._act(pre[i + 1])
        pre[-1] = self.weights[-1] @ post[-2] + self.biases[-1]
        post[-1] = _softmax(pre[-1])
        return pre, post

    def classify(self, x: ndarray) -> tuple[int, float]:
        """Return (predicted_class, confidence)."""
        _, post = self.run(x)
        return int(np.argmax(post[-1])), float(np.max(post[-1]))

    def derivatives(
        self, x: ndarray, y: ndarray
    ) -> tuple[list[ndarray], list[ndarray], ndarray]:
        """Compute gradients via backprop.

        Returns:
            dweights: gradient w.r.t. weights
            dbiases:  gradient w.r.t. biases
            dx:       gradient w.r.t. input (shape = input shape)
        """
        x = x.reshape(-1, 1)
        y = y.reshape(-1, 1)
        n = len(self.layers)
        pre, post = self.run(x)

        dtilde = [np.zeros((s, 1)) for s in self.layers]
        dnodes = [np.zeros((s, 1)) for s in self.layers]
        dweights = [np.zeros_like(w) for w in self.weights]
        dbiases = [np.zeros_like(b) for b in self.biases]

        dtilde[-1] = post[-1] - y
        for i in range(n - 2, -1, -1):
            dweights[i] = dtilde[i + 1] @ post[i].T
            dbiases[i] = dtilde[i + 1]
            dnodes[i] = self.weights[i].T @ dtilde[i + 1]
            dtilde[i] = self._act_deriv(pre[i]) * dnodes[i]

        dx = dnodes[0].reshape(x.shape)
        return dweights, dbiases, dx

    def sgd(self, x: ndarray, y: ndarray, lr: float) -> float:
        """Single-sample SGD update. Returns the cross-entropy loss."""
        x = x.reshape(-1, 1)
        y = y.reshape(-1, 1)
        dweights, dbiases, _ = self.derivatives(x, y)
        _, post = self.run(x)
        loss = float(-np.sum(y * np.log(post[-1] + 1e-12)))
        for i in range(len(self.weights)):
            self.weights[i] -= lr * dweights[i]
            self.biases[i] -= lr * dbiases[i]
        return loss

    def train(
        self,
        X: ndarray,
        y: ndarray,
        lr: float,
        epochs: int,
        sampling: str = "linear",
    ) -> list[float]:
        """Training loop with rich progress bar.

        Args:
            X: (N, 784) training images
            y: (N, 10) one-hot labels
            lr: learning rate
            epochs: number of epochs
            sampling: "linear" or "random"

        Returns:
            List of per-sample losses.
        """
        from rich.progress import Progress, SpinnerColumn, TimeElapsedColumn

        losses: list[float] = []
        n = len(X)
        rng = np.random.default_rng(0)

        with Progress(
            SpinnerColumn(), *Progress.get_default_columns(), TimeElapsedColumn()
        ) as progress:
            task = progress.add_task("Training", total=epochs * n)
            for _ in range(epochs):
                for i in range(n):
                    if sampling == "linear":
                        idx = i
                    else:
                        idx = int(rng.integers(0, n))
                    loss = self.sgd(X[idx], y[idx], lr)
                    losses.append(loss)
                    progress.advance(task)

        return losses
