"""Forecasters that see only the shape of the recent signal, never its scale.

Each window is measured from its latest sample and divided by its own recent
variability. A model can then move between links of different strength.
"""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor


def variability(X, horizon):
    """Typical change over one forecast horizon, taken from the window itself."""
    d = X[:, horizon:] - X[:, :-horizon]
    return np.sqrt(np.mean(d ** 2, axis=1)) + 0.01  # 0.01 dB keeps it above zero


class Persistence:
    """Baseline: the future equals the latest sample."""

    def __init__(self, horizon, seed=0):
        self.horizon = horizon

    def fit(self, X, y):
        return self

    def predict(self, X):
        return X[:, -1]


class Learned(Persistence):
    model = None

    def _inputs(self, X):
        s = variability(X, self.horizon)
        return (X[:, :-1] - X[:, -1:]) / s[:, None], s

    def fit(self, X, y):
        F, s = self._inputs(X)
        self.model.fit(F, (y - X[:, -1]) / s)
        return self

    def predict(self, X):
        F, s = self._inputs(X)
        return X[:, -1] + s * self.model.predict(F)


class Linear(Learned):
    """Baseline: autoregressive model."""

    def __init__(self, horizon, seed=0):
        super().__init__(horizon)
        self.model = Ridge(1.0)


class Neural(Learned):
    def __init__(self, horizon, seed=0):
        super().__init__(horizon)
        self.model = MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=512, early_stopping=True,
                                  n_iter_no_change=3, max_iter=40, random_state=seed)


MODELS = {"persistence": Persistence, "linear": Linear, "neural": Neural}
