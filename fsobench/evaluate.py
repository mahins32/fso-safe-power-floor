"""Safe power floors and the scores used in the results tables.

A floor is the forecast minus a margin. The margin is set so that 5% of the
tuning examples fall below the floor. The question is whether that 5% survives
a move to another link.
"""
import numpy as np

from .models import variability

TARGET = 0.05


def scale(kind, X, horizon):
    """'fixed': one margin in dB for all times. 'adaptive': grows with recent variability."""
    return variability(X, horizon) if kind == "adaptive" else np.ones(len(X))


def fit_margin(kind, X, y, pred, horizon):
    drop = np.sort((pred - y) / scale(kind, X, horizon))
    rank = int(np.ceil((len(drop) + 1) * (1 - TARGET))) - 1  # split conformal prediction
    return drop[min(rank, len(drop) - 1)]


def interval(values, block, reps=400, seed=0):
    """95% interval of the mean, resampling whole blocks because samples are correlated."""
    n = len(values) // block
    means = np.asarray(values[:n * block], float).reshape(n, block).mean(1)
    draws = np.random.default_rng(seed).integers(0, n, (reps, n))
    return np.percentile(means[draws].mean(1), [2.5, 97.5])


def score(kind, margin, X, y, pred, horizon):
    m = margin * scale(kind, X, horizon)
    below = y < pred - m
    lo, hi = interval(below, block=500)  # 10 seconds
    minutes = below[:len(below) // 3000 * 3000].reshape(-1, 3000).mean(1)
    rmse = np.sqrt(np.mean((y - pred) ** 2))
    return {"rmse_db": rmse, "skill": 1 - rmse / np.sqrt(np.mean((y - X[:, -1]) ** 2)),
            "below_floor": below.mean(), "below_lo": lo, "below_hi": hi, "worst_minute": minutes.max(),
            "margin_db": m.mean()}
