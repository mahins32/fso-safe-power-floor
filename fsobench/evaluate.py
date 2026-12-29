"""Safe power floors and the scores used in the results tables.

A floor is the forecast minus a margin. The margin is set so that 5% of the
tuning examples fall below the floor. The question is whether that 5% survives
a move to another link.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .models import variability

TARGET = 0.05
RATE = 0.05  # online step, as a share of the starting margin


def conformal_quantile(scores, target=TARGET):
    """Split conformal prediction: the value that new scores exceed with probability <= target."""
    rank = int(np.ceil((len(scores) + 1) * (1 - target)))
    return np.sort(scores)[min(rank, len(scores)) - 1]


def follow(start, unit, pred, y, horizon, target=TARGET, rate=RATE):
    """Correct the margin factor while the link runs.

    After a miss the factor rises, after a hit it falls a little. A miss is
    known only once the forecast moment has passed, `horizon` samples later.
    """
    need = (pred - y) / unit  # factor that would just have been enough
    factor = np.full(len(y), float(start))
    step = rate * start
    for i in range(horizon, len(y)):
        factor[i] = factor[i - 1] + step * ((need[i - horizon] > factor[i - horizon]) - target)
    return factor


def margins(tune, tune_pred, test, pred, horizon, target=TARGET, rate=RATE, own_scale=None):
    """{method: margin in dB for every test example}"""
    (Xt, yt), (X, y) = tune, test
    st, s = variability(Xt, horizon), variability(X, horizon)
    q = conformal_quantile(tune_pred - yt, target)
    k = conformal_quantile((tune_pred - yt) / st, target)
    one = np.ones(len(y))
    out = {"fixed": q * one, "adaptive": k * s,
           "fixed, online": follow(q, one, pred, y, horizon, target, rate),
           "adaptive, online": follow(k, s, pred, y, horizon, target, rate) * s}
    if own_scale is not None:  # a fixed margin resized once to the target link
        out["rescaled once"] = q * own_scale / np.median(st) * one
    return out


def learned_floor(fit, tune, X, horizon, scaled, target=TARGET, seed=0):
    """Conformalized quantile regression with boosted trees.

    Inputs and output are in dB, or in units of the recent variability if `scaled`.
    """
    def inputs(X):
        s = variability(X, horizon)
        d = X[:, :-1] - X[:, -1:]
        return (d / s[:, None], s) if scaled else (np.column_stack([d, s]), np.ones(len(X)))
    (F, u), (Ft, ut), (G, v) = (inputs(x) for x in (fit[0], tune[0], X))
    model = HistGradientBoostingRegressor(loss="quantile", quantile=target, max_iter=100, random_state=seed)
    model.fit(F, (fit[1] - fit[0][:, -1]) / u)
    extra = conformal_quantile(model.predict(Ft) - (tune[1] - tune[0][:, -1]) / ut, target)
    return X[:, -1] + v * (model.predict(G) - extra)


def interval(values, block=500, reps=1000, seed=0):
    """95% interval of the mean, resampling 10 s blocks because samples are correlated."""
    n = len(values) // block
    means = np.asarray(values[:n * block], float).reshape(n, block).mean(1)
    draws = np.random.default_rng(seed).integers(0, n, (reps, n))
    return np.percentile(means[draws].mean(1), [2.5, 97.5])


def score(floor, X, y, pred, horizon, target=TARGET):
    below = y < floor
    minutes = below[:len(below) // 3000 * 3000].reshape(-1, 3000).mean(1)
    s = variability(X, horizon)
    calm, rough = np.quantile(s, [0.25, 0.75])
    return {"below_floor": below.mean(), "worst_minute": minutes.max(), "first_10s": below[:500].mean(),
            "calm_quarter": below[s <= calm].mean(), "rough_quarter": below[s >= rough].mean(),
            "margin_db": np.mean(pred - floor), "pinball_db": np.mean((y - floor) * (target - below))}
