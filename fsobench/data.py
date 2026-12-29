"""Put every link on one 50 Hz time grid and cut it into forecasting examples."""
from pathlib import Path

import numpy as np

from .channel import link_with_scintillation, random_link, simulate

STEP = 0.02     # seconds per sample after averaging
HISTORY = 32    # samples the forecaster sees (0.64 s)
FILE = Path(__file__).parents[1] / "data" / "links.npz"

# Distance and wind speed of each measured link. The 42 m record has no wind
# speed, so 2 m/s is an assumption.
MEASURED = {"42 m": (42, 2.0), "500 m night": (500, 1.09), "500 m day": (500, 2.75)}


def average_in_bins(t, power, step=STEP):
    """Mean linear power per time bin. Empty bins become NaN."""
    k = np.floor((np.asarray(t) - t[0]) / step + 1e-9).astype(int)
    count = np.bincount(k)
    with np.errstate(invalid="ignore"):
        return np.bincount(k, power) / count


def load_measured():
    """{name: power in dB, NaN where nothing was recorded}"""
    with np.load(FILE) as z:
        return {name: 10 * np.log10(z[name].astype(float)) for name in MEASURED}


def simulated_db(link, seconds, rng):
    x = simulate(link, seconds, rng=rng)
    return 10 * np.log10(x.reshape(-1, int(1000 * STEP)).mean(1))


def split(db, train=0.45, tune=0.15):
    """Chronological parts: fit the model, set the margin, test."""
    a, b = int(len(db) * train), int(len(db) * (train + tune))
    return db[:a], db[a:b], db[b:]


def windows(db, horizon, history=HISTORY):
    """X: the last `history` samples. y: the value `horizon` samples later.

    Gaps in X are filled with the previous value. Examples whose latest or
    future sample is missing are dropped, so no answer is ever invented.
    """
    ok = np.isfinite(db)
    last = np.maximum.accumulate(np.where(ok, np.arange(len(db)), 0))
    w = np.lib.stride_tricks.sliding_window_view(db[last], history + horizon)
    good = np.lib.stride_tricks.sliding_window_view(ok, history + horizon)
    keep = good[:, history - 1] & good[:, -1] & np.isfinite(w[:, 0])
    return w[keep, :history], w[keep, -1]


def join(parts):
    return tuple(np.concatenate(p) for p in zip(*parts))


def random_simulation(horizon, rng, links=40, seconds=60):
    """Examples from many random links: no knowledge of the target link."""
    return join([windows(simulated_db(random_link(rng), seconds, rng), horizon) for _ in range(links)])


def matched_simulation(name, train_db, horizon, rng, seconds=1200):
    """Examples from a simulated copy of one link: same distance, wind and depth."""
    p = 10 ** (train_db[np.isfinite(train_db)] / 10)
    link = link_with_scintillation(*MEASURED[name], p.var() / p.mean() ** 2)
    return windows(simulated_db(link, seconds, rng), horizon)
