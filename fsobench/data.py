"""Put every link on one time grid and cut it into forecasting examples."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from .channel import random_link, rytov_for, simulate

STEP = 0.02     # seconds per sample after averaging
HISTORY = 32    # samples the forecaster sees (0.64 s)
FOLDER = Path(__file__).parents[1] / "data"

# Each recording and the site it comes from. Training on "other sites" leaves
# out every recording of the target's own site.
SITES = {"42 m": "Aveiro outdoor", "500 m night": "Athens campus", "500 m day": "Athens campus",
         "chamber fan": "Aveiro chamber", "chamber heat": "Aveiro chamber",
         "chamber mixed A": "Aveiro chamber", "chamber mixed B": "Aveiro chamber"}
MEASURED = tuple(SITES)


def average_in_bins(t, power, step=STEP):
    """Mean linear power per time bin. Empty bins become NaN."""
    k = np.floor((np.asarray(t) - t[0]) / step + 1e-9).astype(int)
    count = np.bincount(k)
    with np.errstate(invalid="ignore"):
        return np.bincount(k, power) / count


@lru_cache
def load_measured(file="links.npz"):
    """{name: power in dB, NaN where nothing was recorded}"""
    with np.load(FOLDER / file) as z:
        return {name: 10 * np.log10(z[name].astype(float)) for name in MEASURED if name in z}


def simulated_db(rytov, tau, seconds, rng, step=STEP):
    x = simulate(rytov, tau, seconds, rng=rng)
    return 10 * np.log10(x.reshape(-1, round(1000 * step)).mean(1))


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


def fading_statistics(db, step=STEP):
    """Strength and speed of the fading, each the median over 10 s blocks.

    Strength is the scintillation index. Speed is the RMS change from one
    sample to the next, divided by the standard deviation (both in dB).
    """
    n = round(10 / step)
    b = db[:len(db) // n * n].reshape(-1, n)
    p = 10 ** (b / 10)
    si = np.nanvar(p, axis=1) / np.nanmean(p, axis=1) ** 2
    speed = np.sqrt(np.nanmean(np.diff(b, axis=1) ** 2, axis=1)) / np.nanstd(b, axis=1)
    return float(np.median(si)), float(np.median(speed))


@lru_cache
def matched_parameters(name):
    """Rytov variance and eddy time whose simulated fading resembles one link.

    Uses only the part of the recording that is allowed for fitting.
    """
    si, speed = fading_statistics(split(load_measured()[name])[0])
    taus, rytov = np.geomspace(0.002, 5, 12), rytov_for(si)
    for _ in range(3):
        sims = [fading_statistics(simulated_db(rytov, t, 100, np.random.default_rng(0))) for t in taus]
        speeds = np.minimum.accumulate([s[1] for s in sims])
        tau = float(np.exp(np.interp(-speed, -speeds, np.log(taus))))
        # Averaging hides part of fast fading, so aim higher until the averaged index fits.
        got = fading_statistics(simulated_db(rytov, tau, 400, np.random.default_rng(1)))[0]
        rytov = float(np.clip(rytov * si / got, 1e-5, 4))
    return rytov, tau


def random_simulation(horizon, rng, links=40, seconds=60, history=HISTORY, step=STEP):
    """Examples from many random links: no knowledge of the target link."""
    def one():
        link = random_link(rng)
        return windows(simulated_db(link.rytov, link.tau, seconds, rng, step), horizon, history)
    return join([one() for _ in range(links)])


def examples(source, target, horizon, seed, history=HISTORY):
    """(fit, tune) examples for one kind of training data."""
    links = load_measured()
    if source == "same link":  # the earlier part of the target's own recording
        return tuple(windows(part, horizon, history) for part in split(links[target])[:2])
    if source == "other sites":  # each recording counts equally
        parts = [split(db)[:2] for name, db in links.items() if SITES[name] != SITES[target]]
        out = []
        for part in zip(*parts):
            sets = [windows(db, horizon, history) for db in part]
            n = min(len(y) for _, y in sets)
            out.append(join([(X[-n:], y[-n:]) for X, y in sets]))
        return tuple(out)
    rngs = [np.random.default_rng([seed, i]) for i in (0, 1)]
    if source == "random simulation":
        return tuple(random_simulation(horizon, r, history=history) for r in rngs)
    if source == "matched simulation":
        rytov, tau = matched_parameters(target)
        return tuple(windows(simulated_db(rytov, tau, 1200, r), horizon, history) for r in rngs)
    raise ValueError(source)
