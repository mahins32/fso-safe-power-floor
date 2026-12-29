"""How the adaptive floor reacts to its own settings (linear forecaster, one step ahead).

One setting is changed at a time. The others stay at their default: 32 samples
of history, a 5% target, an online step of 0.05 and 20 ms bins.
"""
import argparse

import numpy as np
from joblib import Parallel, delayed

from fsobench import data
from fsobench.evaluate import RATE, TARGET, margins, score
from fsobench.models import Linear
from run_benchmark import ROOT, write

GRID = [("history", v) for v in (8, 16, 32, 64, 128)] + [("target", v) for v in (0.01, 0.02, 0.05, 0.1)] \
    + [("rate", v) for v in (0.01, 0.02, 0.05, 0.1)] + [("bin_ms", v) for v in (5, 20)]


def case(setting, value, seed):
    cfg = {"history": data.HISTORY, "target": TARGET, "rate": RATE, "bin_ms": 20, setting: value}
    step, h = cfg["bin_ms"] / 1000, cfg["history"]
    file = "links.npz" if cfg["bin_ms"] == 20 else "links_5ms.npz"
    fit, tune = (data.random_simulation(1, np.random.default_rng([seed, i]), history=h, step=step,
                                        seconds=60 if step == 0.02 else 20) for i in (0, 1))
    model = Linear(1).fit(*fit)
    tune_pred, rows = model.predict(tune[0]), []
    for name, db in data.load_measured(file).items():
        X, y = data.windows(data.split(db)[2], 1, h)
        pred = model.predict(X)
        for method, m in margins(tune, tune_pred, (X, y), pred, 1, cfg["target"], cfg["rate"]).items():
            rows.append({"setting": setting, "value": value, "target_link": name, "method": method, "seed": seed,
                         **score(pred - m, X, y, pred, 1, cfg["target"])})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    jobs = [(s, v, seed) for s, v in GRID for seed in range(3)]
    rows = [r for rs in Parallel(n_jobs=a.jobs)(delayed(case)(*j) for j in jobs) for r in rs]
    # The 500 m recordings are too slow for 5 ms bins, so the bin test compares the other five.
    fast = data.load_measured("links_5ms.npz")
    rows = [r for r in rows if r["setting"] != "bin_ms" or r["target_link"] in fast]
    write(ROOT / "results/sensitivity.csv", rows)
    for s, v in GRID:
        line = [f"{s}={v}"]
        for m in ("fixed", "adaptive", "adaptive, online"):
            x = [np.mean([r["below_floor"] for r in rows if (r["setting"], r["value"], r["method"],
                                                             r["target_link"]) == (s, v, m, n)])
                 for n in (fast if s == "bin_ms" else data.MEASURED)]
            line.append(f"{m}: {min(x):.1%} to {max(x):.1%}")
        print("  ".join(line))


if __name__ == "__main__":
    main()
