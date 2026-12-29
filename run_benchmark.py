"""Train on four kinds of data, test on three measured links.

python run_benchmark.py --quick   one seed and one horizon
python run_benchmark.py           the full run behind the README numbers
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from fsobench import data
from fsobench.evaluate import fit_margin, score
from fsobench.models import MODELS

ROOT = Path(__file__).parent
SOURCES = ("same link", "other links", "matched simulation", "random simulation")
MARGINS = ("fixed", "adaptive")


def examples(source, target, horizon, seed):
    """(fit, tune) examples for one kind of training data."""
    links = data.load_measured()
    if source == "same link":  # the earlier part of the target's own recording
        fit, tune, _ = data.split(links[target])
        return data.windows(fit, horizon), data.windows(tune, horizon)
    if source == "other links":  # each other link counts equally
        parts = [data.split(db)[:2] for name, db in links.items() if name != target]
        out = []
        for part in zip(*parts):
            sets = [data.windows(db, horizon) for db in part]
            n = min(len(y) for _, y in sets)
            out.append(data.join([(X[-n:], y[-n:]) for X, y in sets]))
        return tuple(out)
    rngs = [np.random.default_rng([seed, i]) for i in (0, 1)]
    if source == "random simulation":
        return tuple(data.random_simulation(horizon, r) for r in rngs)
    known = data.split(links[target])[0]
    return tuple(data.matched_simulation(target, known, horizon, r) for r in rngs)


def job(source, target, horizon, seed):
    fit, (Xt, yt) = examples(source, target, horizon, seed)
    X, y = data.windows(data.split(data.load_measured()[target])[2], horizon)
    rows = []
    for name, make in MODELS.items():
        model = make(horizon, seed).fit(*fit)
        tune_pred, pred = model.predict(Xt), model.predict(X)
        for kind in MARGINS:
            margin = fit_margin(kind, Xt, yt, tune_pred, horizon)
            rows.append({"source": source, "target": target, "horizon_ms": round(1000 * horizon * data.STEP),
                         "model": name, "margin": kind, "seed": seed,
                         **score(kind, margin, X, y, pred, horizon)})
    return rows


def average(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["source"], r["target"], r["horizon_ms"], r["model"], r["margin"]].append(r)
    keys = ("rmse_db", "skill", "below_floor", "below_lo", "below_hi", "worst_minute", "margin_db")
    return {k: {m: float(np.mean([r[m] for r in v])) for m in keys} for k, v in groups.items()}


def table(avg, horizon=20, model="linear"):
    lines = ["| Tested on | Trained on | Forecast gain | Below floor, fixed | Below floor, adaptive |",
             "| --- | --- | --- | --- | --- |"]
    for t in data.MEASURED:
        for s in SOURCES:
            f, a = (avg[s, t, horizon, model, k] for k in MARGINS)
            lines.append(f"| {t} | {s} | {f['skill']:+.1%} | {f['below_floor']:.1%} "
                         f"| {a['below_floor']:.1%} ({a['below_lo']:.1%} to {a['below_hi']:.1%}) |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    seeds, horizons = ((0,), (1,)) if a.quick else ((0, 1, 2), (1, 2, 5))
    out = ROOT / "results" / ("quick" if a.quick else "")
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(s, t, h, seed) for seed in seeds for h in horizons for t in data.MEASURED for s in SOURCES]
    rows = [r for rs in Parallel(n_jobs=a.jobs)(delayed(job)(*j) for j in jobs) for r in rs]
    with open(out / "all_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    text = table(average(rows))
    (out / "summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
