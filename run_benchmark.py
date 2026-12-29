"""Train on four kinds of data, test on seven measured links.

python run_benchmark.py --quick   one seed and one horizon
python run_benchmark.py           the full run behind the README numbers
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from fsobench import data
from fsobench.evaluate import TARGET, interval, learned_floor, margins, score
from fsobench.models import MODELS, variability

ROOT = Path(__file__).parent
SOURCES = ("same link", "other sites", "matched simulation", "random simulation")
METHODS = ("fixed", "rescaled once", "learned", "learned, scaled", "adaptive", "fixed, online", "adaptive, online")


def job(source, target, horizon, seeds):
    """All forecasters and floors for one case. Returns rows per seed and rows per case."""
    fit_part, _, test_part = data.split(data.load_measured()[target])
    X, y = data.windows(test_part, horizon)
    own_scale = np.median(variability(data.windows(fit_part, horizon)[0], horizon))
    base = np.sqrt(np.mean((y - X[:, -1]) ** 2))
    case = {"source": source, "target": target, "horizon_ms": round(1000 * horizon * data.STEP)}
    runs, missed = [], {}
    with threadpool_limits(1):
        for seed in seeds:
            fit, tune = data.examples(source, target, horizon, seed)
            for name, make in MODELS.items():
                model = make(horizon, seed).fit(*fit)
                pred = model.predict(X)
                floors = {m: pred - v for m, v in margins(tune, model.predict(tune[0]), (X, y), pred,
                                                          horizon, own_scale=own_scale).items()}
                if name == "linear":
                    floors["learned"] = learned_floor(fit, tune, X, horizon, scaled=False, seed=seed)
                    floors["learned, scaled"] = learned_floor(fit, tune, X, horizon, scaled=True, seed=seed)
                gain = 1 - np.sqrt(np.mean((y - pred) ** 2)) / base
                for method, floor in floors.items():
                    runs.append({**case, "model": name, "method": method, "seed": seed, "gain": gain,
                                 **score(floor, X, y, pred, horizon)})
                    missed.setdefault((name, method), []).append(y < floor)
    cases = []
    for (name, method), below in missed.items():
        same = [r for r in runs if (r["model"], r["method"]) == (name, method)]
        lo, hi = interval(np.mean(below, axis=0))
        shares = [r["below_floor"] for r in same]
        cases.append({**case, "model": name, "method": method,
                      **{k: float(np.mean([r[k] for r in same])) for k in list(same[0])[6:]},
                      "below_lo": lo, "below_hi": hi, "seed_min": min(shares), "seed_max": max(shares)})
    return runs, cases


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def summary(cases):
    """Markdown tables: every case at the shortest horizon, then one line per method."""
    linear = [c for c in cases if c["model"] == "linear"]
    get = {(c["source"], c["target"], c["horizon_ms"], c["method"]): c for c in linear}
    h = min(c["horizon_ms"] for c in linear)
    out = [f"Share of samples below the floor, {h} ms ahead, linear forecaster. The promise is {TARGET:.0%}.", "",
           "| Tested on | Trained on | " + " | ".join(METHODS) + " |", "| --- " * (2 + len(METHODS)) + "|"]
    for t in data.MEASURED:
        for s in SOURCES:
            out.append(f"| {t} | {s} | " + " | ".join(f"{get[s, t, h, m]['below_floor']:.1%}" for m in METHODS) + " |")
    out += ["", "All cases and horizons.", "",
            "| Method | Lowest | Highest | Mean distance from 5% | Worst minute | Worst share while rough | Quantile loss, relative to fixed |",
            "| --- " * 7 + "|"]
    for m in METHODS:
        rows = [c for c in linear if c["method"] == m]
        share = np.array([c["below_floor"] for c in rows])
        ratio = [c["pinball_db"] / get[c["source"], c["target"], c["horizon_ms"], "fixed"]["pinball_db"] for c in rows]
        out.append(f"| {m} | {share.min():.1%} | {share.max():.1%} | {100 * np.abs(share - TARGET).mean():.1f} points "
                   f"| {max(c['worst_minute'] for c in rows):.0%} | {max(c['rough_quarter'] for c in rows):.0%} "
                   f"| {np.exp(np.mean(np.log(ratio))):.2f} |")
    return "\n".join(out) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    seeds, horizons = ((0,), (1,)) if a.quick else ((0, 1, 2), (1, 2, 5))
    out = ROOT / "results" / ("quick" if a.quick else "")
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(s, t, h, seeds) for h in horizons for t in data.MEASURED for s in SOURCES]
    done = Parallel(n_jobs=a.jobs)(delayed(job)(*j) for j in jobs)
    cases = [c for _, cs in done for c in cs]
    write(out / "all_runs.csv", [r for rs, _ in done for r in rs])
    write(out / "cases.csv", cases)
    text = summary(cases)
    (out / "summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
