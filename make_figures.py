"""Draw the README and report figures from results/all_runs.csv."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fsobench import data
from fsobench.evaluate import fit_margin, scale
from fsobench.models import Linear
from run_benchmark import SOURCES, average, examples

ROOT = Path(__file__).parent
INK, MUTED, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": "#d0d0d0",
                     "axes.spines.top": False, "axes.spines.right": False})


def load():
    with open(ROOT / "results/all_runs.csv") as f:
        text = {"source", "target", "model", "margin"}
        return average([{k: v if k in text else float(v) for k, v in r.items()} for r in csv.DictReader(f)])


def share_below_floor(avg, horizon=20):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1), sharey=True, sharex=True)
    for ax, target in zip(axes, data.MEASURED):
        ax.axvline(5, color=MUTED, lw=1, ls="--")
        for y, source in enumerate(SOURCES[::-1]):
            f, a = (100 * avg[source, target, horizon, "linear", k]["below_floor"] for k in ("fixed", "adaptive"))
            ax.plot([f, a], [y, y], color="#d0d0d0", lw=2, zorder=1)
            ax.scatter(f, y, s=70, color=ORANGE, marker="s", zorder=2, label="Fixed margin")
            ax.scatter(a, y, s=70, color=BLUE, zorder=3, label="Adaptive margin")
            if f > 9:
                ax.text(f, y + 0.2, f"{f:.0f}%", ha="center", fontsize=9)
        ax.set_title(f"Tested on {target}", loc="left", fontsize=10.5)
        ax.set_ylim(-0.5, 3.6)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(4), [s.capitalize() for s in SOURCES[::-1]])
    axes[1].set_xlabel("Samples below the safe floor, % (dashed line: the 5% that was promised)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[:2], l[:2], loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(0.99, 1.0))
    fig.text(0.01, 0.945, "Trained on", color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(ROOT / "figures/below_floor.png", dpi=200)


def example_trace(target="500 m day", source="other links", start=3000, length=400):
    fit, (Xt, yt) = examples(source, target, 1, 0)
    model = Linear(1).fit(*fit)
    X, y = data.windows(data.split(data.load_measured()[target])[2], 1)
    X, y = X[start:start + length], y[start:start + length]
    pred, t = model.predict(X), np.arange(length) * data.STEP
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True, sharey=True, constrained_layout=True)
    for ax, kind, color, title in ((axes[0], "fixed", ORANGE, "Fixed margin"),
                                   (axes[1], "adaptive", BLUE, "Adaptive margin")):
        floor = pred - fit_margin(kind, Xt, yt, model.predict(Xt), 1) * scale(kind, X, 1)
        bad = y < floor
        ax.plot(t, y, color="#8a8a8a", lw=1, label="Measured power")
        ax.plot(t, floor, color=color, lw=1.6, label="Safe floor")
        ax.scatter(t[bad], y[bad], s=22, color="#dc3c3d", zorder=3, label="Below the floor")
        ax.set_title(f"{title}: {bad.mean():.0%} of these samples fall below the floor", loc="left", fontsize=10.5)
        ax.set_ylim(-3.6, 3)
        ax.legend(loc="lower right", ncol=3, frameon=False, fontsize=9)
        ax.set_ylabel("Power, dB")
    axes[1].set_xlabel("Time, s (samples with a gap are left out)")
    fig.savefig(ROOT / "figures/example_trace.png", dpi=200)


def recordings():
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.5), sharey=True, constrained_layout=True)
    for ax, (name, db) in zip(axes, data.load_measured().items()):
        ax.plot(np.arange(len(db)) * data.STEP / 60, db, color=BLUE, lw=0.3)
        ax.axvspan(0.6 * len(db) * data.STEP / 60, len(db) * data.STEP / 60, color="#f0f0f0", zorder=0)
        ax.set_title(name, loc="left", fontsize=10.5)
        ax.set_xlabel("Time, min (grey: test part)")
    axes[0].set_ylabel("Power, dB")
    fig.savefig(ROOT / "figures/recordings.png", dpi=200)


if __name__ == "__main__":
    (ROOT / "figures").mkdir(exist_ok=True)
    share_below_floor(load())
    example_trace()
    recordings()
