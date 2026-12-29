"""Draw the README and report figures from the files in results/ and data/."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fsobench import data
from fsobench.evaluate import margins
from fsobench.models import Linear
from run_benchmark import SOURCES

ROOT = Path(__file__).parent
INK, MUTED, GRID = "#1a1a1a", "#555555", "#e3e3e3"
TEAL, RED = "#1b8a6b", "#c23030"
LOOK = {"fixed": ("#d9601a", "s"), "rescaled once": ("#a0762a", "v"), "learned": ("#7a7a7a", "D"),
        "learned, scaled": ("#1b8a6b", "P"), "adaptive": ("#2f6db3", "o"),
        "fixed, online": ("#d9601a", "s"), "adaptive, online": ("#6b4fb8", "^")}
NAMES = {"fixed": "Fixed", "rescaled once": "Rescaled once", "learned": "Trees, in dB",
         "learned, scaled": "Trees, scaled", "adaptive": "Adaptive", "fixed, online": "Fixed, online",
         "adaptive, online": "Adaptive, online"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9.5, "text.color": INK,
                     "axes.edgecolor": "#8a8a8a", "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "xtick.direction": "in", "ytick.direction": "in",
                     "legend.fontsize": 8.5, "legend.frameon": False, "savefig.dpi": 300})
WIDTH = 6.6  # inches, the text width of the report


def load():
    with open(ROOT / "results/cases.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["model"] == "linear"]
    return {(r["source"], r["target"], int(r["horizon_ms"]), r["method"]):
            {k: float(v) for k, v in r.items() if k not in ("source", "target", "model", "method")} for r in rows}


def save(fig, name):
    fig.savefig(ROOT / f"figures/{name}.png")
    plt.close(fig)


def recordings():
    fig, axes = plt.subplots(2, 4, figsize=(WIDTH, 2.9), constrained_layout=True)
    for i, (ax, (name, db)) in enumerate(zip(axes.flat, data.load_measured().items())):
        t = np.arange(len(db)) * data.STEP / 60
        ax.axvspan(0.6 * t[-1], t[-1], color="#ececec", lw=0)
        ax.plot(t, db, color=TEAL, lw=0.25, rasterized=True)
        ax.set_title(f"({'abcdefg'[i]}) {name}", loc="left")
        ax.set_xlim(0, t[-1])
    ax = axes.flat[7]
    for name, db in data.load_measured().items():
        s = np.sort(np.abs(np.diff(db))[np.isfinite(np.diff(db))])
        ax.plot(s[::50], 1 - np.arange(len(s))[::50] / len(s), lw=1,
                color={"4": "#2f6db3", "5": "#d9601a", "c": "#6b4fb8"}[name[0]],
                label={"42 m": "42 m", "500 m day": "500 m", "chamber heat": "chamber"}.get(name))
    ax.set(xscale="log", yscale="log", xlim=(0.01, 30), ylim=(1e-3, 1))
    ax.set_title("(h) all links", loc="left")
    ax.set_xticks((0.01, 0.1, 1, 10), ("0.01", "0.1", "1", "10"))
    ax.set_yticks((1e-3, 1e-2, 0.1, 1), ("0.1%", "1%", "10%", "100%"))
    ax.minorticks_off()
    ax.legend(loc="lower left", handlelength=0.7, borderpad=0, labelspacing=0.1, handletextpad=0.3, fontsize=7.5)
    axes[0, 0].set_ylabel("Power, dB")
    axes[1, 0].set_ylabel("Power, dB")
    fig.supxlabel("(a) to (g): time in min, test part in grey. (h): share of 20 ms changes larger than x dB", fontsize=9)
    save(fig, "recordings")


def share_below_floor(cases, horizon=20):
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 2.7), sharey=True, sharex=True)
    links = data.MEASURED[::-1]
    for i, (ax, source) in enumerate(zip(axes, SOURCES)):
        ax.axvline(5, color=INK, lw=0.8, ls=(0, (4, 3)))
        for y, t in enumerate(links):
            f, a, o = (cases[source, t, horizon, m] for m in ("fixed", "adaptive", "adaptive, online"))
            ax.plot([100 * f["below_floor"], 100 * a["below_floor"]], [y, y], color="#c9c9c9", lw=1, zorder=1)
            for r, m, dy in ((f, "fixed", 0), (a, "adaptive", 0), (o, "adaptive, online", -0.28)):
                ax.scatter(100 * r["below_floor"], y + dy, s=22, color=LOOK[m][0], marker=LOOK[m][1], zorder=3,
                           lw=0, label=NAMES[m])
        ax.set_title(f"({'abcd'[i]}) {source}", loc="left")
        ax.set_yticks(range(7), links)
        ax.set(xlim=(-2, 38), ylim=(-0.6, 6.5), xticks=(0, 5, 10, 20, 30))
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[:3], l[:3], loc="upper right", ncol=3, handletextpad=0.1, columnspacing=1)
    fig.text(0.01, 0.945, "Learned from:", fontsize=9)
    fig.supxlabel("Samples below the safe floor, % (dashed line: the 5% that was promised)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=0.6)
    save(fig, "below_floor")


def loss_and_conditions(cases):
    order = list(NAMES)[::-1]
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 2.6), sharey=True, width_ratios=(1.15, 1))
    marks = dict(zip(SOURCES, (("#1b8a6b", "o"), ("#2f6db3", "s"), ("#a0762a", "D"), ("#c23030", "^"))))
    for y, m in enumerate(order):
        for j, s in enumerate(SOURCES):
            ratio = [np.log(r["pinball_db"] / cases["same link", t, h, "fixed"]["pinball_db"])
                     for (src, t, h, mm), r in cases.items() if (src, mm) == (s, m)]
            left.scatter(np.exp(np.mean(ratio)), y + 0.12 * (1.5 - j), s=20, color=marks[s][0], marker=marks[s][1],
                         lw=0, label=s, zorder=3)
        rows = [r for (*_, mm), r in cases.items() if mm == m]
        for key, dy, c in (("calm_quarter", 0.15, "#2f6db3"), ("rough_quarter", -0.15, "#d9601a")):
            v = 100 * np.array([r[key] for r in rows])
            right.plot([v.min(), v.max()], [y + dy] * 2, color=c, lw=2.2, solid_capstyle="round", zorder=2,
                       label={"calm_quarter": "calmest quarter", "rough_quarter": "roughest quarter"}[key])
            right.scatter(np.median(v), y + dy, s=14, color="white", edgecolor=c, zorder=3)
    left.axvline(1, color=INK, lw=0.8, ls=(0, (4, 3)))
    left.set(xscale="log", xlim=(0.78, 3.1), xlabel="Quantile loss (lower is better)")
    left.set_xticks((0.8, 1, 1.5, 2, 3), ("0.8", "1", "1.5", "2", "3"))
    left.minorticks_off()
    left.set_yticks(range(len(order)), [NAMES[m] for m in order])
    left.set_title("(a) Loss relative to a fixed margin\nlearned on the link itself", loc="left")
    right.axvline(5, color=INK, lw=0.8, ls=(0, (4, 3)))
    right.set(xlabel="Samples below the floor, %", xlim=(-1, 39))
    right.set_title("(b) Misses in calm and rough moments,\nrange over all 84 cases", loc="left")
    for ax, n in ((left, 4), (right, 2)):
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        h, l = ax.get_legend_handles_labels()
        ax.legend(h[:n], l[:n], loc="lower right", handletextpad=0.3, labelspacing=0.3)
    fig.tight_layout()
    save(fig, "loss")


def example_trace(target="chamber heat", source="random simulation", start=18160, length=400):
    fit, tune = data.examples(source, target, 1, 0)
    model = Linear(1).fit(*fit)
    X, y = data.windows(data.split(data.load_measured()[target])[2], 1)
    pred = model.predict(X)
    m = margins(tune, model.predict(tune[0]), (X, y), pred, 1)
    part, t = slice(start, start + length), np.arange(length) * data.STEP
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 3.3), sharex=True, sharey=True, constrained_layout=True)
    for i, (ax, kind) in enumerate(zip(axes, ("fixed", "adaptive, online"))):
        floor = (pred - m[kind])[part]
        bad = y[part] < floor
        ax.plot(t, y[part], color=TEAL, lw=0.8, label="measured power")
        ax.plot(t, floor, color=LOOK[kind][0], lw=1.1, label="safe floor")
        ax.scatter(t[bad], y[part][bad], s=12, facecolor="none", edgecolor=RED, lw=0.9, zorder=3, label="miss")
        ax.set_title(f"({'ab'[i]}) {NAMES[kind]}: {bad.mean():.0%} of these samples are misses", loc="left")
        ax.legend(loc="lower left", ncol=3, handlelength=1.5)
        ax.set(ylabel="Power, dB", xlim=(0, t[-1]))
    axes[1].set_xlabel("Time, s")
    save(fig, "example_trace")


def start_up(target="chamber heat", source="other sites"):
    """How fast each online rule recovers from a margin learned at a calm site."""
    fit, tune = data.examples(source, target, 1, 0)
    model = Linear(1).fit(*fit)
    X, y = data.windows(data.split(data.load_measured()[target])[2], 1)
    pred = model.predict(X)
    m = margins(tune, model.predict(tune[0]), (X, y), pred, 1)
    fig, ax = plt.subplots(figsize=(WIDTH * 0.62, 2.2), constrained_layout=True)
    for kind, dash in (("fixed", (0, (2, 1.5))), ("fixed, online", "-"), ("adaptive", (0, (2, 1.5))),
                       ("adaptive, online", "-")):
        below = np.cumsum(y < pred - m[kind]) / np.arange(1, len(y) + 1)
        t = np.arange(1, len(y) + 1) * data.STEP
        ax.plot(t[50:], 100 * below[50:], color=LOOK[kind][0], ls=dash, lw=1.3, label=NAMES[kind])
    ax.axhline(5, color=INK, lw=0.8, ls=(0, (4, 3)))
    ax.set(xscale="log", xlim=(1, 480), ylim=(0, 54), xlabel="Time since the link started, s",
           ylabel="Misses so far, %")
    ax.set_xticks((1, 10, 100), ("1", "10", "100"))
    ax.legend(loc="upper right", ncol=2)
    save(fig, "start_up")


if __name__ == "__main__":
    (ROOT / "figures").mkdir(exist_ok=True)
    cases = load()
    recordings()
    share_below_floor(cases)
    loss_and_conditions(cases)
    example_trace()
    start_up()
