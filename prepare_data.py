"""Rebuild the files in data/ from the original Zenodo files (about 140 MB).

You do not need this to run the benchmark: the results are already included.
Unpack the archives listed in data/README.md into one folder, then run:
    python prepare_data.py FOLDER
"""
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from fsobench.data import FOLDER, average_in_bins

CHAMBER = {"chamber fan": "17_11_only_fan_mono", "chamber heat": "17_11_only_heaters_mono",
           "chamber mixed A": "17_11_heaters_fan_mono", "chamber mixed B": "17_11_heaters_fan_mono_41d"}


def chamber_dbm(path):
    """Detector counts to dBm, with the calibration in the authors' dataAnalyses_VA.m."""
    with open(path, encoding="latin1") as f:
        counts = [float(line.split(",")[0]) for line in f if line[0].isdigit()]
    return 0.0178 * np.array(counts) - 58.9417


def main(folder):
    def find(name):
        return next(p for p in Path(folder).rglob(name) if "channel estimation" not in str(p))
    fast = {"42 m": loadmat(find("FSO_14September_22H.mat"))["power_14S22"].ravel()}
    fast |= {name: chamber_dbm(find(file)) for name, file in CHAMBER.items()}

    def binned(step):  # these five were sampled at 10 kHz
        return {k: average_in_bins(np.arange(len(v)) / 10_000, 10 ** (v / 10), step) for k, v in fast.items()}
    slow = {f"500 m {t.lower()}": average_in_bins(*np.genfromtxt(find(f"{t}_500m.txt"), skip_header=1).T)
            for t in ("Night", "Day")}
    for file, traces in (("links.npz", binned(0.02) | slow), ("links_5ms.npz", binned(0.005))):
        out = {k: (v / np.nanmean(v)).astype(np.float32) for k, v in traces.items()}
        np.savez_compressed(FOLDER / file, **out)
        for k, v in out.items():
            print(f"{file} {k}: {len(v)} samples, {np.isnan(v).mean():.1%} empty")


if __name__ == "__main__":
    main(sys.argv[1])
