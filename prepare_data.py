"""Rebuild data/links.npz from the original Zenodo files (about 60 MB).

You do not need this to run the benchmark: links.npz is already included.
Unpack the three archives listed in data/README.md, then run:
    python prepare_data.py FSO_14September_22H.mat Night_500m.txt Day_500m.txt
"""
import sys

import numpy as np
from scipy.io import loadmat

from fsobench.data import FILE, average_in_bins


def main(mat, night, day):
    dbm = loadmat(mat)["power_14S22"].ravel()
    traces = {"42 m": average_in_bins(np.arange(len(dbm)) / 10_000, 10 ** (dbm / 10))}
    for name, path in (("500 m night", night), ("500 m day", day)):
        traces[name] = average_in_bins(*np.genfromtxt(path, skip_header=1).T)
    out = {k: (v / np.nanmean(v)).astype(np.float32) for k, v in traces.items()}
    np.savez_compressed(FILE, **out)
    for k, v in out.items():
        print(f"{k}: {len(v)} samples, {np.isnan(v).mean():.1%} empty, "
              f"scintillation index {np.nanvar(v):.4f}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
