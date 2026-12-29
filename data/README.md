# Data

`links.npz` holds three outdoor FSO recordings, averaged into 20 ms bins and divided by their mean power. Empty bins are NaN.

| Name | Source | Authors | Licence |
| --- | --- | --- | --- |
| `42 m` | [zenodo.5819082](https://doi.org/10.5281/zenodo.5819082), `FSO_14September_22H.mat` | F. P. Guiomar, M. A. Fernandes, J. L. Nascimento, P. P. Monteiro | CC BY 4.0 |
| `500 m night`, `500 m day` | [zenodo.15776230](https://doi.org/10.5281/zenodo.15776230), `Night_500m.rar`, `Day_500m.rar` | P. Kourelias, A. Ntanos, A. Stathis, N. Lyras, G. Giannoulis, H. Avramopoulos | CC BY 4.0 |

Changes made: conversion from dBm to linear power (42 m), averaging into bins, normalisation. `prepare_data.py` repeats these steps from the original files.
