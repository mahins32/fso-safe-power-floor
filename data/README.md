# Data

`links.npz` holds seven measured FSO records, averaged into 20 ms bins and divided by their mean power. Empty bins are NaN. `links_5ms.npz` holds the five records that were sampled at 10 kHz, in 5 ms bins.

| Name | Source | Authors | Licence |
| --- | --- | --- | --- |
| `42 m` | [zenodo.5819082](https://doi.org/10.5281/zenodo.5819082), `FSO_14September_22H.mat` | F. P. Guiomar, M. A. Fernandes, J. L. Nascimento, P. P. Monteiro | CC BY 4.0 |
| `500 m night`, `500 m day` | [zenodo.15776230](https://doi.org/10.5281/zenodo.15776230), `Night_500m.rar`, `Day_500m.rar` | P. Kourelias, A. Ntanos, A. Stathis, N. Lyras, G. Giannoulis, H. Avramopoulos | CC BY 4.0 |
| `chamber fan` | [zenodo.7351605](https://doi.org/10.5281/zenodo.7351605), `17_11_only_fan_mono` | V. F. Correia | CC BY 4.0 |
| `chamber heat` | same, `17_11_only_heaters_mono` | V. F. Correia | CC BY 4.0 |
| `chamber mixed A` | same, `17_11_heaters_fan_mono` | V. F. Correia | CC BY 4.0 |
| `chamber mixed B` | same, `17_11_heaters_fan_mono_41d` | V. F. Correia | CC BY 4.0 |

Changes made: detector counts to dBm with the calibration in the authors' script (chamber), dBm to linear power, averaging into bins, normalisation. `prepare_data.py` repeats these steps from the original files.
