<div align="center">

# Safe Power Floors for Laser Links

**Does a margin learned in simulation hold on a real free-space optical (FSO) link?**

![Python](https://img.shields.io/badge/python-3.11%2B-257de0) [![tests](https://github.com/mahins32/fso-safe-power-floor/actions/workflows/tests.yml/badge.svg)](https://github.com/mahins32/fso-safe-power-floor/actions/workflows/tests.yml) ![Data](https://img.shields.io/badge/data-7%20measured%20records-f47230) ![License](https://img.shields.io/badge/code-MIT-666666)

[Report (PDF)](report/safe_power_floor_report.pdf) · [Word](report/safe_power_floor_report.docx) · [Results](results/summary.md) · [Quick start](#quick-start)

</div>

An FSO link that adapts its data rate must know how much power it can count on a few milliseconds from now. The usual answer is a forecast minus a safety margin. This project tests what happens when that margin is learned somewhere else: at another site, or only in simulation. The test uses seven measured records, from calm outdoor links to a heated laboratory chamber with fades of up to 36 dB.

![System model: the measured links, the receiver and the four training sources](figures/system_model.png)

## Main findings

The margin is set so that **5%** of samples should fall below the floor. These are misses. There are 84 test cases: 7 records, 4 training sources and 3 forecast horizons.

| Margin | Miss rate, all cases | Mean distance from 5% | Worst first 10 s | Quantile loss |
| --- | --- | --- | --- | --- |
| Fixed, in dB | 0% to **34%** | 6.4 points | 37% | 1.00 |
| Boosted trees, in dB | 0% to 25% | 3.8 points | 28% | 0.64 |
| Adaptive (scaled by recent variability) | 2.6% to 15.6% | 2.1 points | 16% | 0.56 |
| Fixed, with online correction | 4.8% to 5.6% | 0.1 points | 21% | 0.57 |
| **Adaptive, with online correction** | **5.0% to 5.2%** | **0.0 points** | **8%** | **0.56** |

- **The unit matters more than the model.** Measuring the margin in units of the signal's own recent variability helps a linear model and boosted trees alike.
- **Simulation can be enough.** Learned only from random simulated links, the adaptive margin has a 6% lower loss on average than a fixed margin learned on the link itself. It is better on four records and worse on three.
- **Online correction needs the scaling too.** Started in the heated chamber with a margin from calm sites, the corrected fixed margin needs 55 s to get its running miss rate below 10%. The adaptive one needs about 1 s.
- **The neural network did not win.** A linear model with 32 coefficients forecasts as well.

![Miss rate for each training source and record](figures/below_floor.png)

## How it works

1. Average the received power into 20 ms steps and keep the last 32 values.
2. Forecast the power 20, 40 or 100 ms ahead.
3. Measure how much the signal has been moving, multiply it by a factor `k`, and subtract that from the forecast. This is the safe floor.
4. After every miss raise `k` a little, after every hit lower it by much less.

The starting value of `k` is set with split conformal prediction on held-out data. The [report](report/safe_power_floor_report.pdf) gives the equations and an exact identity for step 4.

![Eight seconds of the heated chamber run with both floors](figures/example_trace.png)

## Quick start

```bash
git clone https://github.com/mahins32/fso-safe-power-floor.git
cd fso-safe-power-floor
pip install -r requirements.txt

python -m pytest                    # 25 tests, about 10 seconds
python run_benchmark.py --quick     # one seed, 20 ms ahead, about a minute
python run_benchmark.py             # the results in the report, about 10 minutes
python run_sensitivity.py           # the study of the settings, about a minute
python make_figures.py              # redraw the figures
```

No GPU is needed. The benchmark runs two jobs at a time by default. Use `--jobs 1` on a small laptop.

## Data

Seven records from three public datasets are included in processed form ([details and credits](data/README.md)).

| Record | Site | Length | Scintillation index | Deepest fade |
| --- | --- | --- | --- | --- |
| 42 m | Aveiro, outdoor | 60 min | 0.0015 | 7 dB |
| 500 m night | Athens, campus | 24 min | 0.0038 | 2 dB |
| 500 m day | Athens, campus | 12 min | 0.045 | 9 dB |
| chamber fan | Aveiro, laboratory | 9 min | 0.0009 | 2 dB |
| chamber heat | Aveiro, laboratory | 20 min | 0.33 | 36 dB |
| chamber mixed A | Aveiro, laboratory | 13 min | 0.59 | 32 dB |
| chamber mixed B | Aveiro, laboratory | 8 min | 0.27 | 24 dB |

Each record is split in time: 45% to fit the model, 15% to set the margin, 40% to test. Training on "other sites" leaves out every record from the target's own site.

## Repository

| Path | Contents |
| --- | --- |
| `fsobench/channel.py` | Gamma-Gamma fading simulator, driven by turbulence strength and speed |
| `fsobench/data.py` | Records, time splits and the four training sources |
| `fsobench/models.py` | Persistence, linear and neural forecasters |
| `fsobench/evaluate.py` | Margins, online correction, quantile regression baseline and scores |
| `tests/` | Checks against theory, for data leaks, for the floors and for the online identity |
| `results/cases.csv` | One line per case and method, with intervals. `all_runs.csv` has every seed |
| `figures/system_model.drawio` | Editable diagram, opens in [draw.io](https://app.diagrams.net) |

## Limits

- Strong turbulence was measured only in one laboratory chamber, on one afternoon. Long outdoor links, fog and rain are untested.
- The online correction holds the long-run average at 5%. It does not promise 5% in every minute, and misses are somewhat more frequent in calm moments than in rough ones.
- The receiver is assumed to measure its power at all times.
- The statistical tools are known (conformal prediction and its online form). To our knowledge, testing how a power margin moves between simulated and measured FSO links is new.

## Author

Saiful Mahin, undergraduate student, Department of Electrical and Electronic Engineering, University of Asia Pacific, Dhaka, Bangladesh.

## Citation

```bibtex
@techreport{mahin2026safepowerfloor,
  author = {Saiful Mahin},
  title  = {A Safe Power Floor for Laser Links: Does a Margin Learned in Simulation Hold on Real Ones?},
  year   = {2026},
  month  = {December},
  type   = {Technical report},
  url    = {https://github.com/mahins32/fso-safe-power-floor}
}
```

Code is released under the [MIT License](LICENSE). The recordings keep their CC BY 4.0 licence. Built with the help of Claude (Anthropic).
