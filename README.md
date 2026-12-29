<div align="center">

# Safe Power Floors for Laser Links

**Does a margin learned in simulation hold on a real free-space optical (FSO) link?**

![Python](https://img.shields.io/badge/python-3.11%2B-257de0) [![tests](https://github.com/mahins32/fso-safe-power-floor/actions/workflows/tests.yml/badge.svg)](https://github.com/mahins32/fso-safe-power-floor/actions/workflows/tests.yml) ![Data](https://img.shields.io/badge/data-3%20measured%20links-f47230) ![License](https://img.shields.io/badge/code-MIT-666666)

[Report (PDF)](report/safe_power_floor_report.pdf) · [Results](results/summary.md) · [Quick start](#quick-start)

</div>

An FSO link that adapts its data rate must know how much power it can count on a few milliseconds from now. The usual answer is a forecast minus a safety margin. This project tests what happens when that margin is learned somewhere else: on another link, or only in simulation.

![Share of samples below the safe floor for each training source and link](figures/below_floor.png)

## Main findings

The floor is set so that **5%** of samples should fall below it.

| | Fixed margin (dB) | Adaptive margin (this project) |
| --- | --- | --- |
| Samples below the floor, all 36 cases | 0% to **37%** | **3.7% to 7.5%** |
| Worst single minute | 40% | 10% |
| Average margin on the two calm links, trained on random simulation | 1.41 dB | **0.24 and 0.31 dB** |

- **Simulation is enough if you scale it.** Dividing by the signal's own variability over the last 0.64 s lets a margin learned on random simulated links work on real ones.
- **The neural network did not win.** A 32-coefficient linear model forecasts as well or better, so that is the recommended model.
- **It is not a guarantee.** Most measured shares still differ from 5% by more than chance.

## How it works

![System model](figures/system_model.png)

1. Average the received power into 20 ms steps and keep the last 32 values.
2. Forecast the power 20, 40 or 100 ms ahead.
3. Measure how much the signal has been moving, multiply it by a factor `k`, and subtract that from the forecast.

`k` is set with split conformal prediction on held-out data. The four training sources are the same link earlier in time, the other links, a simulation matched to the link, and a simulation of random links.

![Eight seconds of the 500 m day link with both floors](figures/example_trace.png)

## Quick start

```bash
git clone https://github.com/mahins32/fso-safe-power-floor.git
cd fso-safe-power-floor
pip install -r requirements.txt

python -m pytest                    # 18 tests, about 10 seconds
python run_benchmark.py --quick     # one seed, 20 ms ahead, under a minute
python run_benchmark.py             # the results in the report, a few minutes
python make_figures.py              # redraw the figures
```

No GPU is needed. The benchmark runs two jobs at a time by default. Use `--jobs 1` on a small laptop.

## Data

Three outdoor recordings from two public datasets are included in processed form ([details and credits](data/README.md)).

| Link | Length | Fading |
| --- | --- | --- |
| 42 m | 60 min | very weak, with a slow 6 dB drop |
| 500 m, night | 24 min | weak and steady |
| 500 m, day | 12 min | 15 times stronger than at night (scintillation index) |

Each recording is split in time: 45% to fit the model, 15% to set the margin, 40% to test.

## Repository

| Path | Contents |
| --- | --- |
| `fsobench/channel.py` | Gamma-Gamma fading simulator, driven by distance, wind and turbulence |
| `fsobench/data.py` | Recordings, time splits and training sources |
| `fsobench/models.py` | Persistence, linear and neural forecasters |
| `fsobench/evaluate.py` | Safe floors, scores and confidence intervals |
| `tests/` | Checks against theory, for data leaks and for the floors |
| `results/all_runs.csv` | Every run behind the tables |
| `figures/system_model.drawio` | Editable diagram, opens in [draw.io](https://app.diagrams.net) |

## Limits

- Three recordings from two sites, up to 500 m, all in weak turbulence. Strong turbulence, fog and rain are untested.
- Power is averaged over 20 ms, so faster fades are not visible.
- The wind speed on the 42 m link was not recorded. The matched simulation assumes 2 m/s.
- The scaling is a known statistical method (locally weighted conformal prediction). To our knowledge, testing it between simulated and measured FSO links is new.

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
