---
title: "A Safe Power Floor for Laser Links: Does a Margin Learned in Simulation Hold on Real Ones?"
author:
  - Saiful Mahin
  - Undergraduate student, Department of Electrical and Electronic Engineering, University of Asia Pacific, Dhaka, Bangladesh
date: Technical report, 29 December 2026
---

::: {custom-style="Abstract"}
**Abstract.** A free-space optical link that adapts its data rate needs a power level it can count on a moment from now. The usual choice is a forecast minus a margin, and the margin is often tuned in simulation or on another link. We test what happens to that margin on three measured outdoor links of 42 m and 500 m. A forecaster predicts the received power 20 to 100 ms ahead, and a margin is set so that 5% of samples should fall below the resulting floor. Training data comes from four places: the same link earlier in time, the other links, a simulation matched to the link, and a simulation of random links. A fixed margin in decibels breaks down. Depending on where it was tuned, between 0% and 37% of samples fall below the floor. When the same margin is scaled by the variability of the last 0.64 s, the share stays between 3.7% and 7.5% in all 36 cases, including those that used no measured data at all. On the two calmer links the scaled margin also costs about 1.1 dB less than a fixed margin tuned on random simulated links. A neural network forecasts no better than a linear model. The scaled margin has no formal guarantee on a new link, and most of its measured shares differ from 5% by more than chance. The code, the processed recordings and all results are in the project repository.
:::

# 1 Introduction

A free-space optical (FSO) link sends data through open air on a narrow laser beam. It needs no radio licence and offers a very wide bandwidth, but air is a poor cable. Pockets of warm and cool air bend the beam, and the received power rises and falls within milliseconds [1]. A link that adapts its data rate must therefore answer a small question many times per second: how much power will certainly be there when the next block of data arrives?

The common answer is a forecast minus a margin. Guiomar et al. [2] averaged the last three signal-to-noise readings on a 55 m link and subtracted a fixed 2 dB before choosing the bit rate. The margin decides whether the scheme works. If it is too small, data is lost. If it is too large, capacity is wasted on every calm day.

Margins have to be tuned on something. A new link has no history, so its designer turns to simulation or to recordings from another site. Whether the result still holds after the move is rarely checked. Forecasting work on FSO links reports how close the forecast is [3], which says little about how often reality ends up below a promised level. In radio, 2026 brought methods that keep an error rate near its target as the channel drifts [4], [5]. We found no such test on measured optical links.

This report makes three contributions.

1. A test of transfer. Forecasters and margins are trained on four kinds of data, from full knowledge of the link to none, and tested on the same three measured links. All data is public.
2. A margin that moves between links. Dividing by the recent variability of the signal keeps the share of samples below the floor between 3.7% and 7.5% when 5% was intended. A fixed margin ranges from 0% to 37%.
3. Results that did not favour the more complex choice. A neural network gives no useful gain over a linear model, and a simulation copied from the target link does no better than a simulation of random links.

The scaling itself is known in statistics as locally weighted conformal prediction [6]. What is new here, to our knowledge, is the evidence that it carries a power margin from simulated to measured FSO links.

# 2 Closest earlier work

Table 1 lists the works nearest to this one. Vorontsov et al. [3] forecast fiber-coupled power on a 7 km path with convolutional networks. Their error grows from 13.9% in low turbulence to 66.6% in strong turbulence at 20 steps ahead, so a forecast alone is least reliable when it matters most. Islam et al. [7] recognise the strength of turbulence from a waveform. Guiomar et al. [2] adapt the rate of a real link with a fixed margin. The two radio studies [4], [5] control the error rate online with conformal methods, which turn past errors into a calibrated limit.

::: {custom-style="Table Caption"}
Table 1. The closest works. Entries for [3], [4] and [5] are based on their abstracts.
:::

| Work | Link | Output | Error limit stated |
|:-------------|:----------------------|:----------------------------|:-----------------------|
| Guiomar et al. [2] | optical, 55 m, measured | bit rate | fixed 2 dB margin |
| Vorontsov et al. [3] | optical, 7 km, measured and simulated | power, 10 to 20 steps ahead | none |
| Islam et al. [7] | optical, 172 m, indoor | turbulence level | none |
| Minotti et al. [4] | 5G radio, real traces | coding scheme | near 10%, controlled online |
| Batra et al. [5] | radio, standard channel models | coding scheme | 10%, controlled online |
| This report | optical, 42 m and 500 m, measured | power floor, 20 to 100 ms ahead | 5%, tested after transfer |

# 3 System model

Figure 1 shows the link, the processing in the receiver and the four sources of training data. A laser at 1550 nm sends a beam over a distance $L$. The receiver measures the optical power and averages it over 20 ms.

![Figure 1. System model. The receiver turns the last 0.64 s of power into a forecast and a margin. Their difference is the floor that a rate controller could rely on. Dashed lines mark what is learned from training data.](figures/system_model.png){width=15.8cm}

## 3.1 Strength of the fading

The simulated power relative to its mean is $I = XY$, where $X$ describes large eddies and $Y$ small ones. Both follow Gamma distributions with unit mean, so $I$ has the Gamma-Gamma density [8]

EQ $f(I)=\dfrac{2(\alpha\beta)^{(\alpha+\beta)/2}}{\Gamma(\alpha)\,\Gamma(\beta)}\,I^{(\alpha+\beta)/2-1}\,K_{\alpha-\beta}\!\left(2\sqrt{\alpha\beta I}\right)$

where $\Gamma$ is the Gamma function and $K_\nu$ the modified Bessel function of the second kind. The shapes $\alpha$ and $\beta$ depend on the Rytov variance

EQ $\sigma_R^2 = 1.23\,C_n^2\left(\dfrac{2\pi}{\lambda}\right)^{7/6}L^{11/6}$

with the turbulence strength $C_n^2$ and the wavelength $\lambda$. For a plane wave [9],

EQ $\dfrac{1}{\alpha}=\exp\!\left(\dfrac{0.49\,\sigma_R^2}{(1+1.11\,\sigma_R^{12/5})^{7/6}}\right)-1$

EQ $\dfrac{1}{\beta}=\exp\!\left(\dfrac{0.51\,\sigma_R^2}{(1+0.69\,\sigma_R^{12/5})^{5/6}}\right)-1$

The variance of $I$ is the scintillation index, $\sigma_I^2 = 1/\alpha + 1/\beta + 1/(\alpha\beta)$. It is the usual measure of how deep the fading is.

## 3.2 Speed of the fading

Wind carries the eddies across the beam. An eddy of the size of the Fresnel zone passes in the time

EQ $\tau = \dfrac{\sqrt{\lambda L}}{v}$

where $v$ is the wind speed across the beam. The Gaussian process behind $Y$ has the correlation $e^{-(\Delta t/\tau)^{5/3}}$ at a time lag $\Delta t$. The process behind $X$ is five times slower, which is our assumption. Mapping these processes to Gamma distributions leaves (1) exact at every instant.

# 4 From a forecast to a safe floor

## 4.1 Forecast

Let $x_n$ be the power in dB at step $n$, one step being 20 ms. The receiver sees the last $H=32$ values and forecasts $x_{n+h}$. It first measures its own recent variability, the typical change over one forecast horizon,

EQ $s_n=\sqrt{\dfrac{1}{H-h}\displaystyle\sum_{i=n-H+h+1}^{n}\left(x_i-x_{i-h}\right)^2}+\varepsilon$

with $\varepsilon=0.01$ dB. The forecast is

EQ $\hat{x}_{n+h}=x_n+s_n\,g\!\left(\dfrac{x_{n-1}-x_n}{s_n},\dots,\dfrac{x_{n-H+1}-x_n}{s_n}\right)$

The function $g$ is either a ridge regression or a neural network with two hidden layers of 64 and 32 units. It sees the shape of the recent signal, never its level or its scale. The baseline sets $g=0$ and repeats the latest value.

## 4.2 Margin

A floor is the forecast minus a margin. We compare

EQ $F^{\text{fix}}_{n+h}=\hat{x}_{n+h}-q \quad\text{and}\quad F^{\text{ada}}_{n+h}=\hat{x}_{n+h}-k\,s_n$

The fixed margin $q$ is a number of decibels. The adaptive margin grows and shrinks with $s_n$. Both are set on $M$ tuning examples that the forecaster has not seen. For the adaptive margin, each example gives the ratio

EQ $r_j=\dfrac{\hat{x}_{j+h}-x_{j+h}}{s_j}$

and $k$ is the $m$-th smallest of the $M$ ratios, where $m$ is $(M+1)(1-\delta)$ rounded up and $\delta=0.05$. The fixed margin uses the same rule without the division. If tuning and test samples were exchangeable, at most 5% of test samples would fall below the floor on average [6]. Samples from another link, or from a later hour, are not exchangeable, and the experiment measures the damage.

There is a simple reason to expect the division to help. Suppose one link fades like another but with every change in dB multiplied by $c$. Then $s_n$, the forecast change and the forecast error are all multiplied by $c$ (apart from the tiny $\varepsilon$), and the ratio in (9) stays the same. The factor $k$ is still correct, while $q$ is wrong by the factor $c$.

# 5 Data and experiment

## 5.1 Measured links

Table 2 describes the recordings [10], [11]. We averaged each into 20 ms bins, which puts them on a common time grid. Some bins of the 500 m recordings are empty because the power meter sampled unevenly. Examples whose latest or future value is missing were dropped. A fourth public recording, over 55 m in sun and rain [12], has one sample every 4 s, too few to follow the fading, so we left it out.

::: {custom-style="Table Caption"}
Table 2. Measured links after averaging. The scintillation index is computed within 10 s blocks, which removes slow drift.
:::

| Link | Original rate | Length | Samples | Empty bins | Scintillation index |
|:--------------|:-------------|:----------|:----------|:-----------|:-----------|
| 42 m | 10 kHz | 60 min | 180,001 | 0.0% | 0.0015 |
| 500 m, night | about 100 Hz | 24 min | 72,521 | 10.0% | 0.0039 |
| 500 m, day | about 100 Hz | 12 min | 35,003 | 6.4% | 0.060 |

The links differ in useful ways (Figure 2). The night link is calm and steady. The day link fades 15 times more strongly by its scintillation index, and gets rougher towards the end. The 42 m link fades least, but its level falls by about 6 dB in the test part. The data does not say why.

![Figure 2. The three recordings. The first 45% fits the forecaster, the next 15% sets the margin, and the grey part is used for testing only.](figures/recordings.png){width=15.8cm}

## 5.2 Training data

Every forecaster and margin is trained on one of four sources and tested on the last 40% of each recording.

1. Same link: the first 60% of the same recording.
2. Other links: the first 60% of the two other recordings, in equal numbers.
3. Matched simulation: 20 minutes simulated with the distance and wind of the target link, and with $C_n^2$ chosen to match its scintillation index in the first 45%.
4. Random simulation: 40 links of 60 s each, with parameters drawn from Table 3. Nothing about the target link is used.

::: {custom-style="Table Caption"}
Table 3. Parameters of the random simulation, drawn log-uniformly.
:::

| Quantity | Range |
|:-----------------------------|:-----------------------------|
| Distance $L$ | 40 to 1000 m |
| Wind across the beam $v$ | 1 to 8 m/s |
| Turbulence strength $C_n^2$ | 10^−15^ to 3 × 10^−13^ m^−2/3^ |
| Wavelength $\lambda$ | 1550 nm |

The wind speeds for the 500 m links were reported with the data, 1.09 m/s at night and 2.75 m/s by day. No wind was reported for the 42 m link, and we assumed 2 m/s. Simulated power is averaged over 20 ms like the measured power.

## 5.3 Scores

The first score is the share of test samples below the floor, which should be 5%. Its 95% interval comes from resampling blocks of 10 s, because neighbouring samples are not independent. The second is the average margin in dB, the price of the floor. The third is the forecast gain, 1 − RMSE/RMSE~0~, where RMSE~0~ belongs to the baseline that repeats the latest value. Horizons are 20, 40 and 100 ms. Every run was repeated with three random seeds, and tables show the mean. No setting was tuned on test data.

# 6 Results

## 6.1 The fixed margin does not travel

Figure 3 and Table 4 show the main result. A fixed margin learned from the other links fails on the 500 m day link, where 36.7% of samples fall below a floor that allowed 5%. The other links are calm, so the margin is only 0.27 dB, and the day link regularly moves by more than that in 20 ms. In the opposite direction the margin is far too careful. Trained on random simulated links it is 1.41 dB, and on the two calmer links almost no sample falls below the floor. It also depends on luck: across three random seeds its share on the day link moved between 5.1% and 10.8%, against 6.8% to 7.2% for the adaptive margin.

Even the link's own past is not a safe guide. The day link gets rougher in its last minutes, and the fixed margin tuned on its earlier part lets 11.9% of samples through.

![Figure 3. Share of samples below the safe floor, 20 ms ahead, linear forecaster. Each row is one source of training data.](figures/below_floor.png){width=15.8cm}

::: {custom-style="Table Caption"}
Table 4. Results 20 ms ahead with the linear forecaster. The range in brackets is the 95% interval.
:::

| Tested on | Trained on | Forecast gain | Below fixed floor | Below adaptive floor |
|:------------|:------------------|:-----------|:-----------|:-----------------------|
| 42 m | same link | 11.0% | 8.1% | 5.4% (5.2 to 5.5) |
| | other links | 8.7% | 0.0% | 4.0% (3.9 to 4.1) |
| | matched simulation | 10.4% | 0.0% | 6.0% (5.7 to 6.4) |
| | random simulation | 11.9% | 0.0% | 4.7% (4.6 to 4.9) |
| 500 m, night | same link | 9.0% | 4.1% | 5.3% (5.1 to 5.5) |
| | other links | 8.3% | 0.1% | 5.5% (5.3 to 5.7) |
| | matched simulation | 6.1% | 8.0% | 6.2% (5.9 to 6.4) |
| | random simulation | 6.4% | 0.0% | 6.2% (5.9 to 6.4) |
| 500 m, day | same link | 8.4% | 11.9% | 4.8% (4.5 to 5.0) |
| | other links | 8.3% | 36.7% | 6.6% (6.2 to 7.1) |
| | matched simulation | 7.2% | 10.1% | 6.2% (5.7 to 6.7) |
| | random simulation | 6.6% | 7.7% | 7.0% (6.4 to 7.6) |

## 6.2 The adaptive margin does

With the adaptive margin, all twelve rows of Table 4 lie between 4.0% and 7.0%. Over all three horizons the range is 3.7% to 7.5%. The worst single minute of any test reaches 9.9%, against 39.6% for the fixed margin. Figure 4 shows why. The adaptive floor drops when the signal becomes rough and moves closer when it settles.

![Figure 4. Eight seconds of the 500 m day link, 20 ms ahead. Both floors were learned from the other two links.](figures/example_trace.png){width=15.8cm}

A wide margin could also hide errors at the price of capacity. Table 5 shows that this is not what happens. After training on random simulated links, the adaptive margin is 1.17 dB smaller than the fixed one on the 42 m link and 1.10 dB smaller on the night link. On the rough day link it is 0.10 dB larger.

::: {custom-style="Table Caption"}
Table 5. Average margin in dB, 20 ms ahead, after training on random simulated links.
:::

| Tested on | Fixed margin | Adaptive margin |
|:------------------|:------------------|:------------------|
| 42 m | 1.41 | 0.24 |
| 500 m, night | 1.41 | 0.31 |
| 500 m, day | 1.41 | 1.50 |

## 6.3 What the forecast adds

The forecast improves on the latest value by 6% to 12% at 20 ms and by 20% to 22% at 100 ms. At 100 ms the source of the training data hardly matters. Random simulation gives nearly the same gain there as the history of the link itself.

The neural network is at best level with the linear model, and in the worst case 1.5 percentage points behind it. At this time scale the recent past holds little that a straight-line model misses. The linear model has 32 coefficients and runs on any processor, so we recommend it.

# 7 Discussion

The practical message is short. A designer without recordings from the site can tune the factor $k$ in simulation and let the link supply its own scale. In our tests this came within 2.6 percentage points of the intended 5%. The simulation did not need to resemble the link. Matching distance, wind and turbulence strength brought no clear benefit over random links, probably because $s_n$ already carries the information that the matching was meant to provide.

The results have limits, and some of them are serious.

The adaptive floor is not guaranteed. In only 6 of 36 cases does the 95% interval contain 5%. The errors are small but real, and on the day link they are mostly on the unsafe side. A system with a strict limit should aim below its target or keep correcting the factor while it runs, as radio methods now do [4], [5].

Three recordings from two sites are a small sample. The longest path is 500 m and the strongest scintillation index is 0.06, which is weak turbulence. Longer links, strong turbulence, fog and rain remain untested. Power was averaged over 20 ms, so faster fades are invisible here. The empty bins of the 500 m recordings remove some samples from the test, and we cannot tell whether fades caused any of them. Finally, we measured power and not data. How many bits the smaller margin is worth depends on the modem.

The next step is to let the floor choose the modulation and coding scheme, with feedback that arrives late, and to correct the factor $k$ online.

# 8 Conclusion

A margin in decibels learned on one laser link, or in simulation, says little about another link. Its miss rate ranged from 0% to 37% when 5% was intended. Expressed as a multiple of the link's recent variability, the same margin gave 3.7% to 7.5% on all three measured links, even when it was learned from simulated links alone. The change needs no extra hardware.

# Data and code

The repository contains the code, tests, processed recordings and all results. The measured data belongs to its authors [10], [11] and is shared under the CC BY 4.0 licence.

# Acknowledgment

The code, experiments and text were prepared with the help of the AI assistant Claude (Anthropic) under the author's direction.

# References

::: {custom-style="Reference"}
[1] M. A. Khalighi and M. Uysal, "Survey on free space optical communication: A communication theory perspective," IEEE Commun. Surveys Tuts., vol. 16, no. 4, pp. 2231-2258, 2014, doi: 10.1109/COMST.2014.2329501.

[2] F. P. Guiomar et al., "High-capacity and rain-resilient free-space optics link enabled by time-adaptive probabilistic shaping," in Proc. ECOC, 2019, doi: 10.1049/cp.2019.0864. Preprint: arXiv:1907.12120.

[3] M. A. Vorontsov, P. S. Saggu, T. Weyrauch, and A. M. Scott, "Time-ahead forecasting of fiber-coupled signals using temporal convolutional networks for free-space optical links," Appl. Opt., vol. 65, no. 19, p. H43, 2026.

[4] E. Minotti, G. Dong, and G. Koudouridis, "Adaptive conformal prediction for 5G link adaptation under distribution shift," in Proc. Mach. Learn. Res., vol. 329, pp. 1049-1052, 2026.

[5] S. Batra et al., "Distribution-free adaptive modulation and coding via online conformal inference under non-stationary fading," in AI4NextG Workshop at ICML, 2026.

[6] J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani, and L. Wasserman, "Distribution-free predictive inference for regression," J. Amer. Stat. Assoc., vol. 113, no. 523, pp. 1094-1111, 2018, doi: 10.1080/01621459.2017.1307116.

[7] M. Z. Islam, E. Abele, F. F. Hossain, A. Ahmad, S. Ekin, and J. F. O'Hara, "Free-space optical channel turbulence prediction: A machine learning approach," arXiv:2405.16729, 2024.

[8] M. A. Al-Habash, L. C. Andrews, and R. L. Phillips, "Mathematical model for the irradiance probability density function of a laser beam propagating through turbulent media," Opt. Eng., vol. 40, no. 8, pp. 1554-1562, 2001.

[9] L. C. Andrews and R. L. Phillips, Laser Beam Propagation through Random Media, 2nd ed. SPIE, 2005.

[10] F. P. Guiomar, M. A. Fernandes, J. L. Nascimento, and P. P. Monteiro, "800G coherent FSO demonstration: Datasets and post-processing routines," Zenodo, 2022, doi: 10.5281/zenodo.5819082.

[11] P. Kourelias et al., "DS3 intra-campus and inter-campus FSO links characterization campaign for polarization-encoded QKD, LAIQA WP8, v1.0," Zenodo, 2025, doi: 10.5281/zenodo.15776230.

[12] F. P. Guiomar et al., "Experimental characterization of optical received power in an outdoor free-space optics link," Zenodo, 2020, doi: 10.5281/zenodo.3708496.
:::
