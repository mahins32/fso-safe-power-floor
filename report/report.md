---
title: "A Safe Power Floor for Laser Links: Does a Margin Learned in Simulation Hold on Real Ones?"
author:
  - Saiful Mahin
  - Undergraduate student, Department of Electrical and Electronic Engineering, University of Asia Pacific, Dhaka, Bangladesh
date: Technical report, 29 December 2026
---

::: {custom-style="Abstract"}
**Abstract.** A free-space optical link that adapts its data rate needs a power level it can count on a moment from now. The usual choice is a forecast minus a margin, and the margin is often tuned in simulation or on another link. We test what happens to that margin on seven measured records from three sites: outdoor links of 42 m and 500 m, and a laboratory chamber whose heaters and fans cause fades of up to 36 dB. The margin is set so that 5% of samples should fall below the resulting floor. When it is a fixed number of decibels, between 0% and 34% do. Scaling the margin by the variability of the last 0.64 s cuts the average distance from 5% from 6.4 to 2.1 percentage points and the quantile loss by 44%. Learned only from simulated random links, the scaled margin has a 6% lower quantile loss on average than a fixed margin learned on the target link itself, although it is not better on every link. Its miss rate still reaches 15.6% in the worst case. A one-line online correction brings all 84 cases to between 5.0% and 5.2%, and the scaling lets this correction work within seconds where a fixed margin needs about a minute. A neural network forecasts no better than a linear model. Code, processed records and all results are in the project repository.
:::

# 1 Introduction

A free-space optical (FSO) link sends data through open air on a narrow laser beam. It needs no radio licence and offers a very wide bandwidth, but air is a poor cable. Pockets of warm and cool air bend the beam, and the received power rises and falls within milliseconds [1]. A link that adapts its data rate must therefore answer a small question many times per second: how much power will be there when the next block of data arrives?

The common answer is a forecast minus a margin. Guiomar et al. [2] averaged the last three signal-to-noise readings on a 55 m link and subtracted a fixed 2 dB before choosing the bit rate. The margin decides whether the scheme works. If it is too small, data is lost. If it is too large, capacity is wasted on every calm day.

Margins have to be tuned on something. A new link has no history, so its designer turns to simulation or to records from another site. Whether the result still holds after the move is rarely checked. Forecasting work on FSO links reports how close the forecast is [3], which says little about how often the power ends up below a promised level. In radio, 2026 brought methods that keep an error rate near its target as the channel drifts [4], [5]. We found no such test on measured optical links.

This report makes four contributions.

1. A test of transfer. Forecasters and margins are learned from four kinds of data, from full knowledge of the link to none, and tested on the same seven measured records. The records cover scintillation indices from 0.001 to 0.59. All data is public.
2. Evidence that the unit of the margin matters more than the model. Expressed in units of recent variability, a margin moves between links far better than one in decibels. This holds for a simple linear forecaster and for boosted trees.
3. An online correction and an exact account of what it does. A short identity links the long-run miss rate to the movement of a single number, and the experiment shows why the correction still needs the scaling.
4. Results that did not favour the more complex choice. A neural network gives no useful gain over a linear model, and a simulation matched to the target link does no better than one of random links.

The parts are known in statistics: locally weighted conformal prediction [6], conformalized quantile regression [7] and online conformal inference [8], [9]. What is new here, to our knowledge, is the evidence of what they do to a power margin that moves between simulated and measured FSO links.

# 2 Closest earlier work

Table 1 lists the works nearest to this one. Vorontsov et al. [3] forecast fiber-coupled power on a 7 km path with convolutional networks. Their error grows from 13.9% in low turbulence to 66.6% in strong turbulence at 20 steps ahead, so a forecast alone is least reliable when it matters most. Islam et al. [10] recognise the strength of turbulence from a waveform. Guiomar et al. [2] adapt the rate of a real link with a fixed margin. The radio studies [4], [5] control the error rate online with conformal methods, which turn past errors into a calibrated limit.

::: {custom-style="Table Caption"}
Table 1. The closest works. Entries for [3], [4] and [5] are based on their abstracts.
:::

| Work | Link | Output | Error limit stated |
|:-----------------|:-----------------------|:------------------------|:---------------------|
| Guiomar et al. [2] | optical, 55 m, measured | bit rate | fixed 2 dB margin |
| Vorontsov et al. [3] | optical, 7 km, measured and simulated | power, 10 to 20 steps ahead | none |
| Islam et al. [10] | optical, 172 m, indoor | turbulence level | none |
| Minotti et al. [4] | 5G radio, real traces | coding scheme | near 10%, controlled online |
| Batra et al. [5] | radio, standard channel models | coding scheme | 10%, controlled online |
| This report | optical, three sites, measured | power floor, 20 to 100 ms ahead | 5%, tested after transfer |

# 3 System model

Figure 1 shows the measured links, the processing in the receiver and the four sources of training data. The receiver measures the optical power and averages it over 20 ms.

## 3.1 Strength of the fading

The simulated power relative to its mean is $I = XY$, where $X$ describes large eddies and $Y$ small ones. Both follow Gamma distributions with unit mean, so $I$ has the Gamma-Gamma density [11]

EQ $f(I)=\dfrac{2(\alpha\beta)^{(\alpha+\beta)/2}}{\Gamma(\alpha)\,\Gamma(\beta)}\,I^{(\alpha+\beta)/2-1}\,K_{\alpha-\beta}\!\left(2\sqrt{\alpha\beta I}\right)$

where $\Gamma$ is the Gamma function and $K_\nu$ the modified Bessel function of the second kind. The shapes $\alpha$ and $\beta$ depend on the Rytov variance

EQ $\sigma_R^2 = 1.23\,C_n^2\left(\dfrac{2\pi}{\lambda}\right)^{7/6}L^{11/6}$

with the turbulence strength $C_n^2$ and the wavelength $\lambda$. For a plane wave [12],

EQ $\dfrac{1}{\alpha}=\exp\!\left(\dfrac{0.49\,\sigma_R^2}{(1+1.11\,\sigma_R^{12/5})^{7/6}}\right)-1$

EQ $\dfrac{1}{\beta}=\exp\!\left(\dfrac{0.51\,\sigma_R^2}{(1+0.69\,\sigma_R^{12/5})^{5/6}}\right)-1$

The variance of $I$ is the scintillation index, $\sigma_I^2 = 1/\alpha + 1/\beta + 1/(\alpha\beta)$. It is the usual measure of how deep the fading is.

![Figure 1. System model. (a) The measured links. (b) The receiver turns the last 0.64 s of power into a forecast and a variability. Their combination is the safe floor, and every miss corrects the factor of the margin. (c) The forecaster and the starting factor come from one of four training sources. The short curves are pieces of the real and simulated signals.](figures/system_model.png){width=16.5cm}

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

A floor is the forecast minus a margin. The two basic choices are

EQ $F^{\text{fix}}_{n+h}=\hat{x}_{n+h}-q \quad\text{and}\quad F^{\text{ada}}_{n+h}=\hat{x}_{n+h}-k\,s_n$

The fixed margin $q$ is a number of decibels. The adaptive margin grows and shrinks with $s_n$. Both are set on $M$ tuning examples that the forecaster has not seen. For the adaptive margin, each example gives the ratio

EQ $r_j=\dfrac{\hat{x}_{j+h}-x_{j+h}}{s_j}$

and $k$ is the $m$-th smallest of the $M$ ratios, where $m$ is $(M+1)(1-\delta)$ rounded up and $\delta=0.05$. The fixed margin uses the same rule without the division. If tuning and test samples were exchangeable, at most 5% of test samples would fall below the floor on average [6]. Samples from another link, or from a later hour, are not exchangeable, and the experiment measures the damage.

There is a simple reason to expect the division to help. Suppose link B fades like link A, except that every power in dB is $x^{B}_n = a + c\,x^{A}_n$ with constants $a$ and $c>0$. For $\varepsilon=0$, equation (6) gives $s^{B}_n = c\,s^{A}_n$. The inputs of $g$ do not change, so the forecast change and the forecast error are multiplied by $c$ as well. The ratio in (9) is then the same on both links, sample by sample, and so is the share of misses for any $k$. The fixed margin has no such property, and is wrong by the factor $c$. Real links also differ in the shape of their fading, which this argument does not cover.

## 4.3 Online correction

A receiver learns after $h$ steps whether a floor held. Let $m_n=1$ if $x_{n+h}<F_{n+h}$ and 0 otherwise. In the manner of [8], [9], the factor can follow these outcomes,

EQ $k_n=k_{n-1}+\eta\,(m_{n-h}-\delta)$

with $k_1$ from Section 4.2 and the step $\eta=0.05\,k_1$. A miss raises the factor by almost 5% of its starting value, and a hit lowers it by 0.25%. Adding (10) over $N$ updates gives

EQ $\dfrac{1}{N}\displaystyle\sum_{n} m_{n}-\delta=\dfrac{k_{\text{end}}-k_1}{N\eta}$

This is an identity and needs no assumption about the weather, the link or the forecaster. As long as the factor stays within a limited range, the long-run share of misses goes to $\delta$. The identity says nothing about when the misses happen, or how large the margin must be. A fair comparison therefore needs other scores as well. The same rule can correct the fixed margin, with $q$ in place of $k$.

## 4.4 Stronger baselines

Three further methods test whether something simpler or cleverer would do.

Rescaled once: the fixed margin is multiplied by the ratio of the median variability of the target link, from the first 45% of its record, to that of the tuning data. This knows the scale of the link but not its changes.

Trees, in dB: gradient-boosted trees predict the 5% quantile of the coming change directly from the recent changes and $s_n$, all in dB. The result is shifted with the tuning data as in conformalized quantile regression [7]. This model can learn by itself that rough moments need more margin.

Trees, scaled: the same trees, with inputs and output divided by $s_n$.

# 5 Data and experiment

## 5.1 Measured links

Table 2 describes the records [13], [14], [15]. We averaged each into 20 ms bins, which puts them on a common time grid. The chamber is a laboratory link through a box with heaters and fans [15]. Its test runs changed the conditions on purpose, for example by switching the heaters off and the fans on after ten minutes. We used the single-mode fiber receiver and the power calibration given in the authors' script. A second, multimode receiver recorded the same air at the same time, so it is not independent and was left out. A public record over 55 m in sun and rain [16] has one sample every 4 s, too few to follow the fading.

::: {custom-style="Table Caption"}
Table 2. Measured records after averaging. The scintillation index is the median over blocks of 10 s, which removes slow drift. The deepest fade is relative to the mean power.
:::

| Record | Site | Original rate | Length | Empty bins | Scintillation index | Deepest fade |
|:---------------|:-----------------|:-------------|:--------|:-------|:------------|:---------|
| 42 m | Aveiro, outdoor | 10 kHz | 60 min | 0% | 0.0015 | 7 dB |
| 500 m, night | Athens, campus | about 100 Hz | 24 min | 10.0% | 0.0038 | 2 dB |
| 500 m, day | Athens, campus | about 100 Hz | 12 min | 6.4% | 0.045 | 9 dB |
| Chamber, fan | Aveiro, laboratory | 10 kHz | 9 min | 0% | 0.0009 | 2 dB |
| Chamber, heat | Aveiro, laboratory | 10 kHz | 20 min | 0% | 0.33 | 36 dB |
| Chamber, mixed A | Aveiro, laboratory | 10 kHz | 13 min | 0% | 0.59 | 32 dB |
| Chamber, mixed B | Aveiro, laboratory | 10 kHz | 8 min | 0% | 0.27 | 24 dB |

The records differ in useful ways (Figure 2). The 42 m link barely fades, but its level falls by about 6 dB in the test part. The data does not say why. The 500 m day link gets rougher towards its end. The heated chamber fades hundreds of times more strongly than the calm links by its scintillation index, and in the two mixed runs the test part covers a different regime from the training part.

![Figure 2. The seven records. The first 45% fits the forecaster, the next 15% sets the margin, and the grey part is used for testing only. (h) Share of 20 ms changes that exceed a given size, for all links.](figures/recordings.png){width=16.5cm}

## 5.2 Training data

Every forecaster and margin is learned from one of four sources and tested on the last 40% of each record.

1. Same link: the first 60% of the same record.
2. Other sites: the first 60% of every record from the two other sites, in equal numbers. No chamber run is ever used to train for another chamber run.
3. Matched simulation: 20 minutes simulated with $\sigma_R^2$ and $\tau$ chosen so that the scintillation index and the speed of the fading match the first 45% of the target record. Speed is the RMS change in 20 ms divided by the standard deviation.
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

## 5.3 Scores

The first score is the miss rate, the share of test samples below the floor. It should be 5%. The second is the quantile loss

EQ $\ell(x,F)=(x-F)\,\big(\delta-\mathbf{1}[x<F]\big)$

averaged over the test part. It punishes misses and needlessly low floors in the right proportion, and its expected value is smallest when $F$ is the true 5% quantile [17]. A method cannot improve it by cheating on either side. We also report the miss rate in the calmest and the roughest quarter of the test samples, sorted by $s_n$, and in the first 10 s of operation.

With seven records, four sources and horizons of 20, 40 and 100 ms there are 84 cases. Each was repeated with three random seeds and averaged. Intervals of 95% come from resampling blocks of 10 s, because neighbouring samples are not independent. Loss ratios are combined with the geometric mean. Results use the linear forecaster unless stated otherwise. No setting was tuned on test data.

# 6 Results

## 6.1 A margin in decibels does not travel

Table 4 and Figure 3 show the miss rates at 20 ms. Learned at the calm outdoor sites, a fixed margin fails in the heated chamber, where 34.3% of samples fall below a floor that allowed 5%. In the opposite direction it is far too careful. On four of the seven records, a fixed margin from the other sites lets fewer than 1% of samples through. Even the past of the same link is not a safe guide. The day link gets rougher, and its fixed margin lets 11.9% through. The mixed chamber runs get calmer, and only 1.2% and 2.6% do.

::: {custom-style="Table Caption"}
Table 4. Miss rate in %, 20 ms ahead: fixed margin / adaptive margin. The promise is 5%.
:::

| Record | Same link | Other sites | Matched simulation | Random simulation |
|:-----------------|:-----------|:-----------|:-------------|:-------------|
| 42 m | 8.1 / 5.4 | 0.0 / 3.6 | 3.9 / 5.3 | 0.0 / 4.7 |
| 500 m, night | 4.1 / 5.3 | 0.0 / 5.5 | 4.0 / 5.6 | 0.0 / 6.2 |
| 500 m, day | 11.9 / 4.8 | 0.6 / 5.7 | 10.2 / 5.6 | 7.7 / 7.0 |
| Chamber, fan | 5.5 / 5.2 | 0.0 / 4.4 | 18.7 / 15.6 | 0.0 / 5.1 |
| Chamber, heat | 5.8 / 5.2 | 34.3 / 8.2 | 20.6 / 9.9 | 22.8 / 8.8 |
| Chamber, mixed A | 2.6 / 4.9 | 21.8 / 7.2 | 5.6 / 7.9 | 12.1 / 8.0 |
| Chamber, mixed B | 1.2 / 6.9 | 18.9 / 8.9 | 1.5 / 8.2 | 7.3 / 10.2 |

![Figure 3. Miss rates 20 ms ahead for each source of training data. The grey line joins the fixed and the adaptive margin of one case.](figures/below_floor.png){width=16.5cm}

## 6.2 Scaling removes most of the error

Over all 84 cases, dividing by the recent variability cuts the mean distance from 5% from 6.4 to 2.1 percentage points (Table 5). The quantile loss falls in 76 of the 84 cases, by 44% on average.

::: {custom-style="Table Caption"}
Table 5. All 84 cases. Distance is the mean absolute difference from 5%, in percentage points. Loss is relative to the fixed margin from the same source.
:::

| Method | Miss rate, range | Distance | Worst minute | First 10 s, worst | Loss |
|:------------------|:---------------|:-----------|:-------------|:-------------|:---------|
| Fixed | 0.0% to 34.3% | 6.4 | 35.8% | 36.8% | 1.00 |
| Rescaled once | 0.1% to 19.7% | 3.4 | 21.6% | 19.9% | 0.74 |
| Trees, in dB | 0.1% to 25.0% | 3.8 | 26.8% | 27.7% | 0.64 |
| Trees, scaled | 2.8% to 13.3% | 1.5 | 14.0% | 14.5% | 0.54 |
| Adaptive | 2.6% to 15.6% | 2.1 | 16.2% | 15.9% | 0.56 |
| Fixed, online | 4.8% to 5.6% | 0.1 | 9.5% | 21.4% | 0.57 |
| Adaptive, online | 5.0% to 5.2% | 0.0 | 5.5% | 7.7% | 0.56 |

Three comparisons explain where this comes from. Rescaling the margin once for each link closes less than half of the gap, so the scale has to follow the signal in time. Boosted trees that see everything in dB do not find the rule by themselves: their miss rate still reaches 25%. The same trees with scaled inputs come closest to 5% of all methods without online correction. The choice of unit matters more than the choice of model.

The random simulation gives the clearest practical result. Compared with a fixed margin learned on the target link itself, the adaptive margin learned only from random simulated links has a 6% lower quantile loss on average (Figure 4a). The result is mixed across links. The loss is lower on four of the seven records, by 4% to 40%, and higher on the other three, by 2% to 17%.

![Figure 4. (a) Quantile loss of each method and source, relative to a fixed margin learned on the target link. (b) Miss rate in the calmest and roughest quarter of the test samples. Bars show the range over all cases, circles the median.](figures/loss.png){width=16.5cm}

The adaptive margin has a clear weakness. In 59 of 84 cases it misses significantly more often than promised, and in the three heated chamber runs it reaches 7% to 10% at 20 ms when learned elsewhere. The largest drops there are deeper, compared with $s_n$, than at the outdoor sites or in the simulation. The worst case, 15.6%, belongs to the matched simulation of the fan run. In this record the correlation falls to 0.69 at 5 ms and rises again to 0.82 at 20 ms, which suggests vibration. Our smooth model has nothing of the kind, and the forecaster trained on it has a 31% larger error at 20 ms than repeating the latest value. Matching two numbers did not make the simulation realistic. Random links, with their variety, were safer in this case.

## 6.3 Correction needs the right unit

The online correction brings every one of the 84 cases to between 5.0% and 5.2% for the adaptive margin, and to between 4.8% and 5.6% for the fixed margin. Equation (11) says that this must happen, so the miss rate alone cannot separate the two. Their average loss is also similar, 1.7% lower for the adaptive margin. The difference is in time.

Figure 5 shows a link that starts in the heated chamber with a margin learned at the calm sites. The corrected fixed margin starts at 0.6 dB, although it needs about 4.6 dB in the end, and takes 55 s to bring its running miss rate below 10%. The corrected adaptive margin needs about one second. Over all cases, the miss rate in the first 10 s reaches 21.4% for the fixed margin and 7.7% for the adaptive one. In the roughest quarter of the samples the worst values are 14.3% and 4.3%.

![Figure 5. Running miss rate after the start in the heated chamber. All margins were learned at the two outdoor sites.](figures/start_up.png){width=10.5cm}

The adaptive margin overdoes it slightly. Its misses are too rare in rough moments (1.5% to 4.3%) and too frequent in calm ones (5.8% to 9.6%), probably because a high recent variability tends to be followed by a somewhat lower one. The scaled trees soften this only a little. For a link this is the better side to err on, as deep fades are where data is lost. Figure 6 shows eight seconds with deep fades.

![Figure 6. Eight seconds of the heated chamber run with deep fades, 20 ms ahead. Both margins were learned from random simulated links.](figures/example_trace.png){width=16.5cm}

## 6.4 The price in decibels

Table 6 lists the average margins. On the three calm records the adaptive margin costs 0.11 to 0.34 dB where the fixed one costs 1.41 dB. In the chamber it asks for up to 5 dB. That is the honest price of a 5% floor there, which the fixed margin hides by missing it.

::: {custom-style="Table Caption"}
Table 6. Average margin in dB, 20 ms ahead, learned from random simulated links.
:::

| Record | Fixed | Adaptive | Adaptive, online |
|:------------------|:-------------|:-------------|:-------------|
| 42 m | 1.41 | 0.24 | 0.24 |
| 500 m, night | 1.41 | 0.31 | 0.34 |
| 500 m, day | 1.41 | 1.50 | 1.75 |
| Chamber, fan | 1.41 | 0.11 | 0.11 |
| Chamber, heat | 1.41 | 3.74 | 4.99 |
| Chamber, mixed A | 1.41 | 2.19 | 2.93 |
| Chamber, mixed B | 1.41 | 1.37 | 1.79 |

## 6.5 What the forecast adds

On the outdoor links the linear forecast improves on the latest value by 5% to 12% at 20 ms and by 18% to 22% at 100 ms, and at 100 ms random simulation is nearly as good a teacher as the link itself. In the chamber the gain is at most 11.5%, and forecasters learned in simulation sometimes do harm.

The neural network is better than the linear model in 29 of 84 cases and worse or equal in 55. The mean difference is 0.04 percentage points in its favour. At this time scale the recent past holds little that a straight-line model misses. The linear model has 32 coefficients and runs on any processor, so we recommend it.

## 6.6 Sensitivity

Table 7 changes one setting at a time. A history of 8 samples is enough and even slightly better in the worst case. The correction works for step sizes from 0.01 to 0.1 of $k_1$. For a stricter promise of 1%, the uncorrected adaptive margin reaches 3.7%, nearly four times the limit, so the correction matters more as the promise gets tighter. Bins of 5 ms give the same picture on the five records that allow them.

::: {custom-style="Table Caption"}
Table 7. Lowest and highest miss rate over all records, 20 ms bins and one step ahead unless stated, learned from random simulated links. The defaults are $H=32$, $\delta=5\%$ and a step of 0.05.
:::

| Setting | Fixed | Adaptive | Adaptive, online |
|:----------------------------|:---------------|:---------------|:---------------|
| History, 8 samples | 0.0% to 22.6% | 3.5% to 8.0% | 5.0% to 5.0% |
| History, 16 samples | 0.0% to 22.7% | 4.2% to 8.9% | 5.0% to 5.1% |
| History, 32 samples | 0.0% to 22.8% | 4.7% to 10.2% | 5.0% to 5.1% |
| History, 64 samples | 0.0% to 23.3% | 4.9% to 10.8% | 5.0% to 5.2% |
| History, 128 samples | 0.0% to 23.5% | 5.0% to 11.6% | 5.0% to 5.3% |
| Promise, 1% | 0.0% to 7.8% | 0.8% to 3.7% | 1.0% to 1.1% |
| Promise, 2% | 0.0% to 13.0% | 1.8% to 5.8% | 2.0% to 2.1% |
| Promise, 10% | 0.0% to 31.6% | 9.8% to 15.8% | 10.0% to 10.1% |
| Step, 0.01 of $k_1$ | 0.0% to 22.8% | 4.7% to 10.2% | 5.0% to 5.5% |
| Step, 0.02 of $k_1$ | 0.0% to 22.8% | 4.7% to 10.2% | 5.0% to 5.3% |
| Step, 0.1 of $k_1$ | 0.0% to 22.8% | 4.7% to 10.2% | 5.0% to 5.1% |
| Bins, 5 ms | 0.0% to 25.3% | 2.8% to 7.2% | 5.0% to 5.0% |

# 7 Discussion

The practical message is short. A designer without records from the site can learn the factor $k$ in simulation, let the link supply its own scale, and correct the factor while the link runs. This takes one stored number, 32 past samples and a linear forecast. The correction alone is not enough at the start, and the scaling alone is not enough in strong turbulence.

The results have limits.

The identity in (11) concerns the average over a long time. It does not promise 5% in every minute or for every power level, and Figure 4b shows that misses are not spread evenly. A method that also balances calm and rough moments would be a real improvement.

Seven records from three sites are still a small sample, and the four chamber runs come from one laboratory on one afternoon. Strong turbulence was measured only in the chamber, where the path is short and the air is stirred by fans, so it is not a substitute for a long outdoor link. Fog and rain are untested. The chamber powers rely on the calibration in the authors' script. Empty bins in the 500 m records remove some samples, and we cannot tell whether fades caused any of them.

The receiver is assumed to measure its power at all times. A transmitter that hears only whether a packet arrived knows less. Finally, we measured power and not data. How many bits a better floor is worth depends on the modem.

The next step is to let the floor choose the modulation and coding scheme, with feedback that arrives late.

# 8 Conclusion

A margin in decibels learned on one laser link, or in simulation, says little about another link. Its miss rate ranged from 0% to 34% when 5% was promised. Expressed as a multiple of the link's recent variability, the margin lost most of this error, and a small online correction removed the rest within seconds. Simulated random links were enough to learn it. The method needs no extra hardware and no neural network.

# Data and code

The repository https://github.com/mahins32/fso-safe-power-floor contains the code, tests, processed records and all results. The measured data belongs to its authors [13], [14], [15] and is shared under the CC BY 4.0 licence.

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

[7] Y. Romano, E. Patterson, and E. J. Candès, "Conformalized quantile regression," in Adv. Neural Inf. Process. Syst., vol. 32, 2019. Preprint: arXiv:1905.03222.

[8] I. Gibbs and E. J. Candès, "Adaptive conformal inference under distribution shift," in Adv. Neural Inf. Process. Syst., vol. 34, 2021. Preprint: arXiv:2106.00170.

[9] A. N. Angelopoulos, E. J. Candès, and R. J. Tibshirani, "Conformal PID control for time series prediction," in Adv. Neural Inf. Process. Syst., vol. 36, 2023. Preprint: arXiv:2307.16895.

[10] M. Z. Islam, E. Abele, F. F. Hossain, A. Ahmad, S. Ekin, and J. F. O'Hara, "Free-space optical channel turbulence prediction: A machine learning approach," arXiv:2405.16729, 2024.

[11] M. A. Al-Habash, L. C. Andrews, and R. L. Phillips, "Mathematical model for the irradiance probability density function of a laser beam propagating through turbulent media," Opt. Eng., vol. 40, no. 8, pp. 1554-1562, 2001.

[12] L. C. Andrews and R. L. Phillips, Laser Beam Propagation through Random Media, 2nd ed. SPIE, 2005.

[13] F. P. Guiomar, M. A. Fernandes, J. L. Nascimento, and P. P. Monteiro, "800G coherent FSO demonstration: Datasets and post-processing routines," Zenodo, 2022, doi: 10.5281/zenodo.5819082.

[14] P. Kourelias et al., "DS3 intra-campus and inter-campus FSO links characterization campaign for polarization-encoded QKD, LAIQA WP8, v1.0," Zenodo, 2025, doi: 10.5281/zenodo.15776230.

[15] V. F. Correia, "Atmospheric chamber tests," Zenodo, 2022, doi: 10.5281/zenodo.7351605.

[16] F. P. Guiomar et al., "Experimental characterization of optical received power in an outdoor free-space optics link," Zenodo, 2020, doi: 10.5281/zenodo.3708496.

[17] R. Koenker and G. Bassett, "Regression quantiles," Econometrica, vol. 46, no. 1, pp. 33-50, 1978.
:::
