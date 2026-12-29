"""Simulate received optical power from link distance, wind and turbulence.

Fading follows the Gamma-Gamma model: power = X * Y, where X (large eddies) and
Y (small eddies) are unit-mean Gamma variables with shapes alpha and beta. A
Gaussian copula adds correlation in time without changing that distribution.
"""
from dataclasses import dataclass

import numpy as np
from scipy import integrate, special, stats

WAVELENGTH = 1.55e-6  # metres


@dataclass(frozen=True)
class Link:
    distance: float  # metres
    wind: float      # wind speed across the beam, m/s
    cn2: float       # refractive index structure parameter, m^(-2/3)

    @property
    def rytov(self):
        """Rytov variance (plane wave): how strong the turbulence is."""
        k = 2 * np.pi / WAVELENGTH
        return 1.23 * self.cn2 * k ** (7 / 6) * self.distance ** (11 / 6)

    @property
    def tau(self):
        """Seconds for the wind to carry one Fresnel-zone eddy across the beam."""
        return np.sqrt(WAVELENGTH * self.distance) / self.wind


def random_link(rng):
    """A plausible terrestrial link: 40-1000 m, 1-8 m/s, weak to strong turbulence."""
    def log_uniform(lo, hi):
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    return Link(log_uniform(40, 1000), log_uniform(1, 8), log_uniform(1e-15, 3e-13))


def link_with_scintillation(distance, wind, si):
    """The link whose Gamma-Gamma scintillation index equals `si`."""
    grid = np.logspace(-18, -11, 4000)
    values = np.array([scintillation_index(*gg_params(Link(distance, wind, c).rytov)) for c in grid])
    peak = values.argmax()  # the index saturates, so search only the rising side
    return Link(distance, wind, float(np.interp(si, values[:peak], grid[:peak])))


def gg_params(rytov):
    """alpha, beta for a plane wave with zero inner scale (Andrews and Phillips)."""
    s = rytov ** (6 / 5)
    a = 1 / np.expm1(0.49 * rytov / (1 + 1.11 * s) ** (7 / 6))
    b = 1 / np.expm1(0.51 * rytov / (1 + 0.69 * s) ** (5 / 6))
    return a, b


def scintillation_index(alpha, beta):
    return 1 / alpha + 1 / beta + 1 / (alpha * beta)


def gg_pdf(i, alpha, beta):
    i = np.asarray(i, float)
    k = (alpha + beta) / 2
    z = 2 * np.sqrt(alpha * beta * i)
    log = np.log(2) + k * np.log(alpha * beta) - special.gammaln(alpha) - special.gammaln(beta)
    return np.exp(log + (k - 1) * np.log(i) - z) * special.kve(alpha - beta, z)


def gg_cdf(x, alpha, beta):
    return integrate.quad(lambda i: gg_pdf(i, alpha, beta), 0, x, limit=200)[0]


def _gaussian_process(n, tau, fs, rng):
    """Unit-variance Gaussian process with correlation exp(-|t/tau|^(5/3))."""
    m = 2 * n
    lag = np.minimum(np.arange(m), m - np.arange(m)) / fs
    power = np.fft.rfft(np.exp(-(lag / tau) ** (5 / 3))).real.clip(min=0)
    x = np.fft.irfft(np.fft.rfft(rng.standard_normal(m)) * np.sqrt(power), m)[:n]
    return x / np.sqrt(np.fft.irfft(power, m)[0])


def simulate(link, seconds, fs=1000, rng=None):
    """Received power with unit mean, sampled at `fs` Hz."""
    rng = np.random.default_rng(rng)
    n = int(seconds * fs)
    a, b = gg_params(link.rytov)
    power = np.ones(n)
    for shape, tau in ((a, 5 * link.tau), (b, link.tau)):  # large eddies pass more slowly
        u = stats.norm.cdf(_gaussian_process(n, tau, fs, rng)).clip(1e-12, 1 - 1e-12)
        power *= stats.gamma.ppf(u, shape, scale=1 / shape)
    return power
