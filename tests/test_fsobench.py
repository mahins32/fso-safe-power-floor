import numpy as np
import pytest

from fsobench import data
from fsobench.channel import Link, gg_cdf, gg_params, rytov_for, scintillation_index, simulate
from fsobench.evaluate import (TARGET, conformal_quantile, follow, interval, learned_floor,
                               margins, score)
from fsobench.models import MODELS, variability

NOISE = np.random.default_rng(3).standard_normal(40_000)


@pytest.mark.parametrize("cn2", [1e-14, 1e-13, 5e-13])
def test_simulated_fading_matches_theory(cn2):
    link = Link(500, 4, cn2)
    a, b = gg_params(link.rytov)
    x = simulate(link.rytov, link.tau, 600, rng=1)
    assert x.mean() == pytest.approx(1, rel=0.03)
    assert x.var() == pytest.approx(scintillation_index(a, b), rel=0.1)
    assert np.mean(x < 0.8) == pytest.approx(gg_cdf(0.8, a, b), abs=0.01)


def test_density_integrates_to_one():
    assert gg_cdf(60, *gg_params(1.6)) == pytest.approx(1, abs=1e-3)


def test_rytov_variance_gives_the_requested_scintillation():
    assert scintillation_index(*gg_params(rytov_for(0.05))) == pytest.approx(0.05, rel=0.01)


def test_wind_makes_fading_faster():
    def corr(wind):
        link = Link(500, wind, 1e-14)
        x = simulate(link.rytov, link.tau, 60, rng=2)
        return np.corrcoef(x[:-10], x[10:])[0, 1]
    assert corr(1) > corr(5)


def test_bins_average_power_and_mark_gaps():
    out = data.average_in_bins([0.0, 0.01, 0.05], np.array([1.0, 3.0, 5.0]), step=0.02)
    assert out[0] == 2 and np.isnan(out[1]) and out[2] == 5


def test_windows_predict_the_right_sample():
    X, y = data.windows(np.arange(100.0), horizon=5)
    assert np.all(y - X[:, -1] == 5)


def test_windows_never_invent_an_answer():
    db = np.arange(100.0)
    db[60] = np.nan
    X, y = data.windows(db, horizon=5)
    assert 60 not in y and 60 not in X[:, -1]
    assert np.isfinite(X).all() and np.isfinite(y).all()


def test_split_keeps_time_order():
    a, b, c = data.split(np.arange(100))
    assert a[-1] < b[0] and b[-1] < c[0] and len(a) + len(b) + len(c) == 100


@pytest.mark.parametrize("name", MODELS)
def test_forecast_shifts_and_scales_with_the_signal(name):
    """Doubling the fading depth must double the forecast change."""
    rng = np.random.default_rng(0)
    X, y = data.windows(np.cumsum(rng.standard_normal(3000)), 1)
    m = MODELS[name](1).fit(X, y)
    change = m.predict(X) - X[:, -1]
    doubled = m.predict(2 * X + 7) - (2 * X + 7)[:, -1]
    assert np.allclose(doubled, 2 * change, atol=0.1)


def two_halves(scale=1.0):
    """(tuning examples, test examples) of white noise. The second half can be stronger."""
    X, y = data.windows(NOISE, 1)
    h = len(y) // 2
    return (X[:h], y[:h]), (scale * X[h:], scale * y[h:])


def share_below(scale=1.0):
    tune, (X, y) = two_halves(scale)
    m = margins(tune, tune[0][:, -1], (X, y), X[:, -1], 1)
    return {k: score(X[:, -1] - v, X, y, X[:, -1], 1)["below_floor"] for k, v in m.items()}


def test_every_floor_holds_on_new_data_from_the_same_link():
    assert all(v == pytest.approx(TARGET, abs=0.01) for v in share_below().values())


def test_only_the_scaled_floor_survives_a_stronger_link():
    got = share_below(5)
    assert got["adaptive"] == pytest.approx(TARGET, abs=0.01) and got["fixed"] > 0.3


@pytest.mark.parametrize("scaled, holds", [(True, True), (False, False)])
def test_learned_floor_needs_scaled_inputs_too(scaled, holds):
    (A, b), (X, y) = two_halves(5)
    fit, tune = (A[:12_000], b[:12_000]), (A[12_000:], b[12_000:])  # a margin needs unseen data
    share = np.mean(y < learned_floor(fit, tune, X, 1, scaled))
    assert (abs(share - TARGET) < 0.015) == holds


def test_online_correction_obeys_its_identity():
    """Average miss rate minus target equals the total move of the factor over (steps x step size)."""
    rng = np.random.default_rng(5)
    y, h, start, rate = rng.standard_normal(5000) * np.linspace(1, 6, 5000), 2, 1.5, 0.05
    k = follow(start, np.ones(5000), np.zeros(5000), y, h, rate=rate)
    used = (y < -k)[:-h]  # the last two outcomes arrive after the end
    assert used.mean() - TARGET == pytest.approx((k[-1] - k[h - 1]) / (rate * start * len(used)), abs=1e-12)


def test_online_correction_never_looks_ahead():
    y = np.zeros(300)
    y[200] = -100  # one deep fade
    k = follow(1.0, np.ones(300), np.zeros(300), y, 5)
    assert k[204] < k[199] and k[205] > k[204]  # known only 5 samples later


def test_conformal_quantile_is_the_right_order_statistic():
    assert conformal_quantile(np.arange(1, 100), 0.05) == 95


def test_interval_is_wider_for_correlated_samples():
    rng = np.random.default_rng(6)
    blocks = np.repeat(rng.random(200) < 0.05, 500)
    lo, hi = interval(blocks)
    lo2, hi2 = interval(rng.permutation(blocks))
    assert hi - lo > 5 * (hi2 - lo2)


def test_variability_uses_only_the_window():
    assert variability(np.zeros((2, 32)), 1).tolist() == [0.01, 0.01]


def test_other_sites_exclude_the_whole_site():
    """No training sample may come from the chamber when a chamber recording is the target."""
    (X, _), _ = data.examples("other sites", "chamber fan", 1, 0)
    links = data.load_measured()
    chamber = np.concatenate([v for k, v in links.items() if data.SITES[k] == "Aveiro chamber"])
    assert not np.isin(X[::1000, 0], chamber).any()


def test_matched_simulation_reproduces_strength_and_speed():
    want = data.fading_statistics(data.split(data.load_measured()["500 m day"])[0])
    got = data.fading_statistics(data.simulated_db(*data.matched_parameters("500 m day"), 400,
                                                   np.random.default_rng(9)))
    assert got == pytest.approx(want, rel=0.15)


def test_included_recordings_load():
    links = data.load_measured()
    assert [len(links[k]) for k in data.MEASURED] == [180001, 72521, 35003, 26962, 61445, 38885, 24023]
