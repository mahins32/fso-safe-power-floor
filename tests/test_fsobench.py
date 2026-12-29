import numpy as np
import pytest

from fsobench import data
from fsobench.channel import (Link, gg_cdf, gg_params, link_with_scintillation,
                              scintillation_index, simulate)
from fsobench.evaluate import TARGET, fit_margin, score
from fsobench.models import MODELS, variability


@pytest.mark.parametrize("cn2", [1e-14, 1e-13, 5e-13])
def test_simulated_fading_matches_theory(cn2):
    link = Link(500, 4, cn2)
    a, b = gg_params(link.rytov)
    x = simulate(link, 600, rng=1)
    assert x.mean() == pytest.approx(1, rel=0.03)
    assert x.var() == pytest.approx(scintillation_index(a, b), rel=0.1)
    assert np.mean(x < 0.8) == pytest.approx(gg_cdf(0.8, a, b), abs=0.01)


def test_density_integrates_to_one():
    assert gg_cdf(60, *gg_params(1.6)) == pytest.approx(1, abs=1e-3)


def test_matched_link_has_requested_scintillation():
    link = link_with_scintillation(500, 2, 0.05)
    assert scintillation_index(*gg_params(link.rytov)) == pytest.approx(0.05, rel=0.01)


def test_wind_makes_fading_faster():
    def corr(wind):
        x = simulate(Link(500, wind, 1e-14), 60, rng=2)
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


@pytest.mark.parametrize("kind", ["fixed", "adaptive"])
def test_floor_holds_on_new_data_from_the_same_link(kind):
    rng = np.random.default_rng(3)
    X, y = data.windows(rng.standard_normal(40_000), 1)
    pred, h = X[:, -1], len(y) // 2
    margin = fit_margin(kind, X[:h], y[:h], pred[:h], 1)
    assert score(kind, margin, X[h:], y[h:], pred[h:], 1)["below_floor"] == pytest.approx(TARGET, abs=0.01)


def test_adaptive_floor_survives_a_stronger_link():
    rng = np.random.default_rng(4)
    X, y = data.windows(rng.standard_normal(40_000), 1)
    X2, y2 = 5 * X, 5 * y
    got = {k: score(k, fit_margin(k, X, y, X[:, -1], 1), X2, y2, X2[:, -1], 1)["below_floor"]
           for k in ("fixed", "adaptive")}
    assert got["adaptive"] == pytest.approx(TARGET, abs=0.01) and got["fixed"] > 0.3


def test_variability_uses_only_the_window():
    assert variability(np.zeros((2, 32)), 1).tolist() == [0.01, 0.01]


def test_included_recordings_load():
    links = data.load_measured()
    assert [len(links[k]) for k in data.MEASURED] == [180001, 72521, 35003]
