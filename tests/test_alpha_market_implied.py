"""The risk-neutral layer must reproduce its own inputs before it is trusted."""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("pandas", reason="the alpha study needs the optional stack")
pytest.importorskip("scipy", reason="the alpha study needs the optional stack")

from reachability_risk.alpha.market_implied import (
    calibrate_nig,
    nig_put_price,
    nig_put_price_reference,
    simulate_market_implied_ruin,
    skewness_from_skew_index,
)


HORIZON = 30.0 / 365.25


def _calibration(vix: float, skew_index: float, rate: float = 0.02):
    return calibrate_nig(
        total_variance=(vix / 100.0) ** 2 * HORIZON,
        skewness=skewness_from_skew_index(skew_index),
        forward_drift=(rate - 0.02) * HORIZON,
        horizon_years=HORIZON,
    )


def test_skew_index_inversion_matches_the_published_definition():
    assert skewness_from_skew_index(100.0) == 0.0
    assert skewness_from_skew_index(135.0) == pytest.approx(-3.5)


@pytest.mark.parametrize(
    ("vix", "skew_index"),
    [(11.0, 108.0), (15.0, 120.0), (19.0, 127.0), (35.0, 138.0), (65.0, 150.0)],
)
def test_calibration_attains_its_three_targets(vix, skew_index):
    calibration = _calibration(vix, skew_index)
    _, variance, skewness, kurtosis = calibration.moments()
    assert variance == pytest.approx(calibration.total_variance, rel=1e-9)
    assert skewness == pytest.approx(calibration.target_skewness, rel=1e-9)
    assert calibration.forward_condition() == pytest.approx(0.0, abs=1e-12)
    # The NIG family bound: excess kurtosis is at least five thirds of squared
    # skewness.  A calibration that violated it would be outside the family.
    assert kurtosis >= 5.0 / 3.0 * skewness**2 - 1e-9


def test_closed_form_put_matches_monte_carlo():
    calibration = _calibration(19.0, 127.0)
    draws = calibration.distribution().rvs(
        size=400_000, random_state=np.random.default_rng(11)
    )
    for strike in (85.0, 95.0, 100.0):
        simulated = math.exp(-0.02 * HORIZON) * float(
            np.mean(np.maximum(strike - 100.0 * np.exp(draws), 0.0))
        )
        analytic = nig_put_price(
            calibration, spot=100.0, strike=strike, risk_free_rate=0.02
        )
        assert analytic == pytest.approx(simulated, rel=0.02)


def test_put_price_is_increasing_in_strike_and_volatility():
    calm = _calibration(12.0, 120.0)
    stressed = _calibration(30.0, 120.0)
    low = nig_put_price(calm, spot=100.0, strike=90.0, risk_free_rate=0.02)
    high = nig_put_price(calm, spot=100.0, strike=95.0, risk_free_rate=0.02)
    assert low < high
    assert high < nig_put_price(stressed, spot=100.0, strike=95.0, risk_free_rate=0.02)


def test_levy_additivity_of_the_simulated_path():
    calibration = _calibration(25.0, 130.0)
    increments = calibration.distribution(1.0 / 21).rvs(
        size=(200_000, 21), random_state=np.random.default_rng(5)
    )
    terminal = np.asarray(increments).sum(axis=1)
    _, variance, _, _ = calibration.moments()
    assert float(terminal.var()) == pytest.approx(variance, rel=0.02)


def test_barrier_probability_responds_to_the_maintenance_rate():
    calibration = _calibration(30.0, 132.0)
    kwargs = dict(
        initial_cushion=1.0 / 3.0,
        financing_rate=0.03,
        monitoring_points=4,
        horizon_trading_days=21,
        n_paths=20_000,
        seed=7,
    )
    loose = simulate_market_implied_ruin(calibration, maintenance_rate=0.05, **kwargs)
    tight = simulate_market_implied_ruin(calibration, maintenance_rate=0.25, **kwargs)
    assert loose.probability < tight.probability
    # Daily monitoring can only find more breaches than a coarser grid.
    assert tight.daily_monitored_probability >= tight.probability - 1e-12


def test_calibration_rejects_impossible_inputs():
    with pytest.raises(ValueError):
        calibrate_nig(
            total_variance=-1.0, skewness=-2.0, forward_drift=0.0, horizon_years=0.1
        )
    with pytest.raises(ValueError):
        calibrate_nig(
            total_variance=0.01, skewness=-2.0, forward_drift=0.0, horizon_years=0.0
        )


def test_near_zero_skewness_degrades_gracefully():
    calibration = calibrate_nig(
        total_variance=0.01,
        skewness=0.0,
        forward_drift=0.0,
        horizon_years=HORIZON,
    )
    assert calibration.warnings
    _, variance, _, kurtosis = calibration.moments()
    assert variance == pytest.approx(0.01, rel=1e-9)
    assert abs(kurtosis) < 0.05


@pytest.mark.parametrize(
    ("vix", "skew_index"),
    [(9.5, 110.0), (19.0, 127.0), (45.0, 140.0), (82.0, 145.0), (20.0, 180.0)],
)
@pytest.mark.parametrize("moneyness", [0.70, 0.90, 0.95, 1.0, 1.10, 1.60])
def test_quadrature_pricer_matches_the_exact_reference(vix, skew_index, moneyness):
    """The fast pricer must equal the Esscher closed form at every strike.

    The deep in-the-money strikes matter most: a crash is precisely what turns a
    five-percent hedge into one, and that is when the levered book depends on
    its mark.
    """

    calibration = _calibration(vix, skew_index)
    fast = nig_put_price(
        calibration, spot=100.0, strike=100.0 * moneyness, risk_free_rate=0.02
    )
    exact = nig_put_price_reference(
        calibration, spot=100.0, strike=100.0 * moneyness, risk_free_rate=0.02
    )
    assert fast == pytest.approx(exact, rel=1e-3, abs=1e-7)


def test_deep_in_the_money_put_approaches_its_parity_value():
    calibration = _calibration(30.0, 135.0)
    price = nig_put_price(calibration, spot=100.0, strike=200.0, risk_free_rate=0.02)
    discount = math.exp(-0.02 * HORIZON)
    parity = discount * 200.0 - 100.0 * math.exp(-0.02 * HORIZON)
    assert price == pytest.approx(parity, rel=1e-4)
