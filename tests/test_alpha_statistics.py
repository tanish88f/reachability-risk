"""Statistical primitives must be right before they are used to kill a claim."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pandas", reason="the alpha study needs the optional stack")
pytest.importorskip("scipy", reason="the alpha study needs the optional stack")

from reachability_risk.alpha.statistics import (
    bootstrap_sharpe_difference,
    calibration_report,
    deflated_sharpe_ratio,
    hac_ols,
    nested_hac_test,
    walk_forward_oos,
)


def test_hac_at_zero_lags_reproduces_white_standard_errors():
    generator = np.random.default_rng(1)
    design = np.column_stack([np.ones(400), generator.normal(size=400)])
    y = design @ np.array([0.5, 2.0]) + generator.normal(scale=0.3, size=400)
    fit = hac_ols(y, design, lags=0)

    residual = fit.residuals
    scores = design * residual[:, None]
    bread = np.linalg.inv(design.T @ design)
    expected = bread @ (scores.T @ scores) @ bread * 400 / 398
    assert np.allclose(fit.covariance, expected)
    assert fit.coefficients[1] == pytest.approx(2.0, abs=0.1)
    assert 0.9 < fit.r_squared < 1.0


def test_nested_test_finds_a_genuine_extra_regressor():
    generator = np.random.default_rng(2)
    n = 600
    base = generator.normal(size=n)
    extra = generator.normal(size=n)
    y = 1.0 + 0.5 * base + 0.8 * extra + generator.normal(scale=0.5, size=n)
    result = nested_hac_test(
        y, np.column_stack([np.ones(n), base]), extra[:, None], lags=4
    )
    assert result.incremental_r_squared > 0.2
    assert result.wald_p_value < 1e-6
    assert result.coefficients[0] == pytest.approx(0.8, abs=0.1)


def test_nested_test_does_not_reward_pure_noise():
    generator = np.random.default_rng(3)
    n = 600
    base = generator.normal(size=n)
    noise = generator.normal(size=n)
    y = 1.0 + 0.5 * base + generator.normal(scale=0.5, size=n)
    result = nested_hac_test(
        y, np.column_stack([np.ones(n), base]), noise[:, None], lags=4
    )
    assert result.incremental_r_squared < 0.02
    assert result.wald_p_value > 0.05


def test_walk_forward_rewards_signal_and_punishes_noise():
    generator = np.random.default_rng(4)
    n = 800
    base = generator.normal(size=n)
    extra = generator.normal(size=n)
    design = np.column_stack([np.ones(n), base])

    informative = 1.0 + 0.5 * base + 0.9 * extra + generator.normal(scale=0.4, size=n)
    good = walk_forward_oos(
        informative, design, extra[:, None], embargo=4, min_train=150
    )
    assert good.oos_r2 > 0.3
    assert good.clark_west_p_value < 0.01

    uninformative = 1.0 + 0.5 * base + generator.normal(scale=0.4, size=n)
    bad = walk_forward_oos(
        uninformative, design, extra[:, None], embargo=4, min_train=150
    )
    assert bad.oos_r2 < 0.02


def test_walk_forward_reports_nothing_when_it_cannot_forecast():
    y = np.arange(20.0)
    design = np.column_stack([np.ones(20), y])
    result = walk_forward_oos(y, design, y[:, None], embargo=4, min_train=150)
    assert result.n_forecasts == 0
    assert np.isnan(result.oos_r2)


def test_calibration_scores_a_well_calibrated_forecast_favourably():
    generator = np.random.default_rng(5)
    forecasts = generator.uniform(0.02, 0.6, size=6000)
    outcomes = (generator.random(6000) < forecasts).astype(float)
    report = calibration_report(forecasts, outcomes)
    # A perfectly calibrated forecast can only earn skill equal to its own
    # resolution over climatology; for this uniform prior that ceiling is about
    # 0.13, so the test asserts the achievable bound rather than a round number.
    ceiling = report.resolution / report.climatology_brier
    assert report.brier_skill_score > 0.9 * ceiling
    assert report.reliability < 0.002
    assert report.reliability < report.resolution
    assert report.mean_forecast == pytest.approx(report.base_rate, abs=0.02)


def test_calibration_punishes_a_biased_forecast():
    generator = np.random.default_rng(6)
    truth = generator.uniform(0.02, 0.5, size=6000)
    outcomes = (generator.random(6000) < truth).astype(float)
    inflated = np.clip(truth * 4.0, 0.0, 1.0)
    report = calibration_report(inflated, outcomes)
    assert report.reliability > 0.02
    assert report.brier_skill_score < 0.0


def test_deflated_sharpe_charges_for_the_number_of_trials():
    generator = np.random.default_rng(7)
    returns = generator.normal(0.012, 0.03, size=240)
    _, single = deflated_sharpe_ratio(returns, trials=1, periods_per_year=12)
    _, many = deflated_sharpe_ratio(returns, trials=500, periods_per_year=12)
    assert single > many
    assert 0.0 <= many <= 1.0


def test_bootstrap_detects_a_real_and_an_absent_difference():
    generator = np.random.default_rng(8)
    better = generator.normal(0.02, 0.03, size=240)
    worse = generator.normal(0.000, 0.03, size=240)
    difference, lower, upper, p_value = bootstrap_sharpe_difference(
        better, worse, periods_per_year=12, n_resamples=600
    )
    assert difference > 0.0
    assert lower < difference < upper
    assert p_value < 0.05

    same = generator.normal(0.005, 0.03, size=240)
    _, _, _, null_p = bootstrap_sharpe_difference(
        same, same.copy(), periods_per_year=12, n_resamples=600
    )
    assert null_p > 0.2
