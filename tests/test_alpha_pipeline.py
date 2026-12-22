"""End-to-end behaviour of the signal, calendar, and backtest layers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pandas", reason="the alpha study needs the optional stack")
pytest.importorskip("scipy", reason="the alpha study needs the optional stack")

from reachability_risk.alpha.backtest import (
    STRATEGIES,
    CausalRanker,
    CausalStandardizer,
    hedge_fraction_from_score,
    max_drawdown,
    newey_west_alpha,
    run_backtest,
    summarize,
)
from reachability_risk.alpha.calendar import monthly_expiries, weekly_sessions
from reachability_risk.alpha.config import AlphaConfig
from reachability_risk.alpha.data import DataBundle
from reachability_risk.alpha.panel import build_signal_panel
from reachability_risk.alpha.signal import SignalGenerator


def _synthetic_bundle(years: int = 6) -> DataBundle:
    dates = pd.bdate_range("2010-01-04", periods=252 * years)
    generator = np.random.default_rng(20260824)
    volatility = (
        0.008 + 0.006 * (1.0 + np.sin(np.linspace(0.0, 8.0 * np.pi, dates.size))) / 2.0
    )
    shocks = generator.standard_t(4, size=dates.size) / np.sqrt(2.0) * volatility
    price = 1000.0 * np.exp(np.cumsum(shocks))
    frame = pd.DataFrame(index=dates)
    frame.index.name = "date"
    frame["spx"] = price
    frame["vix"] = np.clip(volatility * np.sqrt(252) * 100.0 * 1.25, 9.0, 80.0)
    frame["skew"] = 118.0 + 8.0 * np.cos(np.linspace(0.0, 6.0 * np.pi, dates.size))
    frame["risk_free"] = 0.02
    frame["dividend_yield"] = 0.018
    frame["sp500tr"] = price * np.exp(np.arange(dates.size) * 0.018 / 252)
    frame["dtb3"] = 2.0
    return DataBundle(
        frame=frame, manifest={"synthetic": "0" * 64}, manifest_hash="0" * 64
    )


def _fast_config(**overrides) -> AlphaConfig:
    base = dict(
        start_date="2012-01-01",
        end_date="2013-12-31",
        horizon_trading_days=10,
        decision_steps=2,
        equity_grid_points=11,
        shock_nodes=5,
        n_regimes=2,
        estimation_window=300,
        min_history=260,
        market_paths=2_000,
        signal_window=60,
        signal_min_periods=20,
    )
    base.update(overrides)
    return AlphaConfig(**base)


def test_monthly_expiries_land_on_the_third_friday():
    dates = pd.bdate_range("2020-01-01", "2020-12-31")
    expiries = monthly_expiries(pd.DatetimeIndex(dates))
    assert len(expiries) == 12
    assert all(day.weekday() == 4 for day in expiries)
    assert pd.Timestamp("2020-03-20") in expiries
    assert pd.Timestamp("2020-06-19") in expiries


def test_monthly_expiries_fall_back_when_the_third_friday_is_a_holiday():
    dates = pd.DatetimeIndex(
        [d for d in pd.bdate_range("2021-04-01", "2021-04-30") if d.day != 16]
    )
    expiries = monthly_expiries(dates)
    assert len(expiries) == 1
    assert expiries[0] < pd.Timestamp("2021-04-16")


def test_weekly_sessions_pick_the_last_session_of_each_week():
    dates = pd.DatetimeIndex(pd.bdate_range("2021-01-04", "2021-01-29"))
    weeks = weekly_sessions(dates)
    assert list(weeks) == [
        pd.Timestamp("2021-01-08"),
        pd.Timestamp("2021-01-15"),
        pd.Timestamp("2021-01-22"),
        pd.Timestamp("2021-01-29"),
    ]


def test_signal_generator_never_standardizes_against_itself():
    generator = SignalGenerator(_fast_config())
    for value in np.linspace(0.0, 0.1, 30):
        generator.evaluate(model_ruin=float(value), market_ruin=0.0)
        generator.observe(float(value))
    before = generator.history_length
    decision = generator.evaluate(model_ruin=5.0, market_ruin=0.0)
    assert generator.history_length == before
    assert decision.z_score > 3.0


def test_signal_generator_abstains_without_enough_history():
    generator = SignalGenerator(_fast_config())
    decision = generator.evaluate(model_ruin=0.2, market_ruin=0.1)
    assert decision.decision == "ABSTAIN"
    assert not decision.actionable
    assert "insufficient trailing history" in " ".join(decision.reasons)


def test_signal_generator_abstains_on_non_finite_input():
    generator = SignalGenerator(_fast_config())
    decision = generator.evaluate(model_ruin=float("nan"), market_ruin=0.1)
    assert decision.decision == "ABSTAIN"


def test_causal_standardizer_withholds_a_score_until_it_has_history():
    scaler = CausalStandardizer(window=10, min_periods=5)
    assert np.isnan(scaler.score(1.0))
    for value in range(6):
        scaler.observe(float(value))
    assert np.isfinite(scaler.score(10.0))


def test_causal_ranker_survives_a_scale_change_that_breaks_a_z_score():
    """The gap is near-degenerate in calm markets and enormous in a crisis."""

    calm = list(np.linspace(0.0, 1e-4, 200))
    ranker = CausalRanker(window=250, min_periods=50)
    scaler = CausalStandardizer(window=250, min_periods=50)
    for value in calm:
        ranker.observe(value)
        scaler.observe(value)

    crisis = 0.25
    assert abs(scaler.score(crisis)) > 8.0
    ranked = ranker.score(crisis)
    assert 0.0 < ranked < 6.0
    # A value at the middle of its own history maps to the middle of the scale.
    assert abs(ranker.score(5e-5)) < 0.2


def test_causal_ranker_withholds_a_score_until_it_has_history():
    ranker = CausalRanker(window=10, min_periods=5)
    assert np.isnan(ranker.score(1.0))
    for value in range(6):
        ranker.observe(float(value))
    assert np.isfinite(ranker.score(10.0))


def test_hedge_sizing_map_is_monotone_and_bounded():
    config = _fast_config()
    assert hedge_fraction_from_score(-5.0, config) == 0.0
    assert hedge_fraction_from_score(0.0, config) == config.base_hedge_notional_fraction
    assert hedge_fraction_from_score(1.0, config) >= config.base_hedge_notional_fraction
    assert hedge_fraction_from_score(50.0, config) == config.max_hedge_notional_fraction


def test_max_drawdown_and_hac_alpha_behave():
    assert max_drawdown([1.0, 1.2, 0.6, 0.9]) == pytest.approx(-0.5)
    assert max_drawdown([]) == 0.0
    generator = np.random.default_rng(9)
    benchmark = generator.normal(0.01, 0.04, size=200)
    strategy = 0.004 + 0.7 * benchmark + generator.normal(0.0, 0.01, size=200)
    alpha, beta, t_statistic = newey_west_alpha(strategy, benchmark)
    assert alpha == pytest.approx(0.004, abs=0.003)
    assert beta == pytest.approx(0.7, abs=0.1)
    assert t_statistic > 2.0


@pytest.fixture(scope="module")
def solved():
    """Solve the synthetic panel once; it is the expensive part of this file."""

    bundle = _synthetic_bundle()
    config = _fast_config()
    panel = build_signal_panel(bundle, config, workers=1).frame
    return bundle, config, panel


def test_backtest_runs_end_to_end_on_synthetic_data(solved):
    bundle, config, panel = solved
    assert len(panel) > 50
    assert panel["model_robust_ruin"].between(0.0, 1.0).all()
    assert panel["market_ruin"].between(0.0, 1.0).all()

    result = run_backtest(bundle, panel, config)
    assert len(result.cycles) > 12
    for name in STRATEGIES:
        assert f"overlay_return_{name}" in result.cycles

    summary = summarize(result, config)
    assert set(STRATEGIES).issubset(summary.index)
    assert "spx_buy_and_hold" in summary.index
    assert np.isfinite(summary.loc["static_convexity", "sharpe"])
    # The static rule always owns the hedge, so it can never deviate from itself.
    assert summary.loc["static_convexity", "active_cycles"] == 0
    assert summary["max_drawdown"].le(0.0).all()


def test_every_traded_signal_predates_its_own_roll(solved):
    bundle, config, panel = solved
    result = run_backtest(bundle, panel, config)
    assert (result.cycles["signal_date"] < result.cycles["open_date"]).all()
