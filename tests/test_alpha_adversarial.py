"""The hostile-review battery must actually detect what it claims to detect."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pandas", reason="the alpha study needs the optional stack")
pytest.importorskip("scipy", reason="the alpha study needs the optional stack")

from reachability_risk.alpha.adversarial import (
    multiplicity_report,
    orthogonalized_gap,
    repackaging_report,
    subperiod_table,
    yearly_table,
)
from reachability_risk.alpha.report import risk_management_table


def _panel(n: int = 600, *, gap_is_vix: bool) -> pd.DataFrame:
    generator = np.random.default_rng(17)
    dates = pd.bdate_range("2010-01-01", periods=n, freq="W-FRI")
    vix = np.exp(generator.normal(np.log(18.0), 0.35, size=n))
    frame = pd.DataFrame(index=dates)
    frame.index.name = "date"
    frame["vix"] = vix
    frame["term_slope"] = 1.05 + generator.normal(0.0, 0.05, size=n)
    frame["skew_index"] = 125.0 + generator.normal(0.0, 6.0, size=n)
    frame["realized_vol_21"] = vix / 100.0 * 0.9
    frame["passive_distance"] = 3.0 - vix / 30.0
    frame["forward_return"] = generator.normal(0.006, 0.04, size=n)
    frame["forward_min_return"] = -np.abs(generator.normal(0.03, 0.02, size=n))
    frame["forward_passive_breach"] = (frame["forward_min_return"] < -0.06).astype(
        float
    )
    frame["model_passive_ruin"] = np.clip(vix / 400.0, 0.0, 1.0)
    frame["model_robust_ruin"] = np.clip(vix / 600.0, 0.0, 1.0)
    frame["market_ruin"] = np.clip(vix / 650.0, 0.0, 1.0)
    if gap_is_vix:
        frame["gap"] = 0.004 * np.log(vix)
    else:
        frame["gap"] = generator.normal(0.0, 0.01, size=n)
    return frame


def _cycles(n: int = 180) -> pd.DataFrame:
    generator = np.random.default_rng(23)
    dates = pd.bdate_range("2006-01-20", periods=n, freq="ME")
    market = generator.normal(0.006, 0.04, size=n)
    frame = pd.DataFrame(index=dates)
    frame.index.name = "close_date"
    frame["spx_total_return"] = market
    frame["premium_fraction"] = 0.008
    frame["payoff_fraction"] = np.maximum(-market - 0.05, 0.0)
    frame["tenor_days"] = 30.0
    frame["risk_free_at_open"] = 0.02
    for name, size in (
        ("static_convexity", np.ones(n)),
        (
            "passive_distance",
            np.clip(1.0 + generator.normal(0.0, 0.4, size=n), 0.0, 2.0),
        ),
        ("enforced_gap", np.clip(1.0 + generator.normal(0.0, 0.5, size=n), 0.0, 2.0)),
    ):
        pnl = size * (frame["payoff_fraction"] - frame["premium_fraction"])
        frame[f"hedge_notional_{name}"] = size
        frame[f"overlay_pnl_{name}"] = pnl
        frame[f"overlay_return_{name}"] = market + pnl
    return frame


def test_repackaging_report_detects_a_relabelled_volatility_signal():
    disguised = repackaging_report(_panel(gap_is_vix=True))
    assert disguised.explained_r_squared > 0.99
    assert disguised.residual_share < 0.05
    assert abs(disguised.correlations["log_vix"]) > 0.95


def test_repackaging_report_clears_a_genuinely_independent_signal():
    independent = repackaging_report(_panel(gap_is_vix=False))
    assert independent.explained_r_squared < 0.10
    assert independent.residual_share > 0.9


def test_orthogonalized_gap_is_causal_and_empty_before_its_burn_in():
    residual = orthogonalized_gap(_panel(gap_is_vix=False), min_train=100)
    assert residual.iloc[:100].isna().all()
    assert residual.iloc[100:].notna().all()


def test_orthogonalizing_a_pure_volatility_signal_leaves_nothing():
    residual = orthogonalized_gap(_panel(gap_is_vix=True), min_train=100).dropna()
    raw = _panel(gap_is_vix=True)["gap"]
    assert residual.std() < 0.02 * raw.std()


def test_subperiod_and_yearly_tables_cover_the_sample():
    cycles = _cycles()
    strategies = ("static_convexity", "passive_distance", "enforced_gap")
    windows = subperiod_table(cycles, strategies)
    assert "global-financial-crisis" in windows.index
    assert "spx_total_return" in windows.columns
    yearly = yearly_table(cycles, strategies)
    assert yearly.index.min() == 2006
    assert set(strategies).issubset(yearly.columns)


def test_multiplicity_report_charges_for_trials():
    cycles = _cycles()
    few = multiplicity_report(cycles, trials=1, periods_per_year=12.0)
    many = multiplicity_report(cycles, trials=1000, periods_per_year=12.0)
    assert few.deflated_probability >= many.deflated_probability
    assert set(many.comparisons) == {"static_convexity", "passive_distance"}
    for values in many.comparisons.values():
        assert len(values) == 4


def test_risk_management_table_prices_protection_in_risk_units():
    table = risk_management_table(_cycles())
    assert set(table.index) == {"static_convexity", "passive_distance", "enforced_gap"}
    assert (table["worst_cycle"] >= table["worst_cycle_spx"] - 1e-12).all()
    assert table["downside_deviation"].gt(0.0).all()
