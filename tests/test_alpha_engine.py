"""The retail instantiation must inherit the core theorem's invariants."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pandas", reason="the alpha study needs the optional stack")
pytest.importorskip("scipy", reason="the alpha study needs the optional stack")

from reachability_risk.alpha.config import AlphaConfig, RetailPortfolioSpec
from reachability_risk.alpha.engine import (
    EnforcedWealthEngine,
    RegimeModel,
    cushion_from_leverage,
    estimate_regime_model,
)


def _model(n_regimes: int = 3) -> RegimeModel:
    volatility = tuple(0.006 * (1.0 + index) for index in range(n_regimes))
    transition = tuple(
        tuple(
            0.8 if row == column else 0.2 / (n_regimes - 1)
            for column in range(n_regimes)
        )
        for row in range(n_regimes)
    )
    nodes = (-2.4, -1.3, -0.7, -0.25, 0.0, 0.25, 0.7, 1.3, 2.4)
    return RegimeModel(
        daily_volatility=volatility,
        daily_transition=transition,
        step_nodes=nodes,
        current_regime=n_regimes - 1,
        observation_count=756,
    )


def test_cushion_recursion_matches_an_explicit_balance_sheet():
    """``rho`` really is a sufficient statistic for the levered account."""

    config = AlphaConfig()
    engine = EnforcedWealthEngine(config)
    spec = config.portfolio
    equity, notional = 100_000.0, 300_000.0
    cushion = equity / notional
    rate, days = 0.04, 5

    for retained, gross in ((1.0, 0.97), (0.9, 1.02), (0.7, 0.88)):
        cost = spec.delever_cost_rate * notional * (1.0 - retained)
        traded_notional = notional * retained
        traded_equity = equity - cost
        debt = max(traded_notional - traded_equity, 0.0)
        interest = (rate + spec.financing_spread) * days / 252.0 * debt
        final_equity = traded_equity + traded_notional * (gross - 1.0) - interest
        final_notional = traded_notional * gross
        expected = final_equity / final_notional

        actual = engine._next_cushion(cushion, retained, gross, days, rate)
        assert actual == pytest.approx(expected, rel=1e-12)


def test_passive_dominates_nominal_and_nominal_never_exceeds_robust():
    engine = EnforcedWealthEngine(AlphaConfig())
    output = engine.solve(
        cushion=cushion_from_leverage(3.0),
        model=_model(),
        risk_free_rate=0.03,
    )
    assert output.nominal_ruin <= output.passive_ruin + 1e-12
    assert output.nominal_ruin <= output.robust_ruin + 1e-12
    assert 0.0 <= output.robust_ruin <= 1.0


def test_a_larger_defence_capacity_cannot_raise_minimum_ruin():
    """Theorem: enlarging the admissible action set is weakly beneficial."""

    engine = EnforcedWealthEngine(AlphaConfig())
    output = engine.solve(
        cushion=cushion_from_leverage(3.5),
        model=_model(),
        risk_free_rate=0.03,
    )
    assert output.attribution["defense_capacity"] >= -1e-12
    assert output.attribution["active_defense"] >= -1e-12


def test_margin_escalation_can_only_hurt():
    engine = EnforcedWealthEngine(AlphaConfig())
    output = engine.solve(
        cushion=cushion_from_leverage(3.5),
        model=_model(),
        risk_free_rate=0.03,
    )
    assert output.attribution["margin_escalation"] >= -1e-12
    assert output.attribution["model_ambiguity"] >= -1e-12


def test_decorative_defence_earns_nothing():
    """With a one-rung ladder the controller has no choice and must abstain."""

    spec = RetailPortfolioSpec(exposure_levels=(1.0,))
    engine = EnforcedWealthEngine(AlphaConfig(portfolio=spec))
    output = engine.solve(
        cushion=cushion_from_leverage(3.5),
        model=_model(),
        risk_free_rate=0.03,
        with_attribution=False,
    )
    assert output.nominal_ruin == pytest.approx(output.passive_ruin, abs=1e-12)


def test_ruin_rises_with_leverage_and_falls_with_a_calmer_regime():
    engine = EnforcedWealthEngine(AlphaConfig())
    model = _model()
    stressed = engine.solve(
        cushion=cushion_from_leverage(4.0),
        model=model,
        risk_free_rate=0.03,
        with_attribution=False,
    )
    safer = engine.solve(
        cushion=cushion_from_leverage(2.0),
        model=model,
        risk_free_rate=0.03,
        with_attribution=False,
    )
    assert safer.passive_ruin <= stressed.passive_ruin + 1e-12

    calm = RegimeModel(
        daily_volatility=model.daily_volatility,
        daily_transition=model.daily_transition,
        step_nodes=model.step_nodes,
        current_regime=0,
        observation_count=model.observation_count,
    )
    quiet = engine.solve(
        cushion=cushion_from_leverage(4.0),
        model=calm,
        risk_free_rate=0.03,
        with_attribution=False,
    )
    assert quiet.passive_ruin <= stressed.passive_ruin + 1e-12


def test_engine_refuses_a_degenerate_cushion():
    engine = EnforcedWealthEngine(AlphaConfig())
    output = engine.solve(cushion=0.0, model=_model(), risk_free_rate=0.03)
    assert output.refused
    assert output.refusal_reasons


def test_maintenance_rate_is_monotone_and_bounded():
    spec = RetailPortfolioSpec()
    assert spec.maintenance_rate(0.05) == spec.maintenance_floor
    assert spec.maintenance_rate(3.0) == spec.maintenance_cap
    assert spec.maintenance_rate(0.20) > spec.maintenance_rate(0.12)
    with pytest.raises(ValueError):
        spec.maintenance_rate(0.0)


def test_regime_estimation_uses_only_the_supplied_history():
    generator = np.random.default_rng(3)
    returns = generator.normal(0.0, 0.01, size=900)
    model = estimate_regime_model(returns, n_regimes=3, n_nodes=9, step_days=5)
    assert model.n_regimes == 3
    assert model.observation_count == 900
    assert all(value > 0.0 for value in model.daily_volatility)
    assert list(model.daily_volatility) == sorted(model.daily_volatility)
    rows = np.asarray(model.daily_transition)
    assert np.allclose(rows.sum(axis=1), 1.0)
    assert len(model.step_nodes) == 9

    with pytest.raises(ValueError):
        estimate_regime_model(returns[:10], n_regimes=3, n_nodes=9, step_days=5)


def test_step_days_partition_the_horizon_exactly():
    engine = EnforcedWealthEngine(
        AlphaConfig(horizon_trading_days=21, decision_steps=4)
    )
    assert sum(engine.step_days) == 21
    assert len(engine.step_days) == 4
