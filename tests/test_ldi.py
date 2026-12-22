"""The multi-route pension instantiation must inherit the core invariants."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pandas", reason="the LDI study needs the optional stack")
pytest.importorskip("scipy", reason="the LDI study needs the optional stack")

from reachability_risk.ldi.config import LDIConfig
from reachability_risk.ldi.decision import evaluate_decision_loss
from reachability_risk.ldi.engine import (
    LDIReachabilityEngine,
    YieldRegimeModel,
    estimate_yield_regime_model,
)
from reachability_risk.ldi.fund import (
    BUFFER_LEVELS,
    LDIFundSpec,
    RouteSpec,
    build_action_menu,
    profile_summary,
    scheme_profiles,
)
from reachability_risk.ldi.killtest import _demean_by_date
from reachability_risk.ldi.waterfall import passive_outcome, run_waterfall


def _model(n_regimes: int = 2) -> YieldRegimeModel:
    return YieldRegimeModel(
        daily_volatility_bp=tuple(3.0 * (1.0 + index) for index in range(n_regimes)),
        daily_transition=tuple(
            tuple(
                0.85 if row == column else 0.15 / (n_regimes - 1)
                for column in range(n_regimes)
            )
            for row in range(n_regimes)
        ),
        step_nodes=(-2.2, -1.1, -0.4, 0.0, 0.4, 1.1, 2.2),
        current_regime=n_regimes - 1,
        observation_count=756,
    )


def _fast_config(**overrides) -> LDIConfig:
    base = dict(
        horizon_trading_days=6,
        decision_steps=3,
        buffer_grid_points=9,
        pipeline_grid_points=3,
        shock_nodes=5,
        n_regimes=2,
    )
    base.update(overrides)
    return LDIConfig(**base)


def test_margin_arithmetic_matches_an_explicit_pv01():
    spec = LDIFundSpec(name="test", liability_duration=20.0, funding_ratio=1.0)
    assert spec.pv01(1.0) == pytest.approx(0.002)
    assert spec.margin_call(1.0, 100.0) == pytest.approx(0.20)
    assert spec.margin_call(0.5, 100.0) == pytest.approx(0.10)
    # Falling yields return collateral rather than consuming it.
    assert spec.margin_call(1.0, -50.0) == pytest.approx(-0.10)
    assert spec.yield_headroom_bp(0.05) == pytest.approx(25.0)


def test_the_two_topologies_are_a_genuine_counterexample():
    """Equal total liquidity and equal headroom, different settlement lags."""

    schemes = {spec.name: spec for spec in scheme_profiles()}
    for buffer in BUFFER_LEVELS:
        gilt = schemes[f"gilt_rich_{int(buffer * 1000):03d}"]
        pooled = schemes[f"pooled_rich_{int(buffer * 1000):03d}"]
        left, right = profile_summary(gilt), profile_summary(pooled)
        assert left["total_liquidity"] == pytest.approx(right["total_liquidity"])
        assert left["yield_headroom_bp"] == pytest.approx(right["yield_headroom_bp"])
        assert left["initial_buffer"] == pytest.approx(right["initial_buffer"])
        # The only difference is where the liquidity sits.
        assert left["fast_liquidity"] > right["fast_liquidity"]


def test_route_menu_degrades_under_stress_and_excludes_slow_routes():
    spec = scheme_profiles()[0]
    calm = {
        action.action_id: action for action in build_action_menu(spec, stressed=False)
    }
    stressed = {
        action.action_id: action for action in build_action_menu(spec, stressed=True)
    }
    assert "sponsor_call" not in calm, (
        "a four-step route cannot defend a two-week horizon"
    )
    assert "hold" in calm and "dehedge" in calm
    for name in ("gilt_repo", "listed_equity_sale"):
        assert stressed[name].arrives_next_step < calm[name].arrives_next_step
    assert calm["pooled_redemption"].arrives_in_two_steps > 0.0
    assert calm["pooled_redemption"].arrives_next_step == 0.0


def test_waterfall_breaches_on_the_september_2022_path():
    path = np.array([17.5, 61.6, 36.1, -8.8, 2.1])
    for spec in scheme_profiles():
        outcome = run_waterfall(spec, path, stressed=True)
        assert outcome.breached
        assert outcome.worst_buffer < 0.0
    calm = np.array([3.0, 2.0, -1.0, 4.0, 1.0])
    for spec in scheme_profiles():
        assert not run_waterfall(spec, calm, stressed=False).breached


def test_waterfall_is_never_worse_than_doing_nothing():
    generator = np.random.default_rng(4)
    for _ in range(40):
        path = generator.normal(6.0, 14.0, size=5)
        for spec in scheme_profiles():
            active = run_waterfall(spec, path, stressed=False)
            passive = passive_outcome(spec, path)
            assert active.steps_survived >= passive.steps_survived
            if not active.breached and not passive.breached:
                # Worst buffer is only comparable when both replays ran the
                # whole path; a scheme that survives longer records its shortfall
                # at a later and larger cumulative yield move.
                assert active.worst_buffer >= passive.worst_buffer - 1e-12


def test_engine_preserves_the_ordering_invariants():
    config = _fast_config()
    engine = LDIReachabilityEngine(config, scheme_profiles()[1])
    outputs = engine.solve(model=_model(), initial_buffers=(0.03, 0.05, 0.09))
    for output in outputs:
        assert output.nominal_ruin <= output.passive_ruin + 1e-12
        assert output.nominal_ruin <= output.robust_ruin + 1e-12
        assert 0.0 <= output.robust_ruin <= 1.0
    # A larger collateral buffer cannot raise ruin.
    values = [output.passive_ruin for output in outputs]
    assert values == sorted(values, reverse=True)


def test_shortening_a_settlement_lag_cannot_raise_minimum_ruin():
    """Monotonicity: a strictly faster route enlarges the admissible set."""

    config = _fast_config()
    engine = LDIReachabilityEngine(config, scheme_profiles()[6])
    for output in engine.solve(model=_model(), initial_buffers=(0.03, 0.05)):
        assert output.attribution["settlement_lag"] >= -1e-12
        assert output.attribution["active_defense"] >= -1e-12
        assert output.attribution["model_ambiguity"] >= -1e-12


def test_a_scheme_with_no_routes_earns_nothing_from_control():
    """Decorative-control null: with only `hold`, optimal must equal passive."""

    spec = LDIFundSpec(
        name="inert", initial_buffer=0.05, routes=(), hedge_levels=(1.0,)
    )
    engine = LDIReachabilityEngine(_fast_config(), spec)
    output = engine.solve(
        model=_model(), initial_buffers=(0.05,), with_attribution=False
    )[0]
    assert output.nominal_ruin == pytest.approx(output.passive_ruin, abs=1e-12)


def test_a_faster_topology_is_weakly_safer_under_control():
    config = _fast_config()
    model = _model()
    schemes = {spec.name: spec for spec in scheme_profiles()}
    gilt = LDIReachabilityEngine(config, schemes["gilt_rich_050"]).solve(
        model=model, initial_buffers=(0.05,), with_attribution=False
    )[0]
    pooled = LDIReachabilityEngine(config, schemes["pooled_rich_050"]).solve(
        model=model, initial_buffers=(0.05,), with_attribution=False
    )[0]
    # Identical passive risk, because the passive policy uses no route at all.
    assert gilt.passive_ruin == pytest.approx(pooled.passive_ruin, abs=1e-12)
    # Different controlled risk, because the routes settle at different speeds.
    assert gilt.nominal_ruin <= pooled.nominal_ruin + 1e-12


def test_regime_estimation_is_causal_and_validated():
    generator = np.random.default_rng(11)
    changes = generator.normal(0.0, 5.0, size=900)
    model = estimate_yield_regime_model(changes, n_regimes=2, n_nodes=7, step_days=2)
    assert model.n_regimes == 2
    assert model.daily_volatility_bp[0] <= model.daily_volatility_bp[1]
    assert np.allclose(np.asarray(model.daily_transition).sum(axis=1), 1.0)
    assert len(model.step_nodes) == 7
    with pytest.raises(ValueError):
        estimate_yield_regime_model(changes[:20], n_regimes=2, n_nodes=7, step_days=2)


def test_route_spec_stress_multipliers_apply():
    route = RouteSpec(
        route_id="r",
        source="s",
        delay=1,
        capacity_per_step=0.04,
        unit_cost=0.001,
        stress_capacity_multiplier=0.5,
        stress_cost_multiplier=3.0,
    )
    assert route.capacity(False) == pytest.approx(0.04)
    assert route.capacity(True) == pytest.approx(0.02)
    assert route.cost(True) == pytest.approx(0.003)


def test_maximum_deliverable_respects_the_horizon():
    spec = scheme_profiles()[0]
    short = spec.maximum_deliverable(stressed=False, horizon=1)
    long = spec.maximum_deliverable(stressed=False, horizon=4)
    assert 0.0 < short < long
    assert spec.maximum_deliverable(stressed=True, horizon=4) < long


def test_within_date_demeaning_removes_each_date_mean():
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01"] * 3 + ["2020-01-08"] * 3),
            "a": [1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
            "b": [0.0, 1.0, 2.0, 5.0, 5.0, 5.0],
        }
    )
    demeaned = _demean_by_date(frame, ["a", "b"])
    grouped = demeaned.groupby("date")[["a", "b"]].mean()
    assert np.allclose(grouped.to_numpy(), 0.0)


def test_decision_loss_ranks_a_perfect_signal_first():
    generator = np.random.default_rng(6)
    n = 600
    breach = (generator.random(n) < 0.12).astype(float)
    frame = pd.DataFrame(
        {
            "date": pd.bdate_range("2010-01-01", periods=n, freq="W-FRI"),
            "scheme": "only",
            "forward_waterfall_breach": breach,
            "oracle": breach + generator.normal(0.0, 0.01, size=n),
            "noise": generator.normal(0.0, 1.0, size=n),
        }
    )
    losses = evaluate_decision_loss(
        frame, signals=["oracle", "noise"], min_periods=50, window=200
    )
    assert losses.index[0] == "oracle"
    assert (
        losses.loc["oracle", "loss_per_period"] < losses.loc["noise", "loss_per_period"]
    )
    assert (
        losses.loc["oracle", "loss_per_period"]
        < losses.loc["never_derisk", "loss_per_period"]
    )
    assert set(losses.index) >= {"oracle", "noise", "never_derisk", "always_derisk"}
