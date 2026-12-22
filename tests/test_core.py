from __future__ import annotations

import numpy as np
import pytest

from reachability_risk import (
    ConstraintSet,
    DecisionContext,
    DefenseAction,
    EnforcedWealthModel,
    LiquiditySpec,
    MarketStep,
    PortfolioState,
)


def _liquidity(
    n_assets: int,
    *,
    depth: float = 1_000.0,
    spread_bps: float = 0.0,
    impact: float = 0.0,
    exponent: float = 1.5,
) -> LiquiditySpec:
    return LiquiditySpec(
        dollar_depth=np.full(n_assets, depth),
        half_spread_bps=np.full(n_assets, spread_bps),
        impact_coefficient=np.full(n_assets, impact),
        impact_exponent=exponent,
    )


def _context(
    constraints: ConstraintSet,
    *,
    spread_bps: float = 0.0,
    impact: float = 0.0,
) -> DecisionContext:
    return DecisionContext(
        liquidity=_liquidity(
            constraints.n_assets,
            spread_bps=spread_bps,
            impact=impact,
        ),
        constraints=constraints,
    )


def test_finite_liquidity_cost_is_symmetric_nonnegative_and_convex() -> None:
    liquidity = _liquidity(1, depth=100.0, spread_bps=5.0, impact=0.2)
    small = liquidity.execution_cost([10.0])
    large = liquidity.execution_cost([20.0])

    assert small == pytest.approx(liquidity.execution_cost([-10.0]))
    assert small > 0.0
    assert large > 2.0 * small
    assert liquidity.execution_cost([0.0]) == 0.0


def test_declared_execution_capacity_is_a_hard_action_limit() -> None:
    liquidity = LiquiditySpec(
        dollar_depth=[100.0],
        half_spread_bps=[0.0],
        impact_coefficient=[0.0],
        max_trade_dollars=[10.0],
    )

    assert liquidity.trade_is_feasible([10.0])
    assert not liquidity.trade_is_feasible([10.01])
    with pytest.raises(ValueError, match="execution capacity"):
        liquidity.execution_cost([10.01])


def test_transition_separates_shadow_from_enforced_wealth() -> None:
    state = PortfolioState.initial([100.0], cash=20.0)
    constraints = ConstraintSet.unconstrained(1)
    step = MarketStep(
        returns=[-0.10],
        context=_context(constraints, spread_bps=10.0),
        next_regime="stress",
    )
    action = DefenseAction([-20.0], label="preemptive_sale")
    model = EnforcedWealthModel(survival_wealth=0.0)

    result = model.transition(state, action, step)

    assert result.execution_cost == pytest.approx(0.02)
    assert result.state.shadow_wealth == pytest.approx(110.0)
    assert result.state.enforced_wealth == pytest.approx(111.98)
    assert result.state.enforced_wealth > result.state.shadow_wealth
    assert result.state.regime == "stress"
    assert not result.state.ruined


def test_redemption_touches_both_ledgers_but_defence_cost_only_enforced() -> None:
    constraints = ConstraintSet(
        margin_rates=[0.0],
        collateral_haircuts=[0.0],
        collateral_eligible=[True],
        funding_limit=100.0,
        collateral_call=0.0,
        redemption_due=15.0,
        max_leverage=np.inf,
        mandate_min_weights=[-np.inf],
        mandate_max_weights=[np.inf],
    )
    state = PortfolioState.initial([50.0], cash=50.0)
    step = MarketStep(returns=[0.0], context=_context(constraints, spread_bps=5.0))
    result = EnforcedWealthModel(0.0).transition(state, DefenseAction([-10.0]), step)

    assert result.state.shadow_wealth == pytest.approx(85.0)
    assert result.state.enforced_wealth == pytest.approx(84.995)
    assert result.state.cumulative_redemptions == 15.0
    assert result.state.cumulative_execution_cost == pytest.approx(0.005)


def test_action_induced_drain_does_not_contaminate_reference_shadow() -> None:
    current = _context(ConstraintSet.unconstrained(1))
    stressed_constraints = ConstraintSet(
        margin_rates=[0.0],
        collateral_haircuts=[0.0],
        collateral_eligible=[True],
        funding_limit=100.0,
        collateral_call=0.0,
        redemption_due=50.0,
        max_leverage=np.inf,
        mandate_min_weights=[-np.inf],
        mandate_max_weights=[np.inf],
    )
    step = MarketStep(
        returns=[0.0],
        context=current,
        next_context=_context(stressed_constraints),
        reference_returns=[0.0],
        reference_redemption_due=0.0,
    )

    result = EnforcedWealthModel(0.0).transition(
        PortfolioState.initial([100.0], cash=0.0),
        DefenseAction.hold(1),
        step,
    )

    assert result.state.enforced_wealth == pytest.approx(50.0)
    assert result.state.shadow_wealth == pytest.approx(100.0)


def test_all_institutional_constraint_families_are_reported() -> None:
    state = PortfolioState.initial([80.0, 40.0], cash=-30.0)
    constraints = ConstraintSet(
        margin_rates=[0.8, 0.8],
        collateral_haircuts=[1.0, 1.0],
        collateral_eligible=[True, True],
        funding_limit=10.0,
        collateral_call=5.0,
        redemption_due=20.0,
        max_leverage=1.0,
        mandate_min_weights=[0.0, 0.0],
        mandate_max_weights=[0.5, 0.5],
        minimum_cash=0.0,
    )
    model = EnforcedWealthModel(survival_wealth=100.0)

    report = model.evaluate_constraints(
        state, constraints, cash_before_redemption=-30.0
    )

    assert {
        "survival",
        "margin",
        "funding",
        "collateral",
        "redemption",
        "leverage",
        "mandate_upper",
        "cash",
    }.issubset(set(report.violations))
    assert report.margin_required == pytest.approx(96.0)
    assert report.available_collateral == 0.0
    assert not report.feasible


def test_constraint_breach_can_be_diagnostic_without_defining_ruin() -> None:
    constraints = ConstraintSet(
        margin_rates=[1.0],
        collateral_haircuts=[1.0],
        collateral_eligible=[True],
        funding_limit=0.0,
        collateral_call=0.0,
        redemption_due=0.0,
        max_leverage=0.5,
        mandate_min_weights=[-np.inf],
        mandate_max_weights=[np.inf],
    )
    state = PortfolioState.initial([100.0], cash=20.0)
    step = MarketStep(returns=[0.0], context=_context(constraints))
    model = EnforcedWealthModel(
        survival_wealth=0.0, failure_constraints=frozenset({"survival"})
    )

    result = model.transition(state, DefenseAction.hold(1), step)

    assert "leverage" in result.constraints.violations
    assert not result.state.ruined


def test_inadmissible_post_trade_state_cannot_be_cured_by_next_return() -> None:
    constraints = ConstraintSet(
        margin_rates=[0.0],
        collateral_haircuts=[0.0],
        collateral_eligible=[True],
        funding_limit=100.0,
        collateral_call=0.0,
        redemption_due=0.0,
        max_leverage=1.5,
        mandate_min_weights=[-np.inf],
        mandate_max_weights=[np.inf],
    )
    state = PortfolioState.initial([100.0], cash=100.0)
    # Buying another 200 creates post-trade exposure 300 and cash -100:
    # leverage is 1.5 at equality.  Buy 201 to breach it.  A subsequent +100%
    # return would reduce leverage, but admissibility is checked first.
    action = DefenseAction([201.0])
    step = MarketStep(returns=[1.0], context=_context(constraints))

    result = EnforcedWealthModel(0.0).transition(state, action, step)

    assert result.newly_ruined
    assert result.state.ruined
    assert "leverage" in result.constraints.violations
    assert result.state.t == 1
    assert result.state.positions[0] == pytest.approx(301.0)


def test_direct_transition_cannot_cure_an_already_failed_current_state() -> None:
    constraints = ConstraintSet(
        margin_rates=[0.0],
        collateral_haircuts=[0.0],
        collateral_eligible=[True],
        funding_limit=np.inf,
        collateral_call=0.0,
        redemption_due=0.0,
        max_leverage=0.5,
        mandate_min_weights=[-np.inf],
        mandate_max_weights=[np.inf],
    )
    state = PortfolioState.initial([100.0], cash=0.0)

    result = EnforcedWealthModel(0.0).transition(
        state,
        DefenseAction([-100.0], label="too_late_cure"),
        MarketStep([0.0], _context(constraints)),
    )

    assert result.newly_ruined
    assert result.state.ruined
    assert result.action.label == "current_failure_no_action"
    assert result.execution_cost == 0.0
    assert result.state.positions[0] == 100.0


def test_cash_settlement_redemption_is_distinct_from_general_funding() -> None:
    constraints = ConstraintSet(
        margin_rates=[0.0],
        collateral_haircuts=[0.0],
        collateral_eligible=[True],
        funding_limit=100.0,
        collateral_call=0.0,
        redemption_due=20.0,
        max_leverage=np.inf,
        mandate_min_weights=[-np.inf],
        mandate_max_weights=[np.inf],
    )
    state = PortfolioState.initial([100.0], cash=10.0)
    report = EnforcedWealthModel(0.0).evaluate_constraints(
        state, constraints, cash_before_redemption=10.0
    )

    assert report.funding_buffer > 0.0
    assert report.redemption_buffer < 0.0
    assert "redemption" in report.violations


def test_scheduled_redemption_is_checked_after_declared_cash_accrual() -> None:
    constraints = ConstraintSet(
        margin_rates=[0.0],
        collateral_haircuts=[0.0],
        collateral_eligible=[True],
        funding_limit=0.0,
        collateral_call=0.0,
        redemption_due=10.0,
        max_leverage=np.inf,
        mandate_min_weights=[-np.inf],
        mandate_max_weights=[np.inf],
    )
    context = DecisionContext(
        liquidity=_liquidity(1),
        constraints=constraints,
        cash_rate=0.20,
    )
    state = PortfolioState.initial([100.0], cash=9.0)

    result = EnforcedWealthModel(0.0).transition(
        state, DefenseAction.hold(1), MarketStep([0.0], context)
    )

    assert not result.state.ruined
    assert result.constraints.redemption_buffer == pytest.approx(0.8)
    assert result.state.cash == pytest.approx(0.8)


def test_hidden_next_context_is_used_only_for_post_shock_enforcement() -> None:
    current = _context(ConstraintSet.unconstrained(1))
    next_constraints = ConstraintSet(
        margin_rates=[0.0],
        collateral_haircuts=[0.0],
        collateral_eligible=[True],
        funding_limit=0.0,
        collateral_call=0.0,
        redemption_due=0.0,
        max_leverage=0.5,
        mandate_min_weights=[-np.inf],
        mandate_max_weights=[np.inf],
    )
    hidden_next = _context(next_constraints)
    state = PortfolioState.initial([100.0], cash=0.0)

    result = EnforcedWealthModel(0.0).transition(
        state,
        DefenseAction.hold(1),
        MarketStep([0.0], current, next_context=hidden_next),
    )

    assert result.state.ruined
    assert "leverage" in result.constraints.violations


def test_shadow_enforced_wedge_matches_pathwise_accounting_identity() -> None:
    constraints = ConstraintSet(
        margin_rates=[0.0],
        collateral_haircuts=[0.0],
        collateral_eligible=[True],
        funding_limit=np.inf,
        collateral_call=0.0,
        redemption_due=5.0,
        max_leverage=np.inf,
        mandate_min_weights=[-np.inf],
        mandate_max_weights=[np.inf],
    )
    context = DecisionContext(
        liquidity=_liquidity(1, spread_bps=10.0),
        constraints=constraints,
        cash_rate=0.02,
        funding_rate=0.05,
    )
    model = EnforcedWealthModel(-1_000.0)
    state = PortfolioState.initial([100.0], cash=20.0)
    wedge = 0.0

    for trade, realized_return in ((-20.0, 0.10), (10.0, -0.05)):
        action = DefenseAction([trade])
        enforced_post_action = state.positions + action.trades
        reference_shadow = state.shadow_positions
        cost = context.liquidity.execution_cost(action.trades)
        post_trade_cash = state.cash - trade - cost
        enforced_rate = (
            context.cash_rate if post_trade_cash >= 0.0 else context.funding_rate
        )
        shadow_rate = (
            context.cash_rate if state.shadow_cash >= 0.0 else context.funding_rate
        )
        wedge += float(
            np.dot(enforced_post_action - reference_shadow, [realized_return])
        )
        wedge += (
            post_trade_cash * enforced_rate - state.shadow_cash * shadow_rate - cost
        )
        result = model.transition(
            state,
            action,
            MarketStep([realized_return], context),
        )
        state = result.state

    assert state.enforced_wealth - state.shadow_wealth == pytest.approx(wedge)
    assert state.cumulative_execution_cost == pytest.approx(0.03)
    assert state.cumulative_redemptions == pytest.approx(10.0)


def test_inputs_are_copied_read_only_and_validated() -> None:
    original = np.array([100.0])
    state = PortfolioState.initial(original, cash=10.0)
    original[0] = -999.0
    assert state.positions[0] == 100.0
    with pytest.raises(ValueError, match="read-only"):
        state.positions[0] = 1.0

    with pytest.raises(ValueError, match="strictly greater than -1"):
        MarketStep(
            returns=[-1.0],
            context=_context(ConstraintSet.unconstrained(1)),
        )
    with pytest.raises(ValueError, match="dimensions"):
        EnforcedWealthModel(0.0).transition(
            state,
            DefenseAction([0.0, 0.0]),
            MarketStep(returns=[0.0], context=_context(ConstraintSet.unconstrained(1))),
        )


def test_unbounded_leverage_constraint_never_emits_nan() -> None:
    state = PortfolioState.initial([-10.0], cash=0.0)
    report = EnforcedWealthModel(-20.0).evaluate_constraints(
        state, ConstraintSet.unconstrained(1)
    )

    assert np.isposinf(report.leverage_buffer)
    assert all(
        not np.isnan(value)
        for value in (
            report.survival_buffer,
            report.margin_buffer,
            report.funding_buffer,
            report.collateral_buffer,
            report.redemption_buffer,
            report.leverage_buffer,
            report.mandate_lower_buffer,
            report.mandate_upper_buffer,
            report.cash_buffer,
        )
    )
