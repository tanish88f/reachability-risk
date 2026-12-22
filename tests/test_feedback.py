import numpy as np
import pytest

from reachability_risk.feedback import (
    MarginFlowParameters,
    analyze_margin_flow_equilibria,
    solve_margin_flow_fixed_point,
)
from reachability_risk.types import LiquiditySpec


def _liquidity() -> LiquiditySpec:
    return LiquiditySpec(
        dollar_depth=np.array([100.0]),
        half_spread_bps=np.array([0.0]),
        impact_coefficient=np.array([0.02]),
        impact_exponent=1.5,
    )


def _parameters(flow: float, illiquidity: float) -> MarginFlowParameters:
    return MarginFlowParameters(
        base_margin_rates=np.array([0.8]),
        collateral_haircuts=np.array([0.5]),
        collateral_eligible=np.array([True]),
        volatility_sensitivity=0.5,
        illiquidity_sensitivity=illiquidity,
        flow_depth_sensitivity=flow,
        minimum_depth_fraction=0.1,
    )


def test_no_shortfall_selects_no_liquidation() -> None:
    result = solve_margin_flow_fixed_point(
        long_positions=np.array([10.0]),
        cash=20.0,
        collateral_call=0.0,
        liquidity=_liquidity(),
        parameters=_parameters(1.0, 1.0),
        volatility_stress=0.0,
    )
    assert result.converged
    assert result.cure_feasible
    assert result.liquidation_fraction < 1e-7


def test_feedback_requires_weakly_more_liquidation() -> None:
    calm = solve_margin_flow_fixed_point(
        long_positions=np.array([100.0]),
        cash=0.0,
        collateral_call=20.0,
        liquidity=_liquidity(),
        parameters=_parameters(0.0, 0.0),
        volatility_stress=0.2,
    )
    feedback = solve_margin_flow_fixed_point(
        long_positions=np.array([100.0]),
        cash=0.0,
        collateral_call=20.0,
        liquidity=_liquidity(),
        parameters=_parameters(0.8, 1.5),
        volatility_stress=0.2,
    )
    assert calm.converged and feedback.converged
    assert feedback.liquidation_fraction >= calm.liquidation_fraction
    assert feedback.margin_rates[0] >= calm.margin_rates[0]


def test_iteration_limit_is_reported_not_hidden() -> None:
    result = solve_margin_flow_fixed_point(
        long_positions=np.array([100.0]),
        cash=0.0,
        collateral_call=20.0,
        liquidity=_liquidity(),
        parameters=_parameters(0.8, 1.5),
        volatility_stress=0.2,
        max_iterations=1,
        damping=0.5,
    )
    assert not result.converged
    assert result.iterations == 1
    assert result.residual > 0.0


def test_interior_cure_is_found_when_full_liquidation_fails_from_impact() -> None:
    liquidity = LiquiditySpec(
        dollar_depth=np.array([100.0]),
        half_spread_bps=np.array([0.0]),
        impact_coefficient=np.array([1.0]),
        impact_exponent=2.0,
    )
    parameters = MarginFlowParameters(
        base_margin_rates=np.array([0.8]),
        collateral_haircuts=np.array([0.5]),
        collateral_eligible=np.array([True]),
        volatility_sensitivity=0.0,
        illiquidity_sensitivity=0.0,
        flow_depth_sensitivity=0.0,
    )
    result = solve_margin_flow_fixed_point(
        long_positions=np.array([100.0]),
        cash=0.0,
        collateral_call=5.0,
        liquidity=liquidity,
        parameters=parameters,
        volatility_stress=0.0,
    )

    assert result.converged
    assert result.cure_feasible
    assert 0.3 < result.liquidation_fraction < 0.8


def test_multistart_audit_exposes_multiple_feedback_equilibria() -> None:
    liquidity = LiquiditySpec(
        dollar_depth=np.array([5.4539135]),
        half_spread_bps=np.array([119.77664036]),
        impact_coefficient=np.array([0.01511283]),
        impact_exponent=1.4628045915,
    )
    parameters = MarginFlowParameters(
        base_margin_rates=np.array([0.13075474]),
        collateral_haircuts=np.array([0.16872837]),
        collateral_eligible=np.array([True]),
        volatility_sensitivity=1.0753551864,
        illiquidity_sensitivity=0.4401086524,
        flow_depth_sensitivity=0.4522169741,
        minimum_depth_fraction=0.0542049703,
    )

    analysis = analyze_margin_flow_equilibria(
        long_positions=np.array([919.51436817]),
        cash=24.5812547384,
        collateral_call=49.2716479866,
        liquidity=liquidity,
        parameters=parameters,
        volatility_stress=0.4871060062,
        initial_fractions=(0.0, 0.1, 0.5, 1.0),
        selection_convention="maximum_liquidation",
        damping=0.7,
    )

    assert analysis.multiple_equilibria
    assert len(analysis.equilibria) == 2
    assert analysis.basin_assignments[0] != analysis.basin_assignments[1]
    assert analysis.selected_equilibrium is not None
    selected = analysis.equilibria[analysis.selected_equilibrium]
    assert selected.liquidation_fraction == max(
        result.liquidation_fraction for result in analysis.equilibria
    )
    assert analysis.warning is not None


def test_feedback_cure_cannot_exceed_declared_execution_capacity() -> None:
    liquidity = LiquiditySpec(
        dollar_depth=np.array([100.0]),
        half_spread_bps=np.array([0.0]),
        impact_coefficient=np.array([0.0]),
        max_trade_dollars=np.array([10.0]),
    )
    result = solve_margin_flow_fixed_point(
        long_positions=np.array([100.0]),
        cash=0.0,
        collateral_call=50.0,
        liquidity=liquidity,
        parameters=_parameters(0.0, 0.0),
        volatility_stress=0.0,
    )

    assert result.liquidation_fraction == pytest.approx(0.1)
    assert not result.cure_feasible
    assert result.residual == pytest.approx(0.0)


def test_near_linear_impact_does_not_overflow_stationary_point_search() -> None:
    liquidity = LiquiditySpec(
        dollar_depth=np.array([42.14240825880661, 103.4168511881799]),
        half_spread_bps=np.array([44.70074465098168, 144.34350591364645]),
        impact_coefficient=np.array([0.7577723775416141, 1.2110462637457624]),
        impact_exponent=1.0008274533891042,
    )
    parameters = MarginFlowParameters(
        base_margin_rates=np.array([1.0678957267537312, 0.5641860069032172]),
        collateral_haircuts=np.array([0.6758011098605933, 0.0004321510951120766]),
        collateral_eligible=np.array([True, False]),
        volatility_sensitivity=0.0,
        illiquidity_sensitivity=0.0,
        flow_depth_sensitivity=0.0,
    )

    result = solve_margin_flow_fixed_point(
        long_positions=np.array([261.5012536368544, 94.50650956293043]),
        cash=-31.85605912846534,
        collateral_call=22.754323407069354,
        liquidity=liquidity,
        parameters=parameters,
        volatility_stress=0.0,
    )

    assert np.isfinite(result.liquidation_fraction)
    assert np.isfinite(result.residual)
