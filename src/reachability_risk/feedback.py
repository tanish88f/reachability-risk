"""Reduced-form margin/forced-flow/liquidity fixed-point diagnostics.

This module is not an equilibrium model.  It solves a declared response map:
forced liquidation consumes depth, reduced depth raises margins and execution
cost, and those changes alter the liquidation fraction needed to cure the
collateral call.  The result is useful only conditional on that map.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .types import LiquiditySpec


FloatVector = NDArray[np.float64]


def _vector(value: ArrayLike, name: str, size: int | None = None) -> FloatVector:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 1 or result.size == 0:
        raise ValueError(f"{name} must be a nonempty one-dimensional vector")
    if size is not None and result.size != size:
        raise ValueError(f"{name} has the wrong dimension")
    if np.any(~np.isfinite(result)):
        raise ValueError(f"{name} must be finite")
    return np.array(result, dtype=np.float64, copy=True)


@dataclass(frozen=True, slots=True)
class MarginFlowParameters:
    """Parameters of the explicitly reduced-form feedback map."""

    base_margin_rates: FloatVector
    collateral_haircuts: FloatVector
    collateral_eligible: NDArray[np.bool_]
    volatility_sensitivity: float = 1.0
    illiquidity_sensitivity: float = 0.5
    flow_depth_sensitivity: float = 1.0
    minimum_depth_fraction: float = 0.1

    def __post_init__(self) -> None:
        margin = _vector(self.base_margin_rates, "base_margin_rates")
        haircuts = _vector(self.collateral_haircuts, "collateral_haircuts", margin.size)
        eligible = np.asarray(self.collateral_eligible, dtype=np.bool_)
        if eligible.ndim != 1 or eligible.size != margin.size:
            raise ValueError("collateral_eligible has the wrong dimension")
        if np.any(margin < 0.0):
            raise ValueError("base_margin_rates must be nonnegative")
        if np.any((haircuts < 0.0) | (haircuts > 1.0)):
            raise ValueError("collateral_haircuts must lie in [0, 1]")
        for name in (
            "volatility_sensitivity",
            "illiquidity_sensitivity",
            "flow_depth_sensitivity",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
            object.__setattr__(self, name, value)
        floor = float(self.minimum_depth_fraction)
        if not np.isfinite(floor) or not 0.0 < floor <= 1.0:
            raise ValueError("minimum_depth_fraction must lie in (0, 1]")
        margin.setflags(write=False)
        haircuts.setflags(write=False)
        eligible = np.array(eligible, copy=True)
        eligible.setflags(write=False)
        object.__setattr__(self, "base_margin_rates", margin)
        object.__setattr__(self, "collateral_haircuts", haircuts)
        object.__setattr__(self, "collateral_eligible", eligible)
        object.__setattr__(self, "minimum_depth_fraction", floor)


@dataclass(frozen=True, slots=True)
class MarginFlowFixedPoint:
    liquidation_fraction: float
    required_margin: float
    available_collateral: float
    execution_cost: float
    depth: FloatVector
    margin_rates: FloatVector
    residual: float
    iterations: int
    converged: bool
    cure_feasible: bool
    initial_fraction: float
    response_target: float
    local_response_slope: float
    damped_local_slope: float
    locally_stable: bool


@dataclass(frozen=True, slots=True)
class MarginFlowEquilibriumAnalysis:
    """Multi-start audit of the reduced-form feedback response map.

    ``basin_assignments`` gives the equilibrium index reached from each entry
    of ``initial_fractions``; ``-1`` denotes non-convergence.  This is a
    numerical basin audit, not an equilibrium-existence or global-stability
    theorem.
    """

    equilibria: tuple[MarginFlowFixedPoint, ...]
    initial_fractions: tuple[float, ...]
    basin_assignments: tuple[int, ...]
    selection_convention: str
    selected_equilibrium: int | None
    warning: str | None

    @property
    def multiple_equilibria(self) -> bool:
        return len(self.equilibria) > 1


def solve_margin_flow_fixed_point(
    *,
    long_positions: ArrayLike,
    cash: float,
    collateral_call: float,
    liquidity: LiquiditySpec,
    parameters: MarginFlowParameters,
    volatility_stress: float,
    initial_fraction: float = 0.0,
    damping: float = 0.7,
    tolerance: float = 1e-8,
    max_iterations: int = 200,
) -> MarginFlowFixedPoint:
    """Solve the declared pro-rata liquidation response map.

    Only long, dollar-valued positions are accepted.  At each iteration the
    current forced-flow estimate determines stressed depth and margin rates.
    Holding those response variables fixed, the solver finds the global first
    cure of the piecewise convex collateral-gap function.  It does not assume
    that full liquidation must be feasible: nonlinear impact can make an
    interior sale feasible while a complete liquidation is not.  Damped
    iteration then searches for a self-consistent liquidation fraction.
    """

    position = _vector(long_positions, "long_positions")
    if np.any(position < 0.0):
        raise ValueError("long_positions cannot contain shorts")
    if position.size != liquidity.n_assets:
        raise ValueError("position and liquidity dimensions must match")
    if position.size != parameters.base_margin_rates.size:
        raise ValueError("position and feedback-parameter dimensions must match")
    cash = float(cash)
    call = float(collateral_call)
    volatility = float(volatility_stress)
    initial = float(initial_fraction)
    fraction = initial
    damping = float(damping)
    tolerance = float(tolerance)
    if not np.isfinite(cash):
        raise ValueError("cash must be finite")
    if not np.isfinite(call) or call < 0.0:
        raise ValueError("collateral_call must be finite and nonnegative")
    if not np.isfinite(volatility) or volatility < 0.0:
        raise ValueError("volatility_stress must be finite and nonnegative")
    if liquidity.max_trade_dollars is None:
        maximum_fraction = 1.0
    else:
        positive = position > 0.0
        maximum_fraction = (
            min(
                1.0,
                float(
                    np.min(liquidity.max_trade_dollars[positive] / position[positive])
                ),
            )
            if np.any(positive)
            else 1.0
        )
    if not np.isfinite(fraction) or not 0.0 <= fraction <= maximum_fraction:
        raise ValueError("initial_fraction must lie within declared execution capacity")
    if not np.isfinite(damping) or not 0.0 < damping <= 1.0:
        raise ValueError("damping must lie in (0, 1]")
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    if (
        isinstance(max_iterations, bool)
        or int(max_iterations) != max_iterations
        or max_iterations <= 0
    ):
        raise ValueError("max_iterations must be a positive integer")

    base_depth = liquidity.dollar_depth

    def response(current_fraction: float) -> tuple[FloatVector, FloatVector]:
        flow = current_fraction * position
        depletion = parameters.flow_depth_sensitivity * flow
        depth = np.maximum(
            parameters.minimum_depth_fraction * base_depth,
            base_depth - depletion,
        )
        illiquidity = base_depth / depth - 1.0
        rates = parameters.base_margin_rates * (
            1.0
            + parameters.volatility_sensitivity * volatility
            + parameters.illiquidity_sensitivity * illiquidity
        )
        return depth, rates

    def ledger(
        candidate_fraction: float,
        depth: FloatVector,
        rates: FloatVector,
    ) -> tuple[float, float, float, float]:
        trades = candidate_fraction * position
        stressed_liquidity = LiquiditySpec(
            dollar_depth=depth,
            half_spread_bps=liquidity.half_spread_bps,
            impact_coefficient=liquidity.impact_coefficient,
            impact_exponent=liquidity.impact_exponent,
            max_trade_dollars=liquidity.max_trade_dollars,
        )
        cost = stressed_liquidity.execution_cost(trades)
        remaining = (1.0 - candidate_fraction) * position
        cash_after = cash + float(np.sum(trades)) - cost
        eligible_value = np.where(
            parameters.collateral_eligible,
            remaining * (1.0 - parameters.collateral_haircuts),
            0.0,
        )
        available = max(cash_after, 0.0) + float(np.sum(eligible_value))
        required = float(np.dot(rates, remaining)) + call
        return required - available, required, available, cost

    def smallest_cure_fraction(
        depth: FloatVector, rates: FloatVector
    ) -> tuple[float, bool]:
        """Return the earliest cure for the exact one-dimensional ledger.

        With pro-rata liquidation, cost is ``S*f + I*f**gamma``.  The cash
        curve is concave, so its positive region has at most two boundaries;
        inside that region the collateral gap is convex, and outside it is
        linear.  Partitioning at the cash roots therefore makes the first
        feasible fraction globally identifiable without a monotonicity
        assumption on the full interval.
        """

        gamma = liquidity.impact_exponent
        spread = float(np.dot(position, liquidity.half_spread_bps / 10_000.0))
        impact = float(
            np.sum(
                liquidity.impact_coefficient
                * position
                * np.power(position / depth, gamma - 1.0)
            )
        )
        gross = float(np.sum(position))
        eligible = float(
            np.sum(
                np.where(
                    parameters.collateral_eligible,
                    position * (1.0 - parameters.collateral_haircuts),
                    0.0,
                )
            )
        )
        margin = float(np.dot(rates, position))
        margin_less_eligible = margin - eligible
        linear_cash_release = gross - spread

        def cash_curve(candidate: float) -> float:
            return cash + linear_cash_release * candidate - impact * candidate**gamma

        def gap(candidate: float) -> float:
            return (
                margin_less_eligible * (1.0 - candidate)
                + call
                - max(cash_curve(candidate), 0.0)
            )

        def bisect_root(function, low: float, high: float) -> float:
            low_value = function(low)
            high_value = function(high)
            if abs(low_value) <= tolerance:
                return low
            if abs(high_value) <= tolerance:
                return high
            if low_value * high_value > 0.0:
                raise RuntimeError("root interval does not bracket a sign change")
            for _ in range(100):
                midpoint = 0.5 * (low + high)
                value = function(midpoint)
                if abs(value) <= tolerance:
                    return midpoint
                if low_value * value <= 0.0:
                    high = midpoint
                    high_value = value
                else:
                    low = midpoint
                    low_value = value
            return 0.5 * (low + high)

        if gap(0.0) <= tolerance:
            return 0.0, True

        # Locate every cash-curve root by splitting at its unique interior
        # maximum (when one exists).  Each resulting interval is monotone.
        if gamma > 1.0 and impact > 0.0 and linear_cash_release > 0.0:
            derivative_at_upper = linear_cash_release - impact * gamma * (
                maximum_fraction ** (gamma - 1.0)
            )
            if derivative_at_upper >= 0.0:
                peak = maximum_fraction
            else:
                log_peak = np.log(linear_cash_release / (impact * gamma)) / (
                    gamma - 1.0
                )
                peak = float(np.exp(log_peak))
        elif gamma == 1.0:
            peak = maximum_fraction if linear_cash_release - impact >= 0.0 else 0.0
        else:
            peak = maximum_fraction if linear_cash_release >= 0.0 else 0.0

        monotone_points = sorted({0.0, peak, maximum_fraction})
        cash_roots: list[float] = []
        for left, right in zip(monotone_points[:-1], monotone_points[1:]):
            left_value = cash_curve(left)
            right_value = cash_curve(right)
            if abs(left_value) <= tolerance:
                cash_roots.append(left)
            if left_value * right_value < 0.0:
                cash_roots.append(bisect_root(cash_curve, left, right))
            if abs(right_value) <= tolerance:
                cash_roots.append(right)

        partitions = sorted({0.0, maximum_fraction, *cash_roots})
        for left, right in zip(partitions[:-1], partitions[1:]):
            left_gap = gap(left)
            if left_gap <= tolerance:
                return left, True
            midpoint = 0.5 * (left + right)
            cash_active = cash_curve(midpoint) > 0.0

            if not cash_active:
                # Gap is linear on this interval.
                if gap(right) <= tolerance:
                    return bisect_root(gap, left, right), True
                continue

            # In the positive-cash region the gap is convex.  Find its unique
            # stationary point, clipped to this interval.
            if gamma > 1.0 and impact > 0.0:
                numerator = margin_less_eligible + linear_cash_release
                derivative_left = (
                    -margin_less_eligible
                    - linear_cash_release
                    + impact * gamma * left ** (gamma - 1.0)
                )
                derivative_right = (
                    -margin_less_eligible
                    - linear_cash_release
                    + impact * gamma * right ** (gamma - 1.0)
                )
                if derivative_left >= 0.0:
                    minimum = left
                elif derivative_right <= 0.0:
                    minimum = right
                else:
                    # Only evaluate the power when endpoint derivatives prove
                    # the stationary point lies inside [left, right].  This
                    # avoids overflow for gamma close to one when the formal
                    # unconstrained root is astronomically outside the domain.
                    log_stationary = np.log(numerator / (impact * gamma)) / (
                        gamma - 1.0
                    )
                    stationary = float(np.exp(log_stationary))
                    minimum = float(np.clip(stationary, left, right))
            else:
                slope = -margin_less_eligible - linear_cash_release + impact
                minimum = left if slope >= 0.0 else right

            minimum_gap = gap(minimum)
            if minimum_gap <= tolerance and minimum > left:
                return bisect_root(gap, left, minimum), True

        if gap(maximum_fraction) <= tolerance:
            return maximum_fraction, True
        return maximum_fraction, False

    converged = False
    cure_feasible = True
    residual = np.inf
    iterations = 0
    target = fraction

    for iterations in range(1, int(max_iterations) + 1):
        depth, rates = response(fraction)
        target, cure_feasible = smallest_cure_fraction(depth, rates)
        residual = abs(target - fraction)
        if residual <= tolerance:
            # Snap to the response target, then verify the ledger under the
            # *new* response state.  A tiny fraction residual can still imply a
            # material collateral gap when feedback is steep.
            fraction = target
            check_depth, check_rates = response(fraction)
            check_target, check_feasible = smallest_cure_fraction(
                check_depth, check_rates
            )
            check_gap, _, _, _ = ledger(fraction, check_depth, check_rates)
            residual = abs(check_target - fraction)
            if (
                residual <= tolerance
                and check_feasible
                and check_gap <= max(tolerance, 1e-10)
            ):
                converged = True
                cure_feasible = True
                break
            continue
        fraction = (1.0 - damping) * fraction + damping * target

    final_depth, final_rates = response(fraction)
    final_target, final_target_feasible = smallest_cure_fraction(
        final_depth, final_rates
    )
    residual = abs(final_target - fraction)
    converged = residual <= tolerance
    final_gap, required, available, cost = ledger(fraction, final_depth, final_rates)
    cure_feasible = (
        cure_feasible and final_target_feasible and final_gap <= max(tolerance, 1e-10)
    )

    # Numerical derivative of the *undamped* response map.  The actual local
    # iteration derivative is (1-damping) + damping*slope.  Report it instead
    # of silently assuming the discovered fixed point is locally stable.
    radius = min(
        1e-5,
        max(
            1e-7,
            0.25 * max(fraction, maximum_fraction - fraction) * 1e-4,
        ),
    )
    low = max(0.0, fraction - radius)
    high = min(maximum_fraction, fraction + radius)
    if high > low:
        low_depth, low_rates = response(low)
        high_depth, high_rates = response(high)
        low_target, _ = smallest_cure_fraction(low_depth, low_rates)
        high_target, _ = smallest_cure_fraction(high_depth, high_rates)
        local_slope = (high_target - low_target) / (high - low)
    else:  # pragma: no cover - the domain always has a one-sided interval
        local_slope = np.nan
    damped_slope = (1.0 - damping) + damping * local_slope
    locally_stable = bool(np.isfinite(damped_slope) and abs(damped_slope) < 1.0)
    final_depth = np.array(final_depth, copy=True)
    final_rates = np.array(final_rates, copy=True)
    final_depth.setflags(write=False)
    final_rates.setflags(write=False)
    return MarginFlowFixedPoint(
        liquidation_fraction=float(fraction),
        required_margin=required,
        available_collateral=available,
        execution_cost=cost,
        depth=final_depth,
        margin_rates=final_rates,
        residual=float(residual),
        iterations=iterations,
        converged=converged,
        cure_feasible=cure_feasible,
        initial_fraction=initial,
        response_target=float(final_target),
        local_response_slope=float(local_slope),
        damped_local_slope=float(damped_slope),
        locally_stable=locally_stable,
    )


def analyze_margin_flow_equilibria(
    *,
    long_positions: ArrayLike,
    cash: float,
    collateral_call: float,
    liquidity: LiquiditySpec,
    parameters: MarginFlowParameters,
    volatility_stress: float,
    initial_fractions: ArrayLike | None = None,
    selection_convention: str = "maximum_liquidation",
    equilibrium_tolerance: float = 1e-6,
    damping: float = 0.7,
    tolerance: float = 1e-8,
    max_iterations: int = 200,
) -> MarginFlowEquilibriumAnalysis:
    """Sweep initial conditions, deduplicate equilibria, and disclose selection.

    Accepted conventions are ``maximum_liquidation``,
    ``minimum_liquidation``, and ``largest_observed_basin``.  The selected
    result is a declared reporting convention; it is not asserted to be a
    market equilibrium-selection law.
    """

    position = _vector(long_positions, "long_positions")
    if liquidity.max_trade_dollars is None:
        maximum_fraction = 1.0
    else:
        positive = position > 0.0
        maximum_fraction = (
            min(
                1.0,
                float(
                    np.min(liquidity.max_trade_dollars[positive] / position[positive])
                ),
            )
            if np.any(positive)
            else 1.0
        )
    if initial_fractions is None:
        starts_array = np.linspace(0.0, maximum_fraction, 21)
    else:
        starts_array = _vector(initial_fractions, "initial_fractions")
    if np.any((starts_array < 0.0) | (starts_array > maximum_fraction)):
        raise ValueError(
            "initial_fractions must lie within declared execution capacity"
        )
    starts = tuple(float(x) for x in starts_array)
    if selection_convention not in {
        "maximum_liquidation",
        "minimum_liquidation",
        "largest_observed_basin",
    }:
        raise ValueError("unknown equilibrium selection convention")
    equilibrium_tolerance = float(equilibrium_tolerance)
    if not np.isfinite(equilibrium_tolerance) or equilibrium_tolerance <= 0.0:
        raise ValueError("equilibrium_tolerance must be finite and positive")

    raw_results = [
        solve_margin_flow_fixed_point(
            long_positions=long_positions,
            cash=cash,
            collateral_call=collateral_call,
            liquidity=liquidity,
            parameters=parameters,
            volatility_stress=volatility_stress,
            initial_fraction=start,
            damping=damping,
            tolerance=tolerance,
            max_iterations=max_iterations,
        )
        for start in starts
    ]

    equilibria: list[MarginFlowFixedPoint] = []
    assignments: list[int] = []
    for result in raw_results:
        if not result.converged:
            assignments.append(-1)
            continue
        match = next(
            (
                index
                for index, equilibrium in enumerate(equilibria)
                if abs(equilibrium.liquidation_fraction - result.liquidation_fraction)
                <= equilibrium_tolerance
                and equilibrium.cure_feasible == result.cure_feasible
            ),
            None,
        )
        if match is None:
            equilibria.append(result)
            match = len(equilibria) - 1
        assignments.append(match)

    selected: int | None = None
    if equilibria:
        if selection_convention == "maximum_liquidation":
            selected = max(
                range(len(equilibria)),
                key=lambda index: equilibria[index].liquidation_fraction,
            )
        elif selection_convention == "minimum_liquidation":
            selected = min(
                range(len(equilibria)),
                key=lambda index: equilibria[index].liquidation_fraction,
            )
        else:
            counts = [assignments.count(index) for index in range(len(equilibria))]
            selected = int(np.argmax(np.asarray(counts)))

    if len(equilibria) > 1:
        warning = (
            "multiple attracting fixed points were found; the reported selection "
            "is convention-dependent and must be stressed"
        )
    elif any(index < 0 for index in assignments):
        warning = "at least one initialization failed to converge"
    else:
        warning = None

    return MarginFlowEquilibriumAnalysis(
        equilibria=tuple(equilibria),
        initial_fractions=starts,
        basin_assignments=tuple(assignments),
        selection_convention=selection_convention,
        selected_equilibrium=selected,
        warning=warning,
    )
