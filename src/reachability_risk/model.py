"""Balance-sheet mechanics for shadow and enforced wealth."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .types import (
    ConstraintReport,
    ConstraintSet,
    DefenseAction,
    MarketStep,
    PortfolioState,
    TransitionResult,
)


CONSTRAINT_NAMES = frozenset(
    {
        "survival",
        "margin",
        "funding",
        "collateral",
        "redemption",
        "leverage",
        "mandate_lower",
        "mandate_upper",
        "cash",
    }
)


@dataclass(frozen=True, slots=True)
class EnforcedWealthModel:
    """A transparent transition kernel for institutional survival risk.

    Timeline for each transition:

    1. the defence policy trades using the observable liquidity surface;
    2. spread and nonlinear temporary-impact costs leave cash;
    3. risky positions realize the market return;
    4. positive cash earns ``cash_rate`` and negative cash pays
       ``funding_rate``;
    5. scheduled redemptions leave enforced cash; and
    6. survival, margin, funding, collateral, leverage, mandate, and cash
       constraints are tested.

    Shadow wealth realizes the separately declared reference returns, cash
    accrual, and external drains on the original unconstrained book, but it
    never executes defence trades or pays their execution costs. When reference
    fields are omitted, equality with the enforced tape is an explicit
    action-independence assumption.
    A breached enforced state is absorbing for reachability purposes.
    """

    survival_wealth: float
    failure_constraints: frozenset[str] = CONSTRAINT_NAMES
    numerical_tolerance: float = 1e-10

    def __post_init__(self) -> None:
        floor = float(self.survival_wealth)
        tolerance = float(self.numerical_tolerance)
        if not np.isfinite(floor):
            raise ValueError("survival_wealth must be finite")
        if not np.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("numerical_tolerance must be finite and nonnegative")
        failure_constraints = frozenset(self.failure_constraints)
        unknown = failure_constraints - CONSTRAINT_NAMES
        if unknown:
            raise ValueError(f"unknown failure constraints: {sorted(unknown)}")
        if "survival" not in failure_constraints:
            raise ValueError("survival must remain a hard failure constraint")
        object.__setattr__(self, "survival_wealth", floor)
        object.__setattr__(self, "numerical_tolerance", tolerance)
        object.__setattr__(self, "failure_constraints", failure_constraints)

    def report_is_failure(
        self,
        report: ConstraintReport,
        *,
        excluded: frozenset[str] = frozenset(),
    ) -> bool:
        """Return whether a report hits the configured institution failure set."""

        return any(
            violation in self.failure_constraints and violation not in excluded
            for violation in report.violations
        )

    def evaluate_constraints(
        self,
        state: PortfolioState,
        constraints: ConstraintSet,
        *,
        cash_before_redemption: float | None = None,
    ) -> ConstraintReport:
        """Evaluate every enforced constraint as a signed feasibility buffer.

        ``cash_before_redemption`` should be provided by a transition so the
        redemption buffer is measured before the obligation is paid.  For a
        static what-if call it defaults to current cash.
        """

        if state.n_assets != constraints.n_assets:
            raise ValueError("state and constraint dimensions must match")

        positions = state.positions
        cash = state.cash
        wealth = state.enforced_wealth

        margin_required = float(np.dot(constraints.margin_rates, np.abs(positions)))
        eligible_long = np.where(
            constraints.collateral_eligible,
            np.maximum(positions, 0.0) * (1.0 - constraints.collateral_haircuts),
            0.0,
        )
        available_collateral = float(max(cash, 0.0) + np.sum(eligible_long))

        survival_buffer = wealth - self.survival_wealth
        # Equity must be able to absorb the maintenance-margin requirement.
        margin_buffer = wealth - margin_required
        funding_buffer = cash + constraints.funding_limit
        collateral_buffer = (
            available_collateral - margin_required - constraints.collateral_call
        )

        redemption_cash = (
            cash if cash_before_redemption is None else float(cash_before_redemption)
        )
        if not np.isfinite(redemption_cash):
            raise ValueError("cash_before_redemption must be finite")
        # This compact kernel requires scheduled redemptions to be settled from
        # positive cash.  General negative-cash funding is not silently treated
        # as a legally drawable payment facility.  Explicit committed-line
        # draws require an augmented debt/funding state and action.
        redemption_buffer = max(redemption_cash, 0.0) - constraints.redemption_due

        leverage = state.leverage
        leverage_buffer = (
            np.inf
            if np.isposinf(constraints.max_leverage)
            else constraints.max_leverage - leverage
        )

        if wealth > self.numerical_tolerance:
            weights = positions / wealth
            lower_buffers = weights - constraints.mandate_min_weights
            upper_buffers = constraints.mandate_max_weights - weights
            mandate_lower_buffer = float(np.min(lower_buffers))
            mandate_upper_buffer = float(np.min(upper_buffers))
        else:
            # With nonpositive equity, finite portfolio-weight mandates have no
            # coherent denominator.  Treat them as breached; fully unbounded
            # mandates remain nonbinding.
            mandate_lower_buffer = (
                np.inf
                if np.all(np.isneginf(constraints.mandate_min_weights))
                else -np.inf
            )
            mandate_upper_buffer = (
                np.inf
                if np.all(np.isposinf(constraints.mandate_max_weights))
                else -np.inf
            )

        cash_buffer = cash - constraints.minimum_cash

        tol = self.numerical_tolerance
        violations: list[str] = []
        # Survival is a hitting event at equality.  Institutional limits allow
        # equality and breach only once their signed buffer is negative.
        if survival_buffer <= tol:
            violations.append("survival")
        for name, buffer in (
            ("margin", margin_buffer),
            ("funding", funding_buffer),
            ("collateral", collateral_buffer),
            ("redemption", redemption_buffer),
            ("leverage", leverage_buffer),
            ("mandate_lower", mandate_lower_buffer),
            ("mandate_upper", mandate_upper_buffer),
            ("cash", cash_buffer),
        ):
            if buffer < -tol:
                violations.append(name)

        return ConstraintReport(
            survival_buffer=float(survival_buffer),
            margin_buffer=float(margin_buffer),
            funding_buffer=float(funding_buffer),
            collateral_buffer=float(collateral_buffer),
            redemption_buffer=float(redemption_buffer),
            leverage_buffer=float(leverage_buffer),
            mandate_lower_buffer=float(mandate_lower_buffer),
            mandate_upper_buffer=float(mandate_upper_buffer),
            cash_buffer=float(cash_buffer),
            margin_required=margin_required,
            available_collateral=available_collateral,
            violations=tuple(violations),
        )

    def transition(
        self,
        state: PortfolioState,
        action: DefenseAction,
        step: MarketStep,
    ) -> TransitionResult:
        """Advance shadow and enforced wealth by one auditable transition."""

        if state.n_assets != action.trades.size:
            raise ValueError("state and action dimensions must match")
        if state.n_assets != step.context.n_assets:
            raise ValueError("state and market-step dimensions must match")

        if state.ruined:
            # Reachability is a first-hitting problem.  Enforced wealth remains
            # absorbing, but the coupled shadow comparator continues through
            # the exogenous tape so an early enforced failure cannot freeze its
            # later counterfactual path.
            shadow_growth = 1.0 + step.shadow_returns
            shadow_positions = state.shadow_positions * shadow_growth
            shadow_rate = (
                step.shadow_cash_rate
                if state.shadow_cash >= 0.0
                else step.shadow_funding_rate
            )
            shadow_cash = state.shadow_cash * (1.0 + shadow_rate)
            shadow_cash -= step.shadow_redemption_due
            absorbing = PortfolioState(
                t=state.t + 1,
                positions=state.positions,
                cash=state.cash,
                shadow_positions=shadow_positions,
                shadow_cash=shadow_cash,
                regime=step.next_regime,
                ruined=True,
                cumulative_execution_cost=state.cumulative_execution_cost,
                cumulative_redemptions=state.cumulative_redemptions,
            )
            report = self.evaluate_constraints(
                absorbing, step.enforcement_context.constraints
            )
            return TransitionResult(
                state=absorbing,
                constraints=report,
                action=DefenseAction.hold(state.n_assets, label="absorbing"),
                execution_cost=0.0,
                shadow_ruined=absorbing.shadow_wealth <= self.survival_wealth,
                newly_ruined=False,
            )

        # Public transition calls must honor hitting semantics even when they
        # bypass ``evaluate_policy``.  A state already outside the current
        # hard safe set has failed before any cure action can be executed.
        current_report = self.evaluate_constraints(state, step.context.constraints)
        if self.report_is_failure(current_report, excluded=frozenset({"redemption"})):
            shadow_growth = 1.0 + step.shadow_returns
            failed_shadow_positions = state.shadow_positions * shadow_growth
            failed_shadow_rate = (
                step.shadow_cash_rate
                if state.shadow_cash >= 0.0
                else step.shadow_funding_rate
            )
            failed_shadow_cash = state.shadow_cash * (1.0 + failed_shadow_rate)
            failed_shadow_cash -= step.shadow_redemption_due
            failed_state = PortfolioState(
                t=state.t + 1,
                positions=state.positions,
                cash=state.cash,
                shadow_positions=failed_shadow_positions,
                shadow_cash=failed_shadow_cash,
                regime=step.next_regime,
                ruined=True,
                cumulative_execution_cost=state.cumulative_execution_cost,
                cumulative_redemptions=state.cumulative_redemptions,
            )
            return TransitionResult(
                state=failed_state,
                constraints=current_report,
                action=DefenseAction.hold(
                    state.n_assets, label="current_failure_no_action"
                ),
                execution_cost=0.0,
                shadow_ruined=(failed_state.shadow_wealth <= self.survival_wealth),
                newly_ruined=True,
            )

        cost = step.context.liquidity.execution_cost(action.trades)
        if not np.isfinite(cost):
            raise OverflowError("execution cost overflowed; rescale the model")

        post_trade_positions = state.positions + action.trades
        post_trade_cash = state.cash - float(np.sum(action.trades)) - cost

        # An action must be admissible when it is executed; a favorable future
        # return cannot retroactively cure a leverage, margin, collateral,
        # mandate, cash, or payment-liquidity breach created by the trade.
        post_trade_state = PortfolioState(
            t=state.t,
            positions=post_trade_positions,
            cash=post_trade_cash,
            shadow_positions=state.shadow_positions,
            shadow_cash=state.shadow_cash,
            regime=state.regime,
            ruined=False,
            cumulative_execution_cost=state.cumulative_execution_cost + cost,
            cumulative_redemptions=state.cumulative_redemptions,
        )
        post_trade_report = self.evaluate_constraints(
            post_trade_state,
            step.context.constraints,
            cash_before_redemption=post_trade_cash,
        )
        # ``redemption_due`` is settled after cash accrual in this transition,
        # so it cannot invalidate an otherwise admissible action before that
        # accrual.  It is tested in the final enforcement report below.
        post_trade_report = replace(
            post_trade_report,
            violations=tuple(
                violation
                for violation in post_trade_report.violations
                if violation != "redemption"
            ),
        )
        inadmissible = self.report_is_failure(
            post_trade_report, excluded=frozenset({"redemption"})
        )
        if inadmissible:
            shadow_growth = 1.0 + step.shadow_returns
            failed_shadow_positions = state.shadow_positions * shadow_growth
            failed_shadow_rate = (
                step.shadow_cash_rate
                if state.shadow_cash >= 0.0
                else step.shadow_funding_rate
            )
            failed_shadow_cash = state.shadow_cash * (1.0 + failed_shadow_rate)
            failed_shadow_cash -= step.shadow_redemption_due
            failed_state = PortfolioState(
                t=state.t + 1,
                positions=post_trade_positions,
                cash=post_trade_cash,
                shadow_positions=failed_shadow_positions,
                shadow_cash=failed_shadow_cash,
                regime=step.next_regime,
                ruined=True,
                cumulative_execution_cost=state.cumulative_execution_cost + cost,
                cumulative_redemptions=state.cumulative_redemptions,
            )
            return TransitionResult(
                state=failed_state,
                constraints=post_trade_report,
                action=action,
                execution_cost=cost,
                shadow_ruined=failed_state.shadow_wealth <= self.survival_wealth,
                newly_ruined=True,
            )

        growth = 1.0 + step.returns
        post_return_positions = post_trade_positions * growth
        shadow_positions = state.shadow_positions * (1.0 + step.shadow_returns)

        cash_rate = (
            step.context.cash_rate
            if post_trade_cash >= 0.0
            else step.context.funding_rate
        )
        cash_before_redemption = post_trade_cash * (1.0 + cash_rate)
        shadow_rate = (
            step.shadow_cash_rate
            if state.shadow_cash >= 0.0
            else step.shadow_funding_rate
        )
        shadow_cash_before_redemption = state.shadow_cash * (1.0 + shadow_rate)

        final_context = step.enforcement_context
        redemption = final_context.constraints.redemption_due
        final_cash = cash_before_redemption - redemption
        # The external drain is common to the counterfactual and enforced
        # ledgers.  Only forced actions and their costs are suppressed in the
        # shadow comparator, so the two ledgers differ only by what acting does.
        shadow_cash = shadow_cash_before_redemption - step.shadow_redemption_due
        candidate = PortfolioState(
            t=state.t + 1,
            positions=post_return_positions,
            cash=final_cash,
            shadow_positions=shadow_positions,
            shadow_cash=shadow_cash,
            regime=step.next_regime,
            ruined=False,
            cumulative_execution_cost=state.cumulative_execution_cost + cost,
            cumulative_redemptions=state.cumulative_redemptions + redemption,
        )

        report = self.evaluate_constraints(
            candidate,
            final_context.constraints,
            cash_before_redemption=cash_before_redemption,
        )
        ruin_triggered = self.report_is_failure(report)
        final_state = PortfolioState(
            t=candidate.t,
            positions=candidate.positions,
            cash=candidate.cash,
            shadow_positions=candidate.shadow_positions,
            shadow_cash=candidate.shadow_cash,
            regime=candidate.regime,
            ruined=ruin_triggered,
            cumulative_execution_cost=candidate.cumulative_execution_cost,
            cumulative_redemptions=candidate.cumulative_redemptions,
        )
        return TransitionResult(
            state=final_state,
            constraints=report,
            action=action,
            execution_cost=cost,
            shadow_ruined=final_state.shadow_wealth <= self.survival_wealth,
            newly_ruined=ruin_triggered,
        )
