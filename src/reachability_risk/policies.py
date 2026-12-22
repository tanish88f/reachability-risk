"""Defence policies and policy-building utilities."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Hashable, Mapping, Protocol, Sequence

import numpy as np

from .model import EnforcedWealthModel
from .types import (
    DecisionContext,
    DefenseAction,
    MarketStep,
    PortfolioState,
)


class DefensePolicy(Protocol):
    """A non-anticipating policy.

    Policies receive the observable balance sheet and decision context, never
    the next realized return vector.
    """

    def select_action(
        self, state: PortfolioState, context: DecisionContext
    ) -> DefenseAction:
        """Select a defence action before the next return shock."""


@dataclass(frozen=True, slots=True)
class NoDefensePolicy:
    """Passive benchmark that never alters the enforced book."""

    label: str = "hold"

    def select_action(
        self, state: PortfolioState, context: DecisionContext
    ) -> DefenseAction:
        if state.n_assets != context.n_assets:
            raise ValueError("state and context dimensions must match")
        return DefenseAction.hold(state.n_assets, label=self.label)


@dataclass(frozen=True, slots=True)
class FixedFractionLiquidationPolicy:
    """Reduce every risky position by a fixed gross fraction each period."""

    fraction: float
    label: str = "fixed_fraction_liquidation"

    def __post_init__(self) -> None:
        fraction = float(self.fraction)
        if not np.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
            raise ValueError("fraction must lie in [0, 1]")
        object.__setattr__(self, "fraction", fraction)

    def select_action(
        self, state: PortfolioState, context: DecisionContext
    ) -> DefenseAction:
        if state.n_assets != context.n_assets:
            raise ValueError("state and context dimensions must match")
        return DefenseAction(
            trades=-self.fraction * state.positions,
            label=f"{self.label}:{self.fraction:g}",
        )


@dataclass(frozen=True, slots=True)
class ScheduledPolicy:
    """Use precommitted actions by decision time, holding otherwise."""

    schedule: Mapping[int, DefenseAction]

    def __post_init__(self) -> None:
        clean: dict[int, DefenseAction] = {}
        for time, action in self.schedule.items():
            if isinstance(time, bool) or int(time) != time or time < 0:
                raise ValueError("schedule times must be nonnegative integers")
            if not isinstance(action, DefenseAction):
                raise ValueError("every scheduled value must be a DefenseAction")
            clean[int(time)] = action
        object.__setattr__(self, "schedule", MappingProxyType(clean))

    def select_action(
        self, state: PortfolioState, context: DecisionContext
    ) -> DefenseAction:
        action = self.schedule.get(state.t)
        if action is None:
            return DefenseAction.hold(state.n_assets)
        if action.trades.size != state.n_assets or state.n_assets != context.n_assets:
            raise ValueError("scheduled action dimension does not match state")
        return action


def proportional_liquidation_actions(
    state: PortfolioState,
    fractions: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> tuple[DefenseAction, ...]:
    """Create a deterministic action grid that only reduces current exposure."""

    if not fractions:
        raise ValueError("fractions cannot be empty")
    actions: list[DefenseAction] = []
    seen: set[float] = set()
    for raw_fraction in fractions:
        fraction = float(raw_fraction)
        if not np.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
            raise ValueError("every liquidation fraction must lie in [0, 1]")
        if fraction in seen:
            continue
        seen.add(fraction)
        actions.append(
            DefenseAction(
                trades=-fraction * state.positions,
                label=f"liquidate:{fraction:g}",
            )
        )
    return tuple(actions)


@dataclass(frozen=True, slots=True)
class GreedyFeasibilityPolicy:
    """Choose the least costly one-step action that restores feasibility.

    This is deliberately *not* the optimal reachability policy.  It is a
    myopic control baseline for the kill test: if it or passive distance to the
    boundary performs as well as dynamic programming, the intertemporal control
    layer has not demonstrated incremental value.
    """

    model: EnforcedWealthModel
    liquidation_fractions: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)

    def __post_init__(self) -> None:
        fractions = tuple(float(x) for x in self.liquidation_fractions)
        if not fractions:
            raise ValueError("liquidation_fractions cannot be empty")
        if any(not np.isfinite(x) or not 0.0 <= x <= 1.0 for x in fractions):
            raise ValueError("liquidation fractions must lie in [0, 1]")
        object.__setattr__(self, "liquidation_fractions", tuple(sorted(set(fractions))))

    def select_action(
        self, state: PortfolioState, context: DecisionContext
    ) -> DefenseAction:
        if state.n_assets != context.n_assets:
            raise ValueError("state and context dimensions must match")
        actions = proportional_liquidation_actions(state, self.liquidation_fractions)
        zero_return_step = MarketStep(
            returns=np.zeros(state.n_assets, dtype=np.float64),
            context=context,
            next_regime=state.regime,
        )

        best_action = actions[0]
        best_score: tuple[float, ...] = (-np.inf,)
        evaluated = False
        for action in actions:
            if not context.liquidity.trade_is_feasible(action.trades):
                continue
            evaluated = True
            result = self.model.transition(state, action, zero_return_step)
            report = result.constraints
            cost = result.execution_cost
            if not self.model.report_is_failure(report):
                # Actions are ordered by liquidation fraction.  The first
                # feasible action is therefore the least-intervention candidate;
                # cost breaks any future custom-grid ties.
                return action
            # Never compare raw leverage, weight, and currency buffers: their
            # units are incommensurable.  Lexicographically prefer curing more
            # configured hard constraints, then lower execution cost.
            hard_violations = sum(
                violation in self.model.failure_constraints
                for violation in report.violations
            )
            score = (-float(hard_violations), -cost)
            if score > best_score:
                best_score = score
                best_action = action
        if not evaluated:
            raise ValueError("no candidate action fits declared execution capacity")
        return best_action


@dataclass(frozen=True, slots=True)
class StateFeedbackPolicy:
    """Adapter for state/time action tables produced by a discrete solver."""

    action_table: Mapping[tuple[int, Hashable], DefenseAction]
    state_key: Callable[[PortfolioState], Hashable]
    fallback: DefensePolicy = NoDefensePolicy()

    def __post_init__(self) -> None:
        clean: dict[tuple[int, Hashable], DefenseAction] = {}
        for key, action in self.action_table.items():
            if not isinstance(key, tuple) or len(key) != 2:
                raise ValueError("action-table keys must be (time, state_key) pairs")
            time, state_key = key
            if isinstance(time, bool) or not isinstance(time, int) or time < 0:
                raise ValueError("action-table times must be nonnegative integers")
            try:
                hash(state_key)
            except TypeError as exc:
                raise ValueError("action-table state keys must be hashable") from exc
            if not isinstance(action, DefenseAction):
                raise ValueError("every action-table value must be a DefenseAction")
            clean[(time, state_key)] = action
        object.__setattr__(self, "action_table", MappingProxyType(clean))

    def select_action(
        self, state: PortfolioState, context: DecisionContext
    ) -> DefenseAction:
        key = (state.t, self.state_key(state))
        action = self.action_table.get(key)
        if action is None:
            return self.fallback.select_action(state, context)
        if action.trades.size != state.n_assets:
            raise ValueError("action-table dimension does not match state")
        return action
