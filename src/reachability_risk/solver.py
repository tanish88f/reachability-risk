"""Exact discrete reachability control and Monte Carlo policy evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Generic, Hashable, Mapping, Protocol, Sequence, TypeVar

import numpy as np

from .metrics import estimate_ruin_probability
from .model import EnforcedWealthModel
from .policies import DefensePolicy
from .types import (
    DecisionContext,
    DefenseAction,
    MarketOutcome,
    MarketStep,
    PolicyEvaluation,
    PortfolioState,
)


StateT = TypeVar("StateT", bound=Hashable)
ActionT = TypeVar("ActionT")


ActionFunction = Callable[[int, StateT], Sequence[ActionT]]
TransitionFunction = Callable[[int, StateT, ActionT], Mapping[StateT, float]]
RuinFunction = Callable[[StateT], bool]
TimeRuinFunction = Callable[[int, StateT], bool]


@dataclass(frozen=True, slots=True)
class FiniteStateReachabilityProblem(Generic[StateT, ActionT]):
    """Finite-horizon controlled Markov reachability problem.

    ``transition`` must return an exact probability mass function over the
    supplied finite state set.  The objective is the probability of hitting any
    state for which ``is_ruined`` is true by (and including) ``horizon``.
    """

    horizon: int
    states: tuple[StateT, ...]
    actions: ActionFunction[StateT, ActionT]
    transition: TransitionFunction[StateT, ActionT]
    is_ruined: RuinFunction[StateT]
    probability_tolerance: float = 1e-10
    is_ruined_at: TimeRuinFunction[StateT] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.horizon, bool) or int(self.horizon) != self.horizon:
            raise ValueError("horizon must be an integer")
        if self.horizon < 0:
            raise ValueError("horizon must be nonnegative")
        states = tuple(self.states)
        if not states:
            raise ValueError("states cannot be empty")
        try:
            unique = set(states)
        except TypeError as exc:
            raise ValueError("every discrete state must be hashable") from exc
        if len(unique) != len(states):
            raise ValueError("states must be unique")
        tolerance = float(self.probability_tolerance)
        if not np.isfinite(tolerance) or not 0.0 <= tolerance <= 1e-6:
            raise ValueError(
                "probability_tolerance must be finite and lie in [0, 1e-6]"
            )
        object.__setattr__(self, "horizon", int(self.horizon))
        object.__setattr__(self, "states", states)
        object.__setattr__(self, "probability_tolerance", tolerance)

    def ruined(self, time: int, state: StateT) -> bool:
        """Evaluate the failure set, optionally allowing it to vary by time."""

        if self.is_ruined_at is not None:
            return bool(self.is_ruined_at(time, state))
        return bool(self.is_ruined(state))


@dataclass(frozen=True, slots=True)
class DPSolution(Generic[StateT, ActionT]):
    """Bellman values and an optimal Markov policy."""

    horizon: int
    values: tuple[Mapping[StateT, float], ...]
    policy: Mapping[tuple[int, StateT], ActionT]
    action_values: Mapping[tuple[int, StateT], tuple[float, ...]]

    def ruin_probability(self, initial_state: StateT, time: int = 0) -> float:
        if not 0 <= time <= self.horizon:
            raise ValueError("time must lie in [0, horizon]")
        try:
            return float(self.values[time][initial_state])
        except KeyError as exc:
            raise KeyError("initial_state is not in the solved state space") from exc

    def action(self, state: StateT, time: int = 0) -> ActionT:
        if not 0 <= time < self.horizon:
            raise ValueError("an action exists only before the horizon")
        try:
            return self.policy[(time, state)]
        except KeyError as exc:
            raise KeyError(
                "no action is defined for this state (it may be ruined)"
            ) from exc


def solve_finite_horizon_reachability(
    problem: FiniteStateReachabilityProblem[StateT, ActionT],
) -> DPSolution[StateT, ActionT]:
    """Solve minimum ruin probability exactly by backward induction.

    Exactness here means no sampling or approximate value iteration: for the
    caller's discretized state/action/transition model, every Bellman
    expectation is evaluated from its complete probability mass function.
    Ties preserve the caller's action ordering for deterministic output.
    """

    state_set = set(problem.states)
    value_tables: list[dict[StateT, float]] = [{} for _ in range(problem.horizon + 1)]
    value_tables[problem.horizon] = {
        state: float(problem.ruined(problem.horizon, state)) for state in problem.states
    }
    policy: dict[tuple[int, StateT], ActionT] = {}
    action_values: dict[tuple[int, StateT], tuple[float, ...]] = {}

    for time in range(problem.horizon - 1, -1, -1):
        next_values = value_tables[time + 1]
        current_values = value_tables[time]
        for state in problem.states:
            if problem.ruined(time, state):
                current_values[state] = 1.0
                continue

            actions = tuple(problem.actions(time, state))
            if not actions:
                raise ValueError(
                    f"non-ruined state {state!r} has no actions at time {time}"
                )
            q_values: list[float] = []
            for action in actions:
                distribution = dict(problem.transition(time, state, action))
                if not distribution:
                    raise ValueError("transition distribution cannot be empty")
                total_probability = 0.0
                expectation = 0.0
                for next_state, raw_probability in distribution.items():
                    if next_state not in state_set:
                        raise ValueError(
                            f"transition produced unknown state {next_state!r}"
                        )
                    probability = float(raw_probability)
                    if not np.isfinite(probability) or probability < 0.0:
                        raise ValueError(
                            "transition probabilities must be finite and nonnegative"
                        )
                    total_probability += probability
                    expectation += probability * next_values[next_state]
                if abs(total_probability - 1.0) > problem.probability_tolerance:
                    raise ValueError(
                        "transition probabilities must sum to one; "
                        f"got {total_probability:.16g}"
                    )
                expectation /= total_probability
                # Protect against tiny floating-point excursions while preserving
                # validation of materially invalid transition kernels.
                q_values.append(float(np.clip(expectation, 0.0, 1.0)))

            best_index = int(np.argmin(np.asarray(q_values)))
            best_value = q_values[best_index]
            current_values[state] = best_value
            policy[(time, state)] = actions[best_index]
            action_values[(time, state)] = tuple(q_values)

    frozen_values = tuple(MappingProxyType(dict(table)) for table in value_tables)
    return DPSolution(
        horizon=problem.horizon,
        values=frozen_values,
        policy=MappingProxyType(policy),
        action_values=MappingProxyType(action_values),
    )


class ScenarioEnvironment(Protocol):
    """Two-stage environment that separates observation from hidden outcome."""

    def observe(self, time: int, state: PortfolioState) -> DecisionContext:
        """Return information available before the defense action."""

    def sample(
        self,
        rng: np.random.Generator,
        time: int,
        state: PortfolioState,
        action: DefenseAction,
    ) -> MarketOutcome:
        """Sample the hidden outcome after observing the selected action."""


@dataclass(frozen=True, slots=True)
class IIDScenarioEnvironment:
    """Static observed context with IID hidden outcomes.

    The same random draw index is used under paired policies, giving common
    exogenous innovations.  The IID implementation ignores ``action``; custom
    environments may map a common innovation through action-dependent impact.
    """

    current_context: DecisionContext
    outcomes: tuple[MarketOutcome, ...]
    probabilities: tuple[float, ...]

    def __post_init__(self) -> None:
        outcomes = tuple(self.outcomes)
        probabilities = np.asarray(self.probabilities, dtype=np.float64)
        if (
            not outcomes
            or probabilities.ndim != 1
            or probabilities.size != len(outcomes)
        ):
            raise ValueError(
                "outcomes and probabilities must be nonempty and equally sized"
            )
        if np.any(~np.isfinite(probabilities)) or np.any(probabilities < 0.0):
            raise ValueError("probabilities must be finite and nonnegative")
        total = float(np.sum(probabilities))
        if not np.isclose(total, 1.0, atol=1e-12, rtol=0.0):
            raise ValueError("probabilities must sum to one")
        if any(
            outcome.returns.size != self.current_context.n_assets
            for outcome in outcomes
        ):
            raise ValueError("all outcome and context dimensions must match")
        clean = tuple(float(x) for x in probabilities)
        object.__setattr__(self, "outcomes", outcomes)
        object.__setattr__(self, "probabilities", clean)

    def observe(self, time: int, state: PortfolioState) -> DecisionContext:
        del time
        if state.n_assets != self.current_context.n_assets:
            raise ValueError("state and context dimensions must match")
        return self.current_context

    def sample(
        self,
        rng: np.random.Generator,
        time: int,
        state: PortfolioState,
        action: DefenseAction,
    ) -> MarketOutcome:
        del time, action
        if state.n_assets != self.current_context.n_assets:
            raise ValueError("state and outcome dimensions must match")
        index = int(rng.choice(len(self.outcomes), p=self.probabilities))
        return self.outcomes[index]


def evaluate_policy(
    model: EnforcedWealthModel,
    initial_state: PortfolioState,
    policy: DefensePolicy,
    environment: ScenarioEnvironment,
    *,
    horizon: int,
    n_paths: int,
    seed: int | Sequence[int] | np.random.SeedSequence = 0,
    confidence: float = 0.95,
) -> PolicyEvaluation:
    """Estimate enforced and shadow ruin under a non-anticipating policy.

    Each Monte Carlo path receives an independent child seed.  This makes
    results reproducible.  Every path consumes one hidden innovation per time
    step even after enforced ruin, so early failure cannot freeze or shift its
    shadow tape. Evaluating two policies with the same seed supplies common
    innovations when the environment uses its RNG consistently across actions.
    """

    if isinstance(horizon, bool) or int(horizon) != horizon or horizon < 0:
        raise ValueError("horizon must be a nonnegative integer")
    if isinstance(n_paths, bool) or int(n_paths) != n_paths or n_paths <= 0:
        raise ValueError("n_paths must be a positive integer")
    horizon, n_paths = int(horizon), int(n_paths)
    if initial_state.t != 0:
        raise ValueError("initial_state.t must be zero for policy evaluation")

    # ``SeedSequence.spawn`` mutates its child counter.  Clone a supplied
    # SeedSequence from its immutable root attributes so reusing the same
    # object across policy evaluations still gives common random numbers.
    seed_sequence = (
        np.random.SeedSequence(
            seed.entropy,
            spawn_key=seed.spawn_key,
            pool_size=seed.pool_size,
        )
        if isinstance(seed, np.random.SeedSequence)
        else np.random.SeedSequence(seed)
    )
    path_seeds = seed_sequence.spawn(n_paths)

    ruined = np.zeros(n_paths, dtype=np.bool_)
    shadow_ruined = np.zeros(n_paths, dtype=np.bool_)
    final_enforced = np.empty(n_paths, dtype=np.float64)
    final_shadow = np.empty(n_paths, dtype=np.float64)
    execution_costs = np.empty(n_paths, dtype=np.float64)
    times_to_ruin = np.full(n_paths, horizon + 1.0, dtype=np.float64)
    breach_counts: dict[str, int] = {}

    for path in range(n_paths):
        rng = np.random.default_rng(path_seeds[path])
        state = initial_state
        path_ruined = bool(state.ruined)
        path_shadow_ruined = state.shadow_wealth <= model.survival_wealth
        initial_context = environment.observe(0, state)
        initial_report = model.evaluate_constraints(state, initial_context.constraints)
        if not path_ruined and model.report_is_failure(
            initial_report, excluded=frozenset({"redemption"})
        ):
            path_ruined = True
            state = PortfolioState(
                t=state.t,
                positions=state.positions,
                cash=state.cash,
                shadow_positions=state.shadow_positions,
                shadow_cash=state.shadow_cash,
                regime=state.regime,
                ruined=True,
                cumulative_execution_cost=state.cumulative_execution_cost,
                cumulative_redemptions=state.cumulative_redemptions,
            )
            for violation in initial_report.violations:
                if (
                    violation not in model.failure_constraints
                    or violation == "redemption"
                ):
                    continue
                breach_counts[violation] = breach_counts.get(violation, 0) + 1
        if path_ruined:
            times_to_ruin[path] = 0.0

        for time in range(horizon):
            # The time-zero context used for initial feasibility is exactly the
            # context shown to the first action.  This avoids a hidden second
            # observation from stateful data providers.
            context = initial_context if time == 0 else environment.observe(time, state)
            was_ruined = path_ruined
            if not path_ruined:
                current_report = model.evaluate_constraints(state, context.constraints)
                if model.report_is_failure(
                    current_report, excluded=frozenset({"redemption"})
                ):
                    path_ruined = True
                    times_to_ruin[path] = float(time)
                    state = PortfolioState(
                        t=state.t,
                        positions=state.positions,
                        cash=state.cash,
                        shadow_positions=state.shadow_positions,
                        shadow_cash=state.shadow_cash,
                        regime=state.regime,
                        ruined=True,
                        cumulative_execution_cost=state.cumulative_execution_cost,
                        cumulative_redemptions=state.cumulative_redemptions,
                    )
                    for violation in current_report.violations:
                        if (
                            violation not in model.failure_constraints
                            or violation == "redemption"
                        ):
                            continue
                        breach_counts[violation] = breach_counts.get(violation, 0) + 1

            action = (
                DefenseAction.hold(state.n_assets, label="post_ruin")
                if path_ruined
                else policy.select_action(state, context)
            )
            outcome = environment.sample(rng, time, state, action)
            if not isinstance(outcome, MarketOutcome):
                raise TypeError("environment.sample must return MarketOutcome")
            step = MarketStep(
                returns=outcome.returns,
                context=context,
                next_regime=outcome.next_regime,
                next_context=outcome.next_context,
                reference_returns=outcome.reference_returns,
                reference_redemption_due=outcome.reference_redemption_due,
                reference_cash_rate=outcome.reference_cash_rate,
                reference_funding_rate=outcome.reference_funding_rate,
            )
            result = model.transition(state, action, step)
            state = result.state
            path_shadow_ruined = path_shadow_ruined or result.shadow_ruined
            if not was_ruined and not path_ruined and result.newly_ruined:
                for violation in result.constraints.violations:
                    if violation not in model.failure_constraints:
                        continue
                    breach_counts[violation] = breach_counts.get(violation, 0) + 1
            if not path_ruined and result.newly_ruined:
                path_ruined = True
                times_to_ruin[path] = float(time + 1)

        ruined[path] = path_ruined
        shadow_ruined[path] = path_shadow_ruined
        final_enforced[path] = state.enforced_wealth
        final_shadow[path] = state.shadow_wealth
        execution_costs[path] = state.cumulative_execution_cost

    estimate = estimate_ruin_probability(ruined, confidence)
    shadow_estimate = estimate_ruin_probability(shadow_ruined, confidence)
    if np.any(ruined):
        mean_time_to_ruin = float(np.mean(times_to_ruin[ruined]))
    else:
        mean_time_to_ruin = np.inf

    return PolicyEvaluation(
        n_paths=n_paths,
        horizon=horizon,
        ruin_probability=estimate.probability,
        ruin_standard_error=estimate.standard_error,
        ruin_confidence_interval=estimate.confidence_interval,
        shadow_ruin_probability=shadow_estimate.probability,
        mean_final_enforced_wealth=float(np.mean(final_enforced)),
        mean_final_shadow_wealth=float(np.mean(final_shadow)),
        mean_wealth_gap=float(np.mean(final_enforced - final_shadow)),
        mean_execution_cost=float(np.mean(execution_costs)),
        mean_time_to_ruin=mean_time_to_ruin,
        constraint_breach_counts=breach_counts,
        ruined=ruined,
        shadow_ruined=shadow_ruined,
        final_enforced_wealth=final_enforced,
        final_shadow_wealth=final_shadow,
        execution_costs=execution_costs,
        times_to_ruin=times_to_ruin,
    )
