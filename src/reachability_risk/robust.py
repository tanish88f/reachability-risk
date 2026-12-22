"""Exact finite-state robust reachability under rectangular ambiguity.

The ambiguity API supplies a finite collection of transition-kernel vertices
for each time/state/action.  Maximizing a Bellman expectation over their convex
hull is exact because the objective is linear in transition probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Generic, Hashable, Mapping, Sequence, TypeVar

import numpy as np


StateT = TypeVar("StateT", bound=Hashable)
ActionT = TypeVar("ActionT")

ActionFunction = Callable[[int, StateT], Sequence[ActionT]]
AmbiguityFunction = Callable[[int, StateT, ActionT], Sequence[Mapping[StateT, float]]]
RuinFunction = Callable[[StateT], bool]
TimeRuinFunction = Callable[[int, StateT], bool]


@dataclass(frozen=True, slots=True)
class RobustFiniteStateReachabilityProblem(Generic[StateT, ActionT]):
    """Finite robust reachability with state-action rectangular ambiguity."""

    horizon: int
    states: tuple[StateT, ...]
    actions: ActionFunction[StateT, ActionT]
    ambiguity_vertices: AmbiguityFunction[StateT, ActionT]
    is_ruined: RuinFunction[StateT]
    probability_tolerance: float = 1e-10
    is_ruined_at: TimeRuinFunction[StateT] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.horizon, bool) or int(self.horizon) != self.horizon:
            raise ValueError("horizon must be an integer")
        if self.horizon < 0:
            raise ValueError("horizon must be nonnegative")
        states = tuple(self.states)
        if not states or len(set(states)) != len(states):
            raise ValueError("states must be nonempty, hashable, and unique")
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
class RobustDPSolution(Generic[StateT, ActionT]):
    """Robust Bellman values and controller/nature Markov selectors."""

    horizon: int
    values: tuple[Mapping[StateT, float], ...]
    policy: Mapping[tuple[int, StateT], ActionT]
    nature_vertex: Mapping[tuple[int, StateT], int]
    robust_action_values: Mapping[tuple[int, StateT], tuple[float, ...]]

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
            raise KeyError("no action is defined for this state") from exc


def _expectation(
    distribution: Mapping[StateT, float],
    values: Mapping[StateT, float],
    states: set[StateT],
    tolerance: float,
) -> float:
    if not distribution:
        raise ValueError("an ambiguity vertex cannot be empty")
    total = 0.0
    result = 0.0
    for state, raw_probability in distribution.items():
        if state not in states:
            raise ValueError(f"ambiguity vertex produced unknown state {state!r}")
        probability = float(raw_probability)
        if not np.isfinite(probability) or probability < 0.0:
            raise ValueError("transition probabilities must be finite and nonnegative")
        total += probability
        result += probability * values[state]
    if abs(total - 1.0) > tolerance:
        raise ValueError(f"transition probabilities must sum to one; got {total:.16g}")
    return float(np.clip(result / total, 0.0, 1.0))


def solve_robust_finite_horizon_reachability(
    problem: RobustFiniteStateReachabilityProblem[StateT, ActionT],
) -> RobustDPSolution[StateT, ActionT]:
    """Solve ``min_policy max_rectangular_kernel P(hit ruin by horizon)``.

    Ties preserve caller order for both actions and ambiguity vertices.  The
    returned nature selector is the worst vertex for the selected action at
    each state and time.  This is not a claim that min and max can be swapped.
    """

    state_set = set(problem.states)
    tables: list[dict[StateT, float]] = [{} for _ in range(problem.horizon + 1)]
    tables[problem.horizon] = {
        state: float(problem.ruined(problem.horizon, state)) for state in problem.states
    }
    policy: dict[tuple[int, StateT], ActionT] = {}
    nature: dict[tuple[int, StateT], int] = {}
    action_values: dict[tuple[int, StateT], tuple[float, ...]] = {}

    for time in range(problem.horizon - 1, -1, -1):
        next_values = tables[time + 1]
        for state in problem.states:
            if problem.ruined(time, state):
                tables[time][state] = 1.0
                continue
            actions = tuple(problem.actions(time, state))
            if not actions:
                raise ValueError(
                    f"non-ruined state {state!r} has no actions at time {time}"
                )
            robust_values: list[float] = []
            worst_vertices: list[int] = []
            for action in actions:
                vertices = tuple(problem.ambiguity_vertices(time, state, action))
                if not vertices:
                    raise ValueError("every state/action needs an ambiguity vertex")
                vertex_values = [
                    _expectation(
                        vertex,
                        next_values,
                        state_set,
                        problem.probability_tolerance,
                    )
                    for vertex in vertices
                ]
                worst = int(np.argmax(np.asarray(vertex_values)))
                robust_values.append(vertex_values[worst])
                worst_vertices.append(worst)
            best = int(np.argmin(np.asarray(robust_values)))
            tables[time][state] = robust_values[best]
            policy[(time, state)] = actions[best]
            nature[(time, state)] = worst_vertices[best]
            action_values[(time, state)] = tuple(robust_values)

    return RobustDPSolution(
        horizon=problem.horizon,
        values=tuple(MappingProxyType(dict(table)) for table in tables),
        policy=MappingProxyType(policy),
        nature_vertex=MappingProxyType(nature),
        robust_action_values=MappingProxyType(action_values),
    )
