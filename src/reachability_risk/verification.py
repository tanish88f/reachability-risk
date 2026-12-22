"""Independent small-model verification by exhaustive policy enumeration."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import prod
from types import MappingProxyType
from typing import Generic, Hashable, Mapping, TypeVar

import numpy as np

from .robust import RobustDPSolution, RobustFiniteStateReachabilityProblem
from .solver import DPSolution, FiniteStateReachabilityProblem


StateT = TypeVar("StateT", bound=Hashable)
ActionT = TypeVar("ActionT")


@dataclass(frozen=True, slots=True)
class ExhaustiveVerification(Generic[StateT, ActionT]):
    n_policies: int
    pointwise_min_values: tuple[Mapping[StateT, float], ...]
    solver_policy_values: tuple[Mapping[StateT, float], ...]
    max_absolute_error: float

    @property
    def passed(self) -> bool:
        return self.max_absolute_error <= 1e-12


@dataclass(frozen=True, slots=True)
class RobustExhaustiveVerification(Generic[StateT, ActionT]):
    n_controller_policies: int
    n_controller_nature_pairs: int
    pointwise_minimax_values: tuple[Mapping[StateT, float], ...]
    solver_policy_worst_case_values: tuple[Mapping[StateT, float], ...]
    max_absolute_error: float

    @property
    def passed(self) -> bool:
        return self.max_absolute_error <= 1e-12


def _fixed_policy_values(
    problem: FiniteStateReachabilityProblem[StateT, ActionT],
    policy: Mapping[tuple[int, StateT], ActionT],
) -> tuple[dict[StateT, float], ...]:
    tables: list[dict[StateT, float]] = [{} for _ in range(problem.horizon + 1)]
    tables[problem.horizon] = {
        state: float(problem.ruined(problem.horizon, state)) for state in problem.states
    }
    state_set = set(problem.states)
    for time in range(problem.horizon - 1, -1, -1):
        for state in problem.states:
            if problem.ruined(time, state):
                tables[time][state] = 1.0
                continue
            action = policy[(time, state)]
            distribution = dict(problem.transition(time, state, action))
            if not distribution:
                raise ValueError("transition distribution cannot be empty")
            total = 0.0
            value = 0.0
            for next_state, raw_probability in distribution.items():
                if next_state not in state_set:
                    raise ValueError("transition produced an unknown state")
                probability = float(raw_probability)
                if not np.isfinite(probability) or probability < 0.0:
                    raise ValueError("invalid transition probability")
                total += probability
                value += probability * tables[time + 1][next_state]
            if abs(total - 1.0) > problem.probability_tolerance:
                raise ValueError("transition probabilities must sum to one")
            tables[time][state] = value / total
    return tuple(tables)


def verify_by_exhaustive_policy_enumeration(
    problem: FiniteStateReachabilityProblem[StateT, ActionT],
    solution: DPSolution[StateT, ActionT],
    *,
    max_policies: int = 1_000_000,
) -> ExhaustiveVerification[StateT, ActionT]:
    """Verify a Bellman solution against every deterministic Markov policy.

    This verifier is intentionally exponential and is suitable only for tiny
    constructed worlds.  It is algorithmically independent of action
    minimization inside the Bellman solver: it evaluates full policy tables and
    then takes the pointwise minimum across them.
    """

    if max_policies <= 0:
        raise ValueError("max_policies must be positive")
    decision_nodes: list[tuple[int, StateT]] = []
    action_lists: list[tuple[ActionT, ...]] = []
    for time in range(problem.horizon):
        for state in problem.states:
            if problem.ruined(time, state):
                continue
            actions = tuple(problem.actions(time, state))
            if not actions:
                raise ValueError("every safe decision node must have an action")
            decision_nodes.append((time, state))
            action_lists.append(actions)

    n_policies = prod(len(actions) for actions in action_lists)
    if n_policies > max_policies:
        raise ValueError(
            f"exhaustive verification requires {n_policies} policies; "
            f"limit is {max_policies}"
        )

    minima: list[dict[StateT, float]] = [
        {state: np.inf for state in problem.states} for _ in range(problem.horizon + 1)
    ]
    for choice in product(*action_lists):
        policy = dict(zip(decision_nodes, choice, strict=True))
        values = _fixed_policy_values(problem, policy)
        for time, table in enumerate(values):
            for state, value in table.items():
                minima[time][state] = min(minima[time][state], value)

    solver_policy_values = _fixed_policy_values(problem, solution.policy)
    max_error = 0.0
    for time in range(problem.horizon + 1):
        for state in problem.states:
            max_error = max(
                max_error,
                abs(minima[time][state] - solution.values[time][state]),
                abs(solver_policy_values[time][state] - solution.values[time][state]),
            )

    return ExhaustiveVerification(
        n_policies=n_policies,
        pointwise_min_values=tuple(MappingProxyType(dict(table)) for table in minima),
        solver_policy_values=tuple(
            MappingProxyType(dict(table)) for table in solver_policy_values
        ),
        max_absolute_error=float(max_error),
    )


def _fixed_robust_pair_values(
    problem: RobustFiniteStateReachabilityProblem[StateT, ActionT],
    controller: Mapping[tuple[int, StateT], ActionT],
    nature: Mapping[tuple[int, StateT], int],
) -> tuple[dict[StateT, float], ...]:
    tables: list[dict[StateT, float]] = [{} for _ in range(problem.horizon + 1)]
    tables[problem.horizon] = {
        state: float(problem.ruined(problem.horizon, state)) for state in problem.states
    }
    state_set = set(problem.states)
    for time in range(problem.horizon - 1, -1, -1):
        for state in problem.states:
            if problem.ruined(time, state):
                tables[time][state] = 1.0
                continue
            action = controller[(time, state)]
            vertices = tuple(problem.ambiguity_vertices(time, state, action))
            if not vertices:
                raise ValueError("every state/action needs an ambiguity vertex")
            vertex_index = nature[(time, state)]
            if not 0 <= vertex_index < len(vertices):
                raise ValueError("nature vertex index is out of range")
            distribution = vertices[vertex_index]
            total = 0.0
            value = 0.0
            for next_state, raw_probability in distribution.items():
                if next_state not in state_set:
                    raise ValueError("transition produced an unknown state")
                probability = float(raw_probability)
                if not np.isfinite(probability) or probability < 0.0:
                    raise ValueError("invalid transition probability")
                total += probability
                value += probability * tables[time + 1][next_state]
            if abs(total - 1.0) > problem.probability_tolerance:
                raise ValueError("transition probabilities must sum to one")
            tables[time][state] = value / total
    return tuple(tables)


def verify_robust_by_exhaustive_enumeration(
    problem: RobustFiniteStateReachabilityProblem[StateT, ActionT],
    solution: RobustDPSolution[StateT, ActionT],
    *,
    max_pairs: int = 1_000_000,
) -> RobustExhaustiveVerification[StateT, ActionT]:
    """Enumerate controller policies and adaptive rectangular nature selectors."""

    if max_pairs <= 0:
        raise ValueError("max_pairs must be positive")
    nodes: list[tuple[int, StateT]] = []
    action_lists: list[tuple[ActionT, ...]] = []
    for time in range(problem.horizon):
        for state in problem.states:
            if problem.ruined(time, state):
                continue
            actions = tuple(problem.actions(time, state))
            if not actions:
                raise ValueError("every safe decision node must have an action")
            nodes.append((time, state))
            action_lists.append(actions)

    n_controller_policies = prod(len(actions) for actions in action_lists)
    pointwise_minimax: list[dict[StateT, float]] = [
        {state: np.inf for state in problem.states} for _ in range(problem.horizon + 1)
    ]
    pair_count = 0

    def worst_values_for_controller(
        controller: Mapping[tuple[int, StateT], ActionT],
        *,
        count_pairs: bool = True,
    ) -> tuple[dict[StateT, float], ...]:
        nonlocal pair_count
        vertex_lists: list[tuple[int, ...]] = []
        for time, state in nodes:
            vertices = tuple(
                problem.ambiguity_vertices(time, state, controller[(time, state)])
            )
            if not vertices:
                raise ValueError("every state/action needs an ambiguity vertex")
            vertex_lists.append(tuple(range(len(vertices))))
        combinations = prod(len(indices) for indices in vertex_lists)
        if count_pairs and pair_count + combinations > max_pairs:
            raise ValueError(
                "robust exhaustive verification exceeds the controller/nature "
                f"pair limit of {max_pairs}"
            )
        worst: list[dict[StateT, float]] = [
            {state: -np.inf for state in problem.states}
            for _ in range(problem.horizon + 1)
        ]
        for vertex_choice in product(*vertex_lists):
            nature = dict(zip(nodes, vertex_choice, strict=True))
            values = _fixed_robust_pair_values(problem, controller, nature)
            if count_pairs:
                pair_count += 1
            for time, table in enumerate(values):
                for state, value in table.items():
                    worst[time][state] = max(worst[time][state], value)
        return tuple(worst)

    for controller_choice in product(*action_lists):
        controller = dict(zip(nodes, controller_choice, strict=True))
        worst = worst_values_for_controller(controller)
        for time, table in enumerate(worst):
            for state, value in table.items():
                pointwise_minimax[time][state] = min(
                    pointwise_minimax[time][state], value
                )

    # Re-evaluate the returned policy independently, but do not count this
    # duplicated work as a unique controller/nature pair.  Generic actions may
    # contain arrays and need not support scalar equality, so locating the
    # solver policy by ``==`` inside the enumeration is invalid.
    solver_worst = worst_values_for_controller(solution.policy, count_pairs=False)
    max_error = 0.0
    for time in range(problem.horizon + 1):
        for state in problem.states:
            max_error = max(
                max_error,
                abs(pointwise_minimax[time][state] - solution.values[time][state]),
                abs(solver_worst[time][state] - solution.values[time][state]),
            )

    return RobustExhaustiveVerification(
        n_controller_policies=n_controller_policies,
        n_controller_nature_pairs=pair_count,
        pointwise_minimax_values=tuple(
            MappingProxyType(dict(table)) for table in pointwise_minimax
        ),
        solver_policy_worst_case_values=tuple(
            MappingProxyType(dict(table)) for table in solver_worst
        ),
        max_absolute_error=float(max_error),
    )
