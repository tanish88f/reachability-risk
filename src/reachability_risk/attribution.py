"""Counterfactual and exact small-system constraint attribution."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import factorial
from types import MappingProxyType
from typing import Callable, Iterable, Mapping

import numpy as np


RiskFunction = Callable[[frozenset[str]], float]


@dataclass(frozen=True, slots=True)
class ConstraintAttribution:
    """Risk contributions relative to the no-constraint counterfactual."""

    full_risk: float
    unconstrained_risk: float
    total_constraint_effect: float
    leave_one_out_effects: Mapping[str, float]
    shapley_effects: Mapping[str, float]
    evaluated_subsets: int
    efficiency_residual: float


def exact_constraint_attribution(
    components: Iterable[str],
    risk_with_active_constraints: RiskFunction,
    *,
    max_components: int = 12,
) -> ConstraintAttribution:
    """Attribute modeled risk across interacting constraint families.

    ``risk_with_active_constraints(S)`` must return the modeled failure
    probability when exactly the constraint families in ``S`` are active.
    The exact Shapley allocation sums to the full-minus-unconstrained risk and
    therefore exposes interactions that leave-one-out deltas cannot add.
    """

    names = tuple(components)
    if not names or any(not name for name in names):
        raise ValueError("components must be nonempty names")
    if len(set(names)) != len(names):
        raise ValueError("component names must be unique")
    if len(names) > max_components:
        raise ValueError(
            f"exact attribution is exponential; received {len(names)} "
            f"components with limit {max_components}"
        )

    values: dict[frozenset[str], float] = {}
    for subset_size in range(len(names) + 1):
        for subset_tuple in combinations(names, subset_size):
            subset = frozenset(subset_tuple)
            value = float(risk_with_active_constraints(subset))
            if not np.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError("risk function must return probabilities in [0, 1]")
            values[subset] = value

    full_set = frozenset(names)
    full_risk = values[full_set]
    unconstrained_risk = values[frozenset()]
    leave_one_out = {name: full_risk - values[full_set - {name}] for name in names}

    n = len(names)
    denominator = factorial(n)
    shapley: dict[str, float] = {}
    for name in names:
        effect = 0.0
        others = tuple(candidate for candidate in names if candidate != name)
        for subset_size in range(n):
            weight = (
                factorial(subset_size) * factorial(n - subset_size - 1) / denominator
            )
            for subset_tuple in combinations(others, subset_size):
                subset = frozenset(subset_tuple)
                effect += weight * (values[subset | {name}] - values[subset])
        shapley[name] = effect

    total_effect = full_risk - unconstrained_risk
    residual = total_effect - sum(shapley.values())
    return ConstraintAttribution(
        full_risk=full_risk,
        unconstrained_risk=unconstrained_risk,
        total_constraint_effect=total_effect,
        leave_one_out_effects=MappingProxyType(leave_one_out),
        shapley_effects=MappingProxyType(shapley),
        evaluated_subsets=len(values),
        efficiency_residual=float(residual),
    )
