import numpy as np

from reachability_risk.solver import (
    FiniteStateReachabilityProblem,
    solve_finite_horizon_reachability,
)
from reachability_risk.verification import verify_by_exhaustive_policy_enumeration


def test_exhaustive_policy_enumeration_matches_bellman_everywhere() -> None:
    states = ("safe", "fragile", "ruin")
    rng = np.random.default_rng(73)
    kernels: dict[tuple[int, str, str], dict[str, float]] = {}
    for time in range(2):
        for state in states[:-1]:
            for action in ("a", "b"):
                probabilities = rng.dirichlet(np.ones(3))
                kernels[(time, state, action)] = dict(zip(states, probabilities))

    problem = FiniteStateReachabilityProblem(
        horizon=2,
        states=states,
        actions=lambda time, state: ("a", "b"),
        transition=lambda time, state, action: (
            {"ruin": 1.0} if state == "ruin" else kernels[(time, state, action)]
        ),
        is_ruined=lambda state: state == "ruin",
    )
    solution = solve_finite_horizon_reachability(problem)
    verification = verify_by_exhaustive_policy_enumeration(problem, solution)

    assert verification.n_policies == 16
    assert verification.passed
    assert verification.max_absolute_error < 1e-14


def test_exhaustive_verifier_respects_time_dependent_failure_sets() -> None:
    problem = FiniteStateReachabilityProblem(
        horizon=1,
        states=("alive",),
        actions=lambda time, state: ("hold",),
        transition=lambda time, state, action: {"alive": 1.0},
        is_ruined=lambda state: False,
        is_ruined_at=lambda time, state: time == 1,
    )
    solution = solve_finite_horizon_reachability(problem)

    verification = verify_by_exhaustive_policy_enumeration(problem, solution)

    assert solution.ruin_probability("alive") == 1.0
    assert verification.passed
