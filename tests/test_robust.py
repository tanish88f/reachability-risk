import pytest
import numpy as np

from reachability_risk.robust import (
    RobustFiniteStateReachabilityProblem,
    solve_robust_finite_horizon_reachability,
)
from reachability_risk.solver import (
    FiniteStateReachabilityProblem,
    solve_finite_horizon_reachability,
)
from reachability_risk.verification import verify_robust_by_exhaustive_enumeration
from reachability_risk.types import DefenseAction


def _actions(time: int, state: str) -> tuple[str, ...]:
    del time
    return ("hold", "prefund") if state == "safe" else ("hold",)


def _nominal_transition(time: int, state: str, action: str) -> dict[str, float]:
    del time
    if state == "ruin":
        return {"ruin": 1.0}
    probability = 0.15 if action == "hold" else 0.05
    return {"safe": 1.0 - probability, "ruin": probability}


def _vertices(time: int, state: str, action: str) -> tuple[dict[str, float], ...]:
    nominal = _nominal_transition(time, state, action)
    if state == "ruin":
        return (nominal,)
    adverse_probability = 0.45 if action == "hold" else 0.12
    return (
        nominal,
        {"safe": 1.0 - adverse_probability, "ruin": adverse_probability},
    )


def test_robust_value_dominates_nominal_and_selects_prefunding() -> None:
    states = ("safe", "ruin")
    nominal = solve_finite_horizon_reachability(
        FiniteStateReachabilityProblem(
            horizon=2,
            states=states,
            actions=_actions,
            transition=_nominal_transition,
            is_ruined=lambda state: state == "ruin",
        )
    )
    robust = solve_robust_finite_horizon_reachability(
        RobustFiniteStateReachabilityProblem(
            horizon=2,
            states=states,
            actions=_actions,
            ambiguity_vertices=_vertices,
            is_ruined=lambda state: state == "ruin",
        )
    )

    assert robust.ruin_probability("safe") >= nominal.ruin_probability("safe")
    assert nominal.ruin_probability("safe") == pytest.approx(0.0975)
    assert robust.ruin_probability("safe") == pytest.approx(1.0 - 0.88**2)
    assert robust.action("safe") == "prefund"
    assert robust.nature_vertex[(0, "safe")] == 1


def test_singleton_ambiguity_reduces_exactly_to_nominal() -> None:
    states = ("safe", "ruin")
    nominal_problem = FiniteStateReachabilityProblem(
        horizon=3,
        states=states,
        actions=_actions,
        transition=_nominal_transition,
        is_ruined=lambda state: state == "ruin",
    )
    robust_problem = RobustFiniteStateReachabilityProblem(
        horizon=3,
        states=states,
        actions=_actions,
        ambiguity_vertices=lambda time, state, action: (
            _nominal_transition(time, state, action),
        ),
        is_ruined=lambda state: state == "ruin",
    )
    nominal = solve_finite_horizon_reachability(nominal_problem)
    robust = solve_robust_finite_horizon_reachability(robust_problem)

    for time in range(4):
        for state in states:
            assert robust.values[time][state] == pytest.approx(
                nominal.values[time][state]
            )


def test_invalid_ambiguity_kernel_is_rejected() -> None:
    problem = RobustFiniteStateReachabilityProblem(
        horizon=1,
        states=("safe", "ruin"),
        actions=lambda time, state: ("hold",),
        ambiguity_vertices=lambda time, state, action: ({"safe": 0.8, "ruin": 0.3},),
        is_ruined=lambda state: state == "ruin",
    )
    with pytest.raises(ValueError, match="sum to one"):
        solve_robust_finite_horizon_reachability(problem)

    with pytest.raises(ValueError, match="1e-6"):
        RobustFiniteStateReachabilityProblem(
            horizon=1,
            states=("safe", "ruin"),
            actions=lambda time, state: ("hold",),
            ambiguity_vertices=lambda time, state, action: ({"safe": 1.0},),
            is_ruined=lambda state: state == "ruin",
            probability_tolerance=1.0,
        )


def test_robust_solver_matches_exhaustive_controller_nature_enumeration() -> None:
    states = ("safe", "ruin")
    problem = RobustFiniteStateReachabilityProblem(
        horizon=2,
        states=states,
        actions=_actions,
        ambiguity_vertices=_vertices,
        is_ruined=lambda state: state == "ruin",
    )
    solution = solve_robust_finite_horizon_reachability(problem)
    verification = verify_robust_by_exhaustive_enumeration(problem, solution)

    assert verification.n_controller_policies == 4
    # Four controller policies times four rectangular nature selectors.
    assert verification.n_controller_nature_pairs == 16
    assert verification.passed
    assert verification.max_absolute_error < 1e-14


def test_robust_solver_normalizes_near_unit_probability_mass() -> None:
    problem = RobustFiniteStateReachabilityProblem(
        horizon=1,
        states=("safe", "ruin"),
        actions=lambda time, state: ("hold",),
        ambiguity_vertices=lambda time, state, action: (
            {"safe": 0.49999975, "ruin": 0.49999975},
        ),
        is_ruined=lambda state: state == "ruin",
        probability_tolerance=1e-6,
    )

    solution = solve_robust_finite_horizon_reachability(problem)

    assert solution.ruin_probability("safe") == pytest.approx(0.5)


def test_robust_verifier_respects_time_dependent_failure_sets() -> None:
    problem = RobustFiniteStateReachabilityProblem(
        horizon=1,
        states=("alive",),
        actions=lambda time, state: ("hold",),
        ambiguity_vertices=lambda time, state, action: ({"alive": 1.0},),
        is_ruined=lambda state: False,
        is_ruined_at=lambda time, state: time == 1,
    )
    solution = solve_robust_finite_horizon_reachability(problem)

    verification = verify_robust_by_exhaustive_enumeration(problem, solution)

    assert solution.ruin_probability("alive") == 1.0
    assert verification.passed


def test_robust_verifier_accepts_array_valued_action_objects() -> None:
    def actions(time: int, state: str) -> tuple[DefenseAction, ...]:
        del time, state
        return (
            DefenseAction(np.array([0.0, 0.0]), label="hold"),
            DefenseAction(np.array([-1.0, 0.0]), label="hedge"),
        )

    def vertices(time: int, state: str, action: DefenseAction):
        del time
        if state == "ruin":
            return ({"ruin": 1.0},)
        probability = 0.1 if action.label == "hedge" else 0.5
        return ({"safe": 1.0 - probability, "ruin": probability},)

    problem = RobustFiniteStateReachabilityProblem(
        horizon=1,
        states=("safe", "ruin"),
        actions=actions,
        ambiguity_vertices=vertices,
        is_ruined=lambda state: state == "ruin",
    )
    solution = solve_robust_finite_horizon_reachability(problem)

    verification = verify_robust_by_exhaustive_enumeration(problem, solution)

    assert solution.action("safe").label == "hedge"
    assert verification.passed
