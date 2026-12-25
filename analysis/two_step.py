"""The two-step world of Section 2: acting early is costly and keeps later options open."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from reachability_risk.solver import FiniteStateReachabilityProblem, solve_finite_horizon_reachability  # noqa: E402
from reachability_risk.verification import verify_by_exhaustive_policy_enumeration  # noqa: E402

STATES = ("fragile", "buffered", "liquid", "ruin")
ACTIONS = {"fragile": ("hold", "prefund", "delever"), "buffered": ("hold", "delever"), "liquid": ("hold",), "ruin": ()}


def transition(time, state, action):
    if state == "ruin":
        return {"ruin": 1.0}
    if state == "fragile" and time == 0:
        return {"hold": {"ruin": 0.05, "fragile": 0.80, "liquid": 0.15},
                "prefund": {"ruin": 0.12, "buffered": 0.88},
                "delever": {"ruin": 0.05, "liquid": 0.95}}[action]
    if state == "fragile":
        p = {"hold": 0.55, "prefund": 0.25, "delever": 0.30}[action]
        return {"ruin": p, "liquid": 1.0 - p}
    if state == "buffered":
        p = 0.02 if action == "hold" else 0.08
        return {"ruin": p, "buffered": 1.0 - p}
    return {"ruin": 0.15, "liquid": 0.85}


def problem():
    return FiniteStateReachabilityProblem(horizon=2, states=STATES, actions=lambda time, state: ACTIONS[state],
                                          transition=transition, is_ruined=lambda state: state == "ruin")


def fixed_policy_ruin(rule, start="fragile"):
    """Ruin probability from `start` when `rule(time, state)` picks the action."""
    value = {state: float(state == "ruin") for state in STATES}
    for time in (1, 0):
        value = {state: 1.0 if state == "ruin" else
                 sum(p * value[s] for s, p in transition(time, state, rule(time, state)).items())
                 for state in STATES}
    return value[start]


def solve():
    """Optimal, one-step and passive ruin from the fragile state, and the enumeration check."""
    world = problem()
    solution = solve_finite_horizon_reachability(world)
    check = verify_by_exhaustive_policy_enumeration(world, solution)

    def one_step(time, state):
        return min(ACTIONS[state], key=lambda a: transition(time, state, a).get("ruin", 0.0))

    return {"optimal": solution.ruin_probability("fragile"),
            "one_step": fixed_policy_ruin(one_step),
            "passive": fixed_policy_ruin(lambda time, state: "hold"),
            "policies": check.n_policies,
            "enumeration_error": check.max_absolute_error}


if __name__ == "__main__":
    print(solve())
