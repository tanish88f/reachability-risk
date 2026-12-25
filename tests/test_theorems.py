"""Numerical checks of the four theorems on small worlds that are solved exactly."""
import random

import pytest

import two_step
from reachability_risk.robust import RobustFiniteStateReachabilityProblem, solve_robust_finite_horizon_reachability
from reachability_risk.solver import FiniteStateReachabilityProblem, solve_finite_horizon_reachability
from reachability_risk.verification import (verify_by_exhaustive_policy_enumeration,
                                            verify_robust_by_exhaustive_enumeration)

STATES = ("a", "b", "c", "ruin")


def random_law(rng):
    weights = [rng.random() ** 3 for _ in STATES]
    return {s: w / sum(weights) for s, w in zip(STATES, weights)}


def test_two_step_world():
    r = two_step.solve()
    assert r["optimal"] == pytest.approx(0.1376)
    assert r["one_step"] == pytest.approx(0.2725)
    assert r["passive"] == pytest.approx(0.5125)
    assert r["policies"] == 36


@pytest.mark.parametrize("seed", range(5))
def test_theorem_1_recursion_against_enumeration(seed):
    rng = random.Random(seed)
    laws = {(t, s, a): random_law(rng) for t in range(2) for s in STATES for a in (0, 1)}
    world = FiniteStateReachabilityProblem(horizon=2, states=STATES, actions=lambda t, s: (0, 1),
                                           transition=lambda t, s, a: laws[t, s, a], is_ruined=lambda s: s == "ruin")
    check = verify_by_exhaustive_policy_enumeration(world, solve_finite_horizon_reachability(world))
    assert check.passed


@pytest.mark.parametrize("seed", range(3))
def test_theorem_2_robust_recursion_against_enumeration(seed):
    rng = random.Random(seed)
    laws = {(t, s, a): (random_law(rng), random_law(rng)) for t in range(2) for s in STATES for a in (0, 1)}
    world = RobustFiniteStateReachabilityProblem(horizon=2, states=STATES, actions=lambda t, s: (0, 1),
                                                 ambiguity_vertices=lambda t, s, a: laws[t, s, a],
                                                 is_ruined=lambda s: s == "ruin")
    check = verify_robust_by_exhaustive_enumeration(world, solve_robust_finite_horizon_reachability(world))
    assert check.passed


def institution(theta, kappa=2, horizon=3):
    """Wealth moves by -1 or +1 from 2. Before the first move it may ask for `kappa`, granted with probability theta."""
    wealth = range(-horizon - 1, horizon + kappa + 3)
    states = [("start", 2)] + [(mode, w) for mode in ("plain", "helped") for w in wealth]

    def actions(t, s):
        return ("wait", "ask") if s[0] == "start" else ("wait",)

    def moves(mode, w, p):
        return {(mode, w + step): p / 2 for step in (-1, 1)}

    def transition(t, s, a):
        mode, w = s
        if mode != "start":
            return moves(mode, w, 1.0) if wealth[0] < w < wealth[-1] else {s: 1.0}
        if a == "wait":
            return moves("plain", w, 1.0)
        law = moves("helped", w + kappa, theta)
        for key, p in moves("plain", w, 1.0 - theta).items():
            law[key] = law.get(key, 0.0) + p
        return law

    return FiniteStateReachabilityProblem(horizon=horizon, states=tuple(states), actions=actions,
                                          transition=transition, is_ruined=lambda s: s[1] <= 0)


@pytest.mark.parametrize("theta", [0.0, 0.3, 1.0])
def test_theorem_3_every_value_of_the_interval_occurs(theta):
    value = lambda t: solve_finite_horizon_reachability(institution(t)).ruin_probability(("start", 2))
    low, high = value(1.0), value(0.0)
    assert high == pytest.approx(0.25)  # P(M0 <= 0): the first two of three moves are down
    assert low == pytest.approx(0.0)    # P(M0 <= -2): impossible in three moves from 2
    assert value(theta) == pytest.approx(theta * low + (1 - theta) * high)


def balance_sheet(c, m, shares, call=1.0, pledge=0.5, q=0.4):
    """One margin period: choose a share of the line, then the call of size `call` comes with probability q."""
    states = (("now",), ("safe",), ("ruin",))

    def actions(t, s):
        return tuple(a for a in shares if a * pledge <= c + 1e-12) if s == ("now",) else (0.0,)

    def transition(t, s, a):
        if s != ("now",):
            return {s: 1.0}
        covered = (c - a * pledge) + m + a * call >= call - 1e-12
        return {("safe",): 1.0} if covered else {("safe",): 1.0 - q, ("ruin",): q}

    problem = FiniteStateReachabilityProblem(horizon=1, states=states, actions=actions, transition=transition,
                                             is_ruined=lambda s: s == ("ruin",))
    return solve_finite_horizon_reachability(problem).ruin_probability(("now",))


def test_theorem_4_average_of_two_safe_balance_sheets_fails():
    a, b, h = (0.5, 0.0), (0.0, 1.0), (0.25, 0.5)
    whole = (0.0, 1.0)
    assert balance_sheet(*a, whole) == 0.0
    assert balance_sheet(*b, whole) == 0.0
    assert balance_sheet(*h, whole) == pytest.approx(0.4)


def test_theorem_4_closed_forms_and_the_divisible_line():
    rng = random.Random(7)
    pledge, call, q = 0.5, 1.0, 0.4
    shares = tuple(i / 2000 for i in range(2001))
    for _ in range(60):
        c, m = rng.uniform(0, 1.2), rng.uniform(0, 1.2)
        assert balance_sheet(c, m, (0.0, 1.0)) == pytest.approx(q * (c < pledge and c + m < call))
        level = c * call / pledge + m
        if abs(level - call) > 0.01:  # the grid of shares is finite
            assert balance_sheet(c, m, shares) == pytest.approx(q * (level < call))
