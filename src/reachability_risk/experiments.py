"""Deterministic constructed-world crucible for the research kill gates."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import sys
from typing import Any, Mapping

import numpy as np

from .feedback import (
    MarginFlowParameters,
    analyze_margin_flow_equilibria,
    solve_margin_flow_fixed_point,
)
from .metrics import paired_control_value
from .model import EnforcedWealthModel
from .network import RouteEdge, TransformationNetwork
from .policies import FixedFractionLiquidationPolicy, NoDefensePolicy
from .robust import (
    RobustFiniteStateReachabilityProblem,
    solve_robust_finite_horizon_reachability,
)
from .solver import (
    FiniteStateReachabilityProblem,
    IIDScenarioEnvironment,
    evaluate_policy,
    solve_finite_horizon_reachability,
)
from .types import (
    ConstraintSet,
    DecisionContext,
    LiquiditySpec,
    MarketOutcome,
    PortfolioState,
)
from .verification import verify_by_exhaustive_policy_enumeration


def _fixed_policy_probability(
    problem: FiniteStateReachabilityProblem[str, str],
    initial_state: str,
    policy: Mapping[tuple[int, str], str],
) -> float:
    values = {
        state: float(problem.ruined(problem.horizon, state)) for state in problem.states
    }
    for time in range(problem.horizon - 1, -1, -1):
        current: dict[str, float] = {}
        for state in problem.states:
            if problem.ruined(time, state):
                current[state] = 1.0
                continue
            action = policy[(time, state)]
            distribution = problem.transition(time, state, action)
            total = sum(float(probability) for probability in distribution.values())
            current[state] = (
                sum(
                    probability * values[next_state]
                    for next_state, probability in distribution.items()
                )
                / total
            )
        values = current
    return float(values[initial_state])


def _counterexample_world() -> dict[str, Any]:
    states = ("safe", "ruin")

    def transition(time: int, state: str, action: str) -> dict[str, float]:
        del time
        if state == "ruin":
            return {"ruin": 1.0}
        return {"safe": 1.0} if action == "liquidate" else {"ruin": 1.0}

    with_route = FiniteStateReachabilityProblem(
        horizon=1,
        states=states,
        actions=lambda time, state: ("hold", "liquidate"),
        transition=transition,
        is_ruined=lambda state: state == "ruin",
    )
    without_route = FiniteStateReachabilityProblem(
        horizon=1,
        states=states,
        actions=lambda time, state: ("hold",),
        transition=transition,
        is_ruined=lambda state: state == "ruin",
    )
    value_a = solve_finite_horizon_reachability(with_route).ruin_probability("safe")
    value_b = solve_finite_horizon_reachability(without_route).ruin_probability("safe")
    return {
        "same_initial_boundary_distance": True,
        "same_shadow_ruin_probability": 1.0,
        "with_liquidation_route": value_a,
        "without_liquidation_route": value_b,
        "mechanism_pass": value_a == 0.0 and value_b == 1.0,
    }


def _strategic_world() -> dict[str, Any]:
    states = ("fragile", "buffered", "liquid", "ruin")

    def actions(time: int, state: str) -> tuple[str, ...]:
        del time
        if state == "fragile":
            return ("hold", "prefund", "delever")
        if state == "buffered":
            return ("hold", "delever")
        if state == "liquid":
            return ("hold",)
        return ()

    def transition(time: int, state: str, action: str) -> dict[str, float]:
        if state == "ruin":
            return {"ruin": 1.0}
        if time == 0 and state == "fragile":
            if action == "hold":
                return {"ruin": 0.05, "fragile": 0.80, "liquid": 0.15}
            if action == "prefund":
                return {"ruin": 0.12, "buffered": 0.88}
            return {"ruin": 0.05, "liquid": 0.95}
        if state == "fragile":
            probabilities = {"hold": 0.55, "prefund": 0.25, "delever": 0.30}
            return {
                "ruin": probabilities[action],
                "liquid": 1.0 - probabilities[action],
            }
        if state == "buffered":
            probability = 0.02 if action == "hold" else 0.08
            return {"ruin": probability, "buffered": 1.0 - probability}
        probability = 0.15
        return {"ruin": probability, "liquid": 1.0 - probability}

    problem = FiniteStateReachabilityProblem(
        horizon=2,
        states=states,
        actions=actions,
        transition=transition,
        is_ruined=lambda state: state == "ruin",
    )
    solution = solve_finite_horizon_reachability(problem)
    verification = verify_by_exhaustive_policy_enumeration(problem, solution)

    passive_policy = {
        (time, state): "hold"
        for time in range(2)
        for state in states
        if state != "ruin"
    }
    # A one-step controller minimizes only the probability of transitioning
    # directly to ruin.  It deliberately ignores continuation value.
    myopic_policy: dict[tuple[int, str], str] = {}
    for time in range(2):
        for state in states:
            if state == "ruin":
                continue
            candidates = actions(time, state)
            immediate = [
                transition(time, state, action).get("ruin", 0.0)
                for action in candidates
            ]
            myopic_policy[(time, state)] = candidates[int(np.argmin(immediate))]

    optimal_value = solution.ruin_probability("fragile")
    passive_value = _fixed_policy_probability(problem, "fragile", passive_policy)
    myopic_value = _fixed_policy_probability(problem, "fragile", myopic_policy)
    return {
        "optimal_failure_probability": optimal_value,
        "passive_failure_probability": passive_value,
        "myopic_failure_probability": myopic_value,
        "optimal_first_action": solution.action("fragile", 0),
        "myopic_first_action": myopic_policy[(0, "fragile")],
        "absolute_reduction_vs_passive": passive_value - optimal_value,
        "absolute_reduction_vs_myopic": myopic_value - optimal_value,
        "exhaustive_policies_checked": verification.n_policies,
        "exhaustive_max_error": verification.max_absolute_error,
        "mechanism_pass": (
            solution.action("fragile", 0) == "prefund"
            and myopic_policy[(0, "fragile")] != "prefund"
            and optimal_value < myopic_value < passive_value
            and verification.passed
        ),
    }


def _decorative_control_world() -> dict[str, Any]:
    states = ("safe", "ruin")

    def transition(time: int, state: str, action: str) -> dict[str, float]:
        del time, action
        if state == "ruin":
            return {"ruin": 1.0}
        return {"safe": 0.9, "ruin": 0.1}

    problem = FiniteStateReachabilityProblem(
        horizon=2,
        states=states,
        actions=lambda time, state: ("hold", "decorative_action"),
        transition=transition,
        is_ruined=lambda state: state == "ruin",
    )
    value = solve_finite_horizon_reachability(problem).ruin_probability("safe")
    passive = _fixed_policy_probability(
        problem,
        "safe",
        {(0, "safe"): "hold", (1, "safe"): "hold"},
    )
    return {
        "optimal_failure_probability": value,
        "passive_failure_probability": passive,
        "expected_probability": 1.0 - 0.9**2,
        "abstention_pass": abs(value - passive) < 1e-14,
    }


def _frictionless_shadow_reduction_world(seed: int, n_paths: int) -> dict[str, Any]:
    """Accounting null: without enforcement or intervention, ledgers coincide."""

    constraints = ConstraintSet.unconstrained(1)
    context = DecisionContext(
        liquidity=LiquiditySpec(
            dollar_depth=np.array([1_000_000.0]),
            half_spread_bps=np.array([0.0]),
            impact_coefficient=np.array([0.0]),
        ),
        constraints=constraints,
    )
    environment = IIDScenarioEnvironment(
        current_context=context,
        outcomes=(MarketOutcome([-0.1]), MarketOutcome([0.1])),
        probabilities=(0.5, 0.5),
    )
    evaluation = evaluate_policy(
        EnforcedWealthModel(survival_wealth=50.0),
        PortfolioState.initial([100.0], cash=0.0),
        NoDefensePolicy(),
        environment,
        horizon=2,
        n_paths=n_paths,
        seed=seed,
    )
    gap = np.abs(evaluation.final_enforced_wealth - evaluation.final_shadow_wealth)
    return {
        "n_paths": n_paths,
        "maximum_absolute_shadow_enforced_gap": float(np.max(gap)),
        "failure_probability": evaluation.ruin_probability,
        "shadow_failure_probability": evaluation.shadow_ruin_probability,
        "accounting_reduction_pass": bool(
            np.array_equal(
                evaluation.final_enforced_wealth,
                evaluation.final_shadow_wealth,
            )
            and np.array_equal(evaluation.ruined, evaluation.shadow_ruined)
        ),
        "scope_warning": (
            "This proves the no-intervention accounting reduction only; it is "
            "not a complete-market theorem for arbitrary controls."
        ),
    }


def _robust_model_error_world() -> dict[str, Any]:
    states = ("safe", "ruin")
    actions = ("hold", "prefund", "delever")
    nominal_probabilities = {"hold": 0.20, "prefund": 0.05, "delever": 0.10}
    adverse_probabilities = {"hold": 0.45, "prefund": 0.50, "delever": 0.12}

    def distribution(probability: float) -> dict[str, float]:
        return {"safe": 1.0 - probability, "ruin": probability}

    nominal_problem = FiniteStateReachabilityProblem(
        horizon=1,
        states=states,
        actions=lambda time, state: actions,
        transition=lambda time, state, action: (
            {"ruin": 1.0}
            if state == "ruin"
            else distribution(nominal_probabilities[action])
        ),
        is_ruined=lambda state: state == "ruin",
    )
    robust_problem = RobustFiniteStateReachabilityProblem(
        horizon=1,
        states=states,
        actions=lambda time, state: actions,
        ambiguity_vertices=lambda time, state, action: (
            ({"ruin": 1.0},)
            if state == "ruin"
            else (
                distribution(nominal_probabilities[action]),
                distribution(adverse_probabilities[action]),
            )
        ),
        is_ruined=lambda state: state == "ruin",
    )
    nominal = solve_finite_horizon_reachability(nominal_problem)
    robust = solve_robust_finite_horizon_reachability(robust_problem)
    nominal_action = nominal.action("safe")
    robust_action = robust.action("safe")
    return {
        "nominal_action": nominal_action,
        "robust_action": robust_action,
        "nominal_model_value": nominal.ruin_probability("safe"),
        "robust_worst_case_value": robust.ruin_probability("safe"),
        "nominal_policy_under_adverse_model": adverse_probabilities[nominal_action],
        "robust_policy_under_adverse_model": adverse_probabilities[robust_action],
        "model_error_pass": (
            nominal_action == "prefund"
            and robust_action == "delever"
            and adverse_probabilities[robust_action]
            < adverse_probabilities[nominal_action]
        ),
    }


def _route_world() -> dict[str, Any]:
    open_network = TransformationNetwork(
        [RouteEdge("direct", "gilts", "cash", 7.0, 0.01, delay=1)]
    )
    constrained_network = TransformationNetwork(
        [RouteEdge("direct", "gilts", "cash", 3.0, 0.01, delay=1)]
    )
    open_plan = open_network.plan({"gilts": 10.0}, target="cash", demand=7.0, horizon=1)
    constrained_plan = constrained_network.plan(
        {"gilts": 10.0}, target="cash", demand=7.0, horizon=1
    )
    return {
        "same_inventory": True,
        "open_route_delivered": open_plan.delivered,
        "open_route_cost": open_plan.total_cost,
        "constrained_route_delivered": constrained_plan.delivered,
        "constrained_route_unmet": constrained_plan.unmet,
        "route_feasibility_pass": open_plan.feasible and not constrained_plan.feasible,
    }


def _feedback_world() -> dict[str, Any]:
    liquidity = LiquiditySpec(
        dollar_depth=np.array([100.0]),
        half_spread_bps=np.array([0.0]),
        impact_coefficient=np.array([0.02]),
        impact_exponent=1.5,
    )

    def parameters(flow: float, illiquidity: float) -> MarginFlowParameters:
        return MarginFlowParameters(
            base_margin_rates=np.array([0.8]),
            collateral_haircuts=np.array([0.5]),
            collateral_eligible=np.array([True]),
            volatility_sensitivity=0.5,
            illiquidity_sensitivity=illiquidity,
            flow_depth_sensitivity=flow,
            minimum_depth_fraction=0.1,
        )

    no_feedback = solve_margin_flow_fixed_point(
        long_positions=np.array([100.0]),
        cash=0.0,
        collateral_call=20.0,
        liquidity=liquidity,
        parameters=parameters(0.0, 0.0),
        volatility_stress=0.2,
    )
    feedback = solve_margin_flow_fixed_point(
        long_positions=np.array([100.0]),
        cash=0.0,
        collateral_call=20.0,
        liquidity=liquidity,
        parameters=parameters(0.8, 1.5),
        volatility_stress=0.2,
    )
    basin_audit = analyze_margin_flow_equilibria(
        long_positions=np.array([100.0]),
        cash=0.0,
        collateral_call=20.0,
        liquidity=liquidity,
        parameters=parameters(0.8, 1.5),
        volatility_stress=0.2,
        selection_convention="maximum_liquidation",
    )

    # An adversarially discovered parameterization with two attracting fixed
    # points.  It is retained as a mandatory warning regression, not as a
    # calibrated economic scenario.
    multiplicity_liquidity = LiquiditySpec(
        dollar_depth=np.array([5.4539135]),
        half_spread_bps=np.array([119.77664036]),
        impact_coefficient=np.array([0.01511283]),
        impact_exponent=1.4628045915,
    )
    multiplicity_parameters = MarginFlowParameters(
        base_margin_rates=np.array([0.13075474]),
        collateral_haircuts=np.array([0.16872837]),
        collateral_eligible=np.array([True]),
        volatility_sensitivity=1.0753551864,
        illiquidity_sensitivity=0.4401086524,
        flow_depth_sensitivity=0.4522169741,
        minimum_depth_fraction=0.0542049703,
    )
    multiplicity = analyze_margin_flow_equilibria(
        long_positions=np.array([919.51436817]),
        cash=24.5812547384,
        collateral_call=49.2716479866,
        liquidity=multiplicity_liquidity,
        parameters=multiplicity_parameters,
        volatility_stress=0.4871060062,
        initial_fractions=(0.0, 0.1, 0.5, 1.0),
        selection_convention="maximum_liquidation",
        damping=0.7,
    )
    return {
        "no_feedback_liquidation_fraction": no_feedback.liquidation_fraction,
        "feedback_liquidation_fraction": feedback.liquidation_fraction,
        "feedback_margin_rate": float(feedback.margin_rates[0]),
        "feedback_depth": float(feedback.depth[0]),
        "fixed_point_converged": feedback.converged,
        "no_feedback_cure_feasible": no_feedback.cure_feasible,
        "feedback_cure_feasible": feedback.cure_feasible,
        "fixed_point_residual": feedback.residual,
        "feedback_ledger_gap": (
            feedback.required_margin - feedback.available_collateral
        ),
        "locally_stable": feedback.locally_stable,
        "main_equilibria_found": len(basin_audit.equilibria),
        "main_selection_convention": basin_audit.selection_convention,
        "multiplicity_probe_equilibria": [
            result.liquidation_fraction for result in multiplicity.equilibria
        ],
        "multiplicity_probe_basin_assignments": list(multiplicity.basin_assignments),
        "multiplicity_warning": multiplicity.warning,
        "feedback_mechanism_pass": (
            no_feedback.converged
            and no_feedback.cure_feasible
            and feedback.converged
            and feedback.cure_feasible
            and feedback.residual <= 1e-8
            and feedback.required_margin - feedback.available_collateral <= 1e-8
            and feedback.locally_stable
            and feedback.liquidation_fraction >= no_feedback.liquidation_fraction
            and multiplicity.multiple_equilibria
            and multiplicity.warning is not None
        ),
    }


def _monte_carlo_world(seed: int, n_paths: int) -> dict[str, Any]:
    constraints = ConstraintSet.unconstrained(1)
    context = DecisionContext(
        liquidity=LiquiditySpec(
            dollar_depth=np.array([10_000.0]),
            half_spread_bps=np.array([0.0]),
            impact_coefficient=np.array([0.0]),
        ),
        constraints=constraints,
    )
    sampler = IIDScenarioEnvironment(
        current_context=context,
        outcomes=(
            MarketOutcome([-0.5], next_regime="crisis"),
            MarketOutcome([0.0], next_regime="calm"),
        ),
        probabilities=(0.5, 0.5),
    )
    model = EnforcedWealthModel(survival_wealth=60.0)
    initial = PortfolioState.initial([100.0], cash=0.0)
    passive = evaluate_policy(
        model,
        initial,
        NoDefensePolicy(),
        sampler,
        horizon=1,
        n_paths=n_paths,
        seed=seed,
    )
    active = evaluate_policy(
        model,
        initial,
        FixedFractionLiquidationPolicy(0.5),
        sampler,
        horizon=1,
        n_paths=n_paths,
        seed=seed,
    )
    value = paired_control_value(active.ruined, passive.ruined)
    mechanism_pass = bool(
        np.array_equal(passive.shadow_ruined, active.shadow_ruined)
        and active.ruin_probability < passive.ruin_probability
        and value.absolute_risk_reduction > 0.0
        and active.ruin_confidence_interval[1] < passive.ruin_confidence_interval[0]
    )
    return {
        "n_paths": n_paths,
        "passive_failure_probability": passive.ruin_probability,
        "passive_interval": list(passive.ruin_confidence_interval),
        "active_failure_probability": active.ruin_probability,
        "active_interval": list(active.ruin_confidence_interval),
        "shadow_failure_probability_both_policies": active.shadow_ruin_probability,
        "paired_absolute_risk_reduction": value.absolute_risk_reduction,
        "common_random_numbers_pass": bool(
            np.array_equal(passive.shadow_ruined, active.shadow_ruined)
        ),
        "defense_mechanism_pass": mechanism_pass,
    }


def run_constructed_world_crucible(
    *, seed: int = 2026, n_paths: int = 20_000
) -> dict[str, Any]:
    """Run all proof-regression and mechanism worlds deterministically."""

    if n_paths <= 0:
        raise ValueError("n_paths must be positive")
    configuration = {"seed": int(seed), "n_paths": int(n_paths)}
    source_hasher = hashlib.sha256()
    package_root = Path(__file__).resolve().parent
    for source in sorted(package_root.glob("*.py"), key=lambda path: path.name):
        source_hasher.update(source.name.encode("utf-8"))
        source_hasher.update(b"\0")
        source_hasher.update(source.read_bytes())
        source_hasher.update(b"\0")
    configuration_hash = hashlib.sha256(
        json.dumps(configuration, sort_keys=True).encode("utf-8")
    ).hexdigest()
    result = {
        "artifact_schema_version": "constructed-worlds/1.0.0",
        "status": "synthetic_evidence_only",
        "seed": seed,
        "n_paths": n_paths,
        "implementation_sha256": source_hasher.hexdigest(),
        "configuration_sha256": configuration_hash,
        "runtime": {
            "python": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "byteorder": sys.byteorder,
        },
        "counterexample": _counterexample_world(),
        "strategic_control": _strategic_world(),
        "decorative_control": _decorative_control_world(),
        "frictionless_shadow_reduction": _frictionless_shadow_reduction_world(
            seed, n_paths
        ),
        "robust_model_error": _robust_model_error_world(),
        "route_topology": _route_world(),
        "margin_liquidity_feedback": _feedback_world(),
        "monte_carlo": _monte_carlo_world(seed, n_paths),
    }
    result["all_implemented_regressions_pass"] = all(
        (
            result["counterexample"]["mechanism_pass"],
            result["strategic_control"]["mechanism_pass"],
            result["decorative_control"]["abstention_pass"],
            result["frictionless_shadow_reduction"]["accounting_reduction_pass"],
            result["robust_model_error"]["model_error_pass"],
            result["route_topology"]["route_feasibility_pass"],
            result["margin_liquidity_feedback"]["feedback_mechanism_pass"],
            result["monte_carlo"]["defense_mechanism_pass"],
        )
    )
    return result
