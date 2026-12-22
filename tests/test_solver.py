from __future__ import annotations

import numpy as np
import pytest

from reachability_risk import (
    ConstraintSet,
    DecisionContext,
    DefenseAction,
    EnforcedWealthModel,
    FiniteStateReachabilityProblem,
    FixedFractionLiquidationPolicy,
    GreedyFeasibilityPolicy,
    IIDScenarioEnvironment,
    LiquiditySpec,
    MarketOutcome,
    NoDefensePolicy,
    PortfolioState,
    ScheduledPolicy,
    StateFeedbackPolicy,
    evaluate_policy,
    paired_control_value,
    solve_finite_horizon_reachability,
)


def _context(constraints: ConstraintSet) -> DecisionContext:
    n = constraints.n_assets
    return DecisionContext(
        liquidity=LiquiditySpec(
            dollar_depth=np.full(n, 10_000.0),
            half_spread_bps=np.zeros(n),
            impact_coefficient=np.zeros(n),
        ),
        constraints=constraints,
    )


def test_exact_dynamic_programming_minimizes_hitting_probability() -> None:
    states = ("safe", "fragile", "ruin")

    def actions(time: int, state: str) -> tuple[str, ...]:
        del time
        return ("hold", "hedge") if state != "ruin" else ()

    def transition(time: int, state: str, action: str) -> dict[str, float]:
        del time
        if state == "safe":
            return (
                {"safe": 0.4, "fragile": 0.6}
                if action == "hold"
                else {"safe": 0.9, "fragile": 0.1}
            )
        if state == "fragile":
            return (
                {"fragile": 0.2, "ruin": 0.8}
                if action == "hold"
                else {"safe": 0.8, "ruin": 0.2}
            )
        return {"ruin": 1.0}

    problem = FiniteStateReachabilityProblem(
        horizon=2,
        states=states,
        actions=actions,
        transition=transition,
        is_ruined=lambda state: state == "ruin",
    )
    solution = solve_finite_horizon_reachability(problem)

    assert solution.action("safe", 0) == "hedge"
    assert solution.action("fragile", 0) == "hedge"
    assert solution.ruin_probability("safe") == pytest.approx(0.02)
    assert solution.ruin_probability("fragile") == pytest.approx(0.2)
    assert solution.ruin_probability("ruin") == 1.0


def test_dynamic_programming_rejects_invalid_probability_kernel() -> None:
    problem = FiniteStateReachabilityProblem(
        horizon=1,
        states=("safe", "ruin"),
        actions=lambda time, state: ("hold",),
        transition=lambda time, state, action: {"safe": 0.8, "ruin": 0.3},
        is_ruined=lambda state: state == "ruin",
    )
    with pytest.raises(ValueError, match="sum to one"):
        solve_finite_horizon_reachability(problem)

    with pytest.raises(ValueError, match="1e-6"):
        FiniteStateReachabilityProblem(
            horizon=1,
            states=("safe", "ruin"),
            actions=lambda time, state: ("hold",),
            transition=lambda time, state, action: {"safe": 1.0},
            is_ruined=lambda state: state == "ruin",
            probability_tolerance=1.0,
        )


def test_near_unit_probability_mass_is_normalized_after_validation() -> None:
    problem = FiniteStateReachabilityProblem(
        horizon=1,
        states=("safe", "ruin"),
        actions=lambda time, state: ("hold",),
        transition=lambda time, state, action: {
            "safe": 0.49999975,
            "ruin": 0.49999975,
        },
        is_ruined=lambda state: state == "ruin",
        probability_tolerance=1e-6,
    )

    solution = solve_finite_horizon_reachability(problem)

    assert solution.ruin_probability("safe") == pytest.approx(0.5)


def test_time_dependent_failure_set_is_evaluated_at_terminal_time() -> None:
    problem = FiniteStateReachabilityProblem(
        horizon=1,
        states=("alive",),
        actions=lambda time, state: ("hold",),
        transition=lambda time, state, action: {"alive": 1.0},
        is_ruined=lambda state: False,
        is_ruined_at=lambda time, state: time >= 1,
    )

    solution = solve_finite_horizon_reachability(problem)

    assert solution.ruin_probability("alive") == 1.0


def test_reachability_monotonicity_and_zero_value_viability_regressions() -> None:
    def transition(time: int, state: str, action: str) -> dict[str, float]:
        del time
        if state == "ruin":
            return {"ruin": 1.0}
        probability = {"hold": 0.5, "hedge": 0.1, "immunize": 0.0}[action]
        return {"safe": 1.0 - probability, "ruin": probability}

    def problem(actions, horizon: int = 1):
        return FiniteStateReachabilityProblem(
            horizon=horizon,
            states=("safe", "ruin"),
            actions=lambda time, state: actions if state == "safe" else (),
            transition=transition,
            is_ruined=lambda state: state == "ruin",
        )

    restricted = solve_finite_horizon_reachability(problem(("hold",)))
    expanded = solve_finite_horizon_reachability(problem(("hold", "hedge", "immunize")))
    longer = solve_finite_horizon_reachability(problem(("hold",), horizon=2))

    assert expanded.ruin_probability("safe") <= restricted.ruin_probability("safe")
    assert expanded.ruin_probability("safe") == 0.0
    assert longer.ruin_probability("safe") >= restricted.ruin_probability("safe")

    narrow = FiniteStateReachabilityProblem(
        horizon=1,
        states=("safe", "fragile", "ruin"),
        actions=lambda time, state: ("hold",),
        transition=lambda time, state, action: {"fragile": 1.0},
        is_ruined=lambda state: state == "ruin",
    )
    broad = FiniteStateReachabilityProblem(
        horizon=1,
        states=("safe", "fragile", "ruin"),
        actions=lambda time, state: ("hold",),
        transition=lambda time, state, action: {"fragile": 1.0},
        is_ruined=lambda state: state in {"fragile", "ruin"},
    )
    assert solve_finite_horizon_reachability(broad).ruin_probability(
        "safe"
    ) >= solve_finite_horizon_reachability(narrow).ruin_probability("safe")


def test_seeded_monte_carlo_is_reproducible_and_values_active_defence() -> None:
    model = EnforcedWealthModel(survival_wealth=60.0)
    constraints = ConstraintSet.unconstrained(1)
    context = _context(constraints)
    sampler = IIDScenarioEnvironment(
        current_context=context,
        outcomes=(
            MarketOutcome(returns=[-0.5], next_regime="crisis"),
            MarketOutcome(returns=[0.0], next_regime="calm"),
        ),
        probabilities=(0.5, 0.5),
    )
    initial = PortfolioState.initial([100.0], cash=0.0)

    passive = evaluate_policy(
        model,
        initial,
        NoDefensePolicy(),
        sampler,
        horizon=1,
        n_paths=2_000,
        seed=2026,
    )
    active = evaluate_policy(
        model,
        initial,
        FixedFractionLiquidationPolicy(0.5),
        sampler,
        horizon=1,
        n_paths=2_000,
        seed=2026,
    )
    active_repeat = evaluate_policy(
        model,
        initial,
        FixedFractionLiquidationPolicy(0.5),
        sampler,
        horizon=1,
        n_paths=2_000,
        seed=2026,
    )

    assert 0.45 < passive.ruin_probability < 0.55
    assert passive.shadow_ruin_probability == passive.ruin_probability
    assert active.ruin_probability == 0.0
    assert active.shadow_ruin_probability == passive.shadow_ruin_probability
    assert np.array_equal(active.ruined, active_repeat.ruined)
    assert np.array_equal(
        active.final_enforced_wealth, active_repeat.final_enforced_wealth
    )
    control_value = paired_control_value(active.ruined, passive.ruined)
    assert control_value.absolute_risk_reduction == passive.ruin_probability


def test_reusing_seed_sequence_preserves_common_random_numbers() -> None:
    context = _context(ConstraintSet.unconstrained(1))
    environment = IIDScenarioEnvironment(
        current_context=context,
        outcomes=(MarketOutcome([-0.2]), MarketOutcome([0.1])),
        probabilities=(0.4, 0.6),
    )
    seed = np.random.SeedSequence(2026)
    arguments = (
        EnforcedWealthModel(0.0),
        PortfolioState.initial([100.0], cash=0.0),
        NoDefensePolicy(),
        environment,
    )

    first = evaluate_policy(*arguments, horizon=2, n_paths=200, seed=seed)
    second = evaluate_policy(*arguments, horizon=2, n_paths=200, seed=seed)

    assert np.array_equal(first.final_enforced_wealth, second.final_enforced_wealth)
    assert np.array_equal(first.final_shadow_wealth, second.final_shadow_wealth)


def test_shadow_tape_continues_after_early_enforced_ruin() -> None:
    constraints = ConstraintSet.unconstrained(1)
    context = DecisionContext(
        liquidity=LiquiditySpec(
            dollar_depth=[1_000.0],
            half_spread_bps=[5_000.0],
            impact_coefficient=[0.0],
        ),
        constraints=constraints,
    )

    class TimeOrderedEnvironment:
        def observe(self, time: int, state: PortfolioState) -> DecisionContext:
            del time, state
            return context

        def sample(self, rng, time, state, action) -> MarketOutcome:
            del rng, state, action
            return MarketOutcome([0.0] if time == 0 else [-0.5])

    evaluation = evaluate_policy(
        EnforcedWealthModel(survival_wealth=60.0),
        PortfolioState.initial([100.0], cash=0.0),
        FixedFractionLiquidationPolicy(1.0),
        TimeOrderedEnvironment(),
        horizon=2,
        n_paths=1,
        seed=0,
    )

    assert evaluation.ruined[0]
    assert evaluation.times_to_ruin[0] == 1.0
    assert evaluation.shadow_ruined[0]
    assert evaluation.final_shadow_wealth[0] == pytest.approx(50.0)


def test_time_zero_context_is_observed_once_per_path() -> None:
    context = _context(ConstraintSet.unconstrained(1))

    class CountingEnvironment:
        def __init__(self) -> None:
            self.calls: list[int] = []

        def observe(self, time: int, state: PortfolioState) -> DecisionContext:
            del state
            self.calls.append(time)
            return context

        def sample(self, rng, time, state, action) -> MarketOutcome:
            del rng, time, state, action
            return MarketOutcome([0.0])

    environment = CountingEnvironment()
    evaluate_policy(
        EnforcedWealthModel(0.0),
        PortfolioState.initial([100.0], cash=0.0),
        NoDefensePolicy(),
        environment,
        horizon=1,
        n_paths=1,
    )

    assert environment.calls == [0]


def test_initial_nonwealth_constraint_is_failure_at_time_zero() -> None:
    constraints = ConstraintSet(
        margin_rates=[0.0],
        collateral_haircuts=[0.0],
        collateral_eligible=[True],
        funding_limit=0.0,
        collateral_call=0.0,
        redemption_due=0.0,
        max_leverage=0.5,
        mandate_min_weights=[-np.inf],
        mandate_max_weights=[np.inf],
    )
    context = _context(constraints)
    environment = IIDScenarioEnvironment(
        current_context=context,
        outcomes=(MarketOutcome([0.0]),),
        probabilities=(1.0,),
    )
    evaluation = evaluate_policy(
        EnforcedWealthModel(0.0),
        PortfolioState.initial([100.0], cash=0.0),
        NoDefensePolicy(),
        environment,
        horizon=0,
        n_paths=1,
    )

    assert evaluation.ruin_probability == 1.0
    assert evaluation.times_to_ruin[0] == 0.0


def test_environment_samples_after_action_and_can_model_action_response() -> None:
    context = _context(ConstraintSet.unconstrained(1))

    class ActionResponseEnvironment:
        def observe(self, time: int, state: PortfolioState) -> DecisionContext:
            del time, state
            return context

        def sample(self, rng, time, state, action) -> MarketOutcome:
            del rng, time, state
            return MarketOutcome(
                [-0.5] if action.label == "hold" else [0.0],
                reference_returns=[-0.5],
            )

    passive = evaluate_policy(
        EnforcedWealthModel(60.0),
        PortfolioState.initial([100.0], cash=0.0),
        NoDefensePolicy(),
        ActionResponseEnvironment(),
        horizon=1,
        n_paths=1,
    )
    active = evaluate_policy(
        EnforcedWealthModel(60.0),
        PortfolioState.initial([100.0], cash=0.0),
        FixedFractionLiquidationPolicy(0.5),
        ActionResponseEnvironment(),
        horizon=1,
        n_paths=1,
    )

    assert passive.ruin_probability == 1.0
    assert active.ruin_probability == 0.0
    assert np.array_equal(passive.final_shadow_wealth, active.final_shadow_wealth)
    assert passive.shadow_ruin_probability == active.shadow_ruin_probability


def test_action_dependent_context_cannot_change_common_shadow_cash_tape() -> None:
    constraints = ConstraintSet.unconstrained(1)

    class StateResponsiveRateEnvironment:
        def observe(self, time: int, state: PortfolioState) -> DecisionContext:
            del time
            return DecisionContext(
                liquidity=LiquiditySpec(
                    dollar_depth=[10_000.0],
                    half_spread_bps=[0.0],
                    impact_coefficient=[0.0],
                ),
                constraints=constraints,
                cash_rate=float(state.positions[0] / 1_000.0),
            )

        def sample(self, rng, time, state, action) -> MarketOutcome:
            del rng, time, state, action
            return MarketOutcome(
                [0.0],
                reference_returns=[0.0],
                reference_redemption_due=0.0,
                reference_cash_rate=0.1,
                reference_funding_rate=0.1,
            )

    arguments = (
        EnforcedWealthModel(0.0),
        PortfolioState.initial([100.0], cash=100.0),
    )
    passive = evaluate_policy(
        *arguments,
        NoDefensePolicy(),
        StateResponsiveRateEnvironment(),
        horizon=2,
        n_paths=1,
    )
    active = evaluate_policy(
        *arguments,
        FixedFractionLiquidationPolicy(0.5),
        StateResponsiveRateEnvironment(),
        horizon=2,
        n_paths=1,
    )

    assert np.array_equal(passive.final_shadow_wealth, active.final_shadow_wealth)
    assert passive.final_shadow_wealth[0] == pytest.approx(221.0)


def test_greedy_feasibility_policy_finds_minimum_liquidation_on_grid() -> None:
    constraints = ConstraintSet(
        margin_rates=[0.0],
        collateral_haircuts=[0.0],
        collateral_eligible=[True],
        funding_limit=0.0,
        collateral_call=0.0,
        redemption_due=40.0,
        max_leverage=np.inf,
        mandate_min_weights=[-np.inf],
        mandate_max_weights=[np.inf],
    )
    context = _context(constraints)
    state = PortfolioState.initial([100.0], cash=0.0)
    policy = GreedyFeasibilityPolicy(
        EnforcedWealthModel(survival_wealth=50.0),
        liquidation_fractions=(0.0, 0.25, 0.5, 0.75, 1.0),
    )

    action = policy.select_action(state, context)

    assert action.trades[0] == pytest.approx(-50.0)
    assert action.label == "liquidate:0.5"


def test_greedy_policy_respects_configured_hard_constraint_set() -> None:
    constraints = ConstraintSet(
        margin_rates=[0.0],
        collateral_haircuts=[0.0],
        collateral_eligible=[True],
        funding_limit=np.inf,
        collateral_call=0.0,
        redemption_due=0.0,
        max_leverage=0.5,
        mandate_min_weights=[-np.inf],
        mandate_max_weights=[np.inf],
    )
    model = EnforcedWealthModel(
        survival_wealth=0.0,
        failure_constraints=frozenset({"survival"}),
    )
    policy = GreedyFeasibilityPolicy(model)

    action = policy.select_action(
        PortfolioState.initial([100.0], cash=0.0), _context(constraints)
    )

    assert action.label == "liquidate:0"
    assert action.trades[0] == 0.0


def test_diagnostic_violations_are_not_counted_as_failure_breaches() -> None:
    constraints = ConstraintSet(
        margin_rates=[0.0],
        collateral_haircuts=[0.0],
        collateral_eligible=[True],
        funding_limit=np.inf,
        collateral_call=0.0,
        redemption_due=50.0,
        max_leverage=0.5,
        mandate_min_weights=[-np.inf],
        mandate_max_weights=[np.inf],
    )
    environment = IIDScenarioEnvironment(
        current_context=_context(constraints),
        outcomes=(MarketOutcome([0.0]),),
        probabilities=(1.0,),
    )
    result = evaluate_policy(
        EnforcedWealthModel(0.0, failure_constraints=frozenset({"survival"})),
        PortfolioState.initial([100.0], cash=0.0),
        NoDefensePolicy(),
        environment,
        horizon=0,
        n_paths=1,
    )

    assert result.ruin_probability == 0.0
    assert dict(result.constraint_breach_counts) == {}


def test_policy_tables_and_evaluation_counts_are_immutable_snapshots() -> None:
    scheduled_source = {0: DefenseAction([0.0], label="original")}
    scheduled = ScheduledPolicy(scheduled_source)
    scheduled_source[0] = DefenseAction([-1.0], label="mutated")
    state = PortfolioState.initial([100.0], cash=0.0)
    context = _context(ConstraintSet.unconstrained(1))
    assert scheduled.select_action(state, context).label == "original"
    with pytest.raises(TypeError):
        scheduled.schedule[0] = DefenseAction([0.0])

    feedback_source = {(0, "state"): DefenseAction([0.0], label="feedback")}
    feedback = StateFeedbackPolicy(feedback_source, state_key=lambda state: "state")
    feedback_source.clear()
    assert feedback.select_action(state, context).label == "feedback"
    with pytest.raises(TypeError):
        feedback.action_table[(0, "state")] = DefenseAction([0.0])

    environment = IIDScenarioEnvironment(
        current_context=context,
        outcomes=(MarketOutcome([0.0]),),
        probabilities=(1.0,),
    )
    evaluation = evaluate_policy(
        EnforcedWealthModel(0.0),
        state,
        NoDefensePolicy(),
        environment,
        horizon=1,
        n_paths=1,
    )
    with pytest.raises(TypeError):
        evaluation.constraint_breach_counts["margin"] = 1
