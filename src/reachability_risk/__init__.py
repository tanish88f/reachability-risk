"""Reachability Risk: survival of the enforced, not shadow, wealth process.

The package deliberately separates four layers:

* :mod:`reachability_risk.types` defines immutable balance-sheet inputs;
* :class:`EnforcedWealthModel` applies constraints and finite-liquidity costs;
* :func:`solve_finite_horizon_reachability` finds an exact optimal policy on a
  caller-supplied finite discretization; and
* :func:`evaluate_policy` audits a policy on seeded Monte Carlo paths.

It is a research kernel, not a claim that a particular discretization or
scenario law is empirically correct.
"""

from .audit import (
    AUDIT_SCHEMA_VERSION,
    AuditValidationError,
    audit_validation_errors,
    validate_audit_contract,
)
from .metrics import (
    PairedControlValue,
    RuinEstimate,
    conditional_value_at_risk,
    enforced_wealth_gap,
    estimate_ruin_probability,
    paired_control_value,
    wilson_interval,
)
from .attribution import ConstraintAttribution, exact_constraint_attribution
from .feedback import (
    MarginFlowEquilibriumAnalysis,
    MarginFlowFixedPoint,
    MarginFlowParameters,
    analyze_margin_flow_equilibria,
    solve_margin_flow_fixed_point,
)
from .network import RouteEdge, RoutePlan, TransformationNetwork
from .model import EnforcedWealthModel
from .policies import (
    DefensePolicy,
    FixedFractionLiquidationPolicy,
    GreedyFeasibilityPolicy,
    NoDefensePolicy,
    ScheduledPolicy,
    StateFeedbackPolicy,
    proportional_liquidation_actions,
)
from .solver import (
    DPSolution,
    FiniteStateReachabilityProblem,
    IIDScenarioEnvironment,
    ScenarioEnvironment,
    evaluate_policy,
    solve_finite_horizon_reachability,
)
from .robust import (
    RobustDPSolution,
    RobustFiniteStateReachabilityProblem,
    solve_robust_finite_horizon_reachability,
)
from .types import (
    ConstraintReport,
    ConstraintSet,
    DecisionContext,
    DefenseAction,
    LiquiditySpec,
    MarketOutcome,
    MarketStep,
    PolicyEvaluation,
    PortfolioState,
    TransitionResult,
)
from .verification import (
    ExhaustiveVerification,
    RobustExhaustiveVerification,
    verify_by_exhaustive_policy_enumeration,
    verify_robust_by_exhaustive_enumeration,
)

__all__ = [
    "AUDIT_SCHEMA_VERSION",
    "AuditValidationError",
    "ConstraintReport",
    "ConstraintAttribution",
    "ConstraintSet",
    "DPSolution",
    "DecisionContext",
    "DefenseAction",
    "DefensePolicy",
    "EnforcedWealthModel",
    "FiniteStateReachabilityProblem",
    "FixedFractionLiquidationPolicy",
    "GreedyFeasibilityPolicy",
    "ExhaustiveVerification",
    "IIDScenarioEnvironment",
    "LiquiditySpec",
    "MarketStep",
    "MarketOutcome",
    "MarginFlowFixedPoint",
    "MarginFlowEquilibriumAnalysis",
    "MarginFlowParameters",
    "NoDefensePolicy",
    "PairedControlValue",
    "PolicyEvaluation",
    "PortfolioState",
    "RuinEstimate",
    "RobustDPSolution",
    "RobustExhaustiveVerification",
    "RobustFiniteStateReachabilityProblem",
    "RouteEdge",
    "RoutePlan",
    "ScenarioEnvironment",
    "ScheduledPolicy",
    "StateFeedbackPolicy",
    "TransitionResult",
    "TransformationNetwork",
    "conditional_value_at_risk",
    "analyze_margin_flow_equilibria",
    "audit_validation_errors",
    "enforced_wealth_gap",
    "estimate_ruin_probability",
    "exact_constraint_attribution",
    "evaluate_policy",
    "paired_control_value",
    "proportional_liquidation_actions",
    "solve_finite_horizon_reachability",
    "solve_margin_flow_fixed_point",
    "solve_robust_finite_horizon_reachability",
    "verify_by_exhaustive_policy_enumeration",
    "verify_robust_by_exhaustive_enumeration",
    "validate_audit_contract",
    "wilson_interval",
]
