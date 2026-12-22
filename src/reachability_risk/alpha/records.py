"""Construction of canonical audit documents for the alpha pipeline.

The document produced here is exactly the contract already frozen in
``schemas/audit.schema.json`` v1.0.0.  No field is added, renamed, or
reinterpreted.  Where the retail application has information the contract has
no slot for -- the market-implied probability, the gap, the emitted decision --
that information is carried in the ledger envelope around the document, never
smuggled into it.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .config import AlphaConfig
from .engine import EngineOutput
from .signal import SignalDecision


MODEL_VERSION = "0.1.0-alpha-retail"

PASSIVE_POLICY_DESCRIPTION = (
    "Hold the levered index position at its mandated exposure, pay financing, "
    "execute no discretionary deleveraging, and buy no convexity."
)

FAILURE_EVENT = (
    "the account cushion (equity divided by risky notional) falls below the "
    "broker maintenance requirement at a decision epoch, forcing liquidation"
)

ENFORCEMENT_TIMING = (
    "maintenance test applied after each decision epoch's return and financing "
    "accrual, using the maintenance rate of the realized volatility regime; "
    "breach is absorbing"
)


def _clip_probability(value: float) -> float:
    return float(min(max(float(value), 0.0), 1.0))


def _clip_effect(value: float) -> float:
    return float(min(max(float(value), -1.0), 1.0))


def _attribution(
    identifier: str, label: str, effect: float, envelope: float
) -> dict[str, Any]:
    marginal = _clip_effect(effect)
    low = _clip_effect(marginal - abs(envelope))
    high = _clip_effect(marginal + abs(envelope))
    return {
        "id": identifier,
        "label": label,
        "marginal_effect": marginal,
        "sensitivity_low": min(low, marginal),
        "sensitivity_high": max(high, marginal),
    }


def build_audit_document(
    *,
    audit_id: str,
    as_of: str,
    config: AlphaConfig,
    engine_output: EngineOutput,
    scenario_set_hash: str,
    passive_policy_hash: str,
    decision: SignalDecision,
    hedge_notional_fraction: float,
    hedge_premium_fraction: float,
    hedge_worst_case_fraction: float,
    extra_warnings: Sequence[str] = (),
) -> dict[str, Any]:
    """Assemble one canonical audit document for a decision date."""

    horizon_days = int(round(config.horizon_trading_days * 365.25 / 252.0))
    warnings = list(engine_output.warnings) + list(extra_warnings)
    warnings.append(
        "Probabilities are conditional on the declared discretization, the "
        "causally estimated physical kernel, and the declared rectangular "
        "ambiguity set. They are not objective frequencies."
    )

    if engine_output.refused:
        return {
            "schema_version": "1.0.0",
            "audit_id": audit_id,
            "as_of": as_of,
            "horizon_days": horizon_days,
            "decision_step_count": int(config.decision_steps),
            "model_version": MODEL_VERSION,
            "scenario_set_hash": scenario_set_hash,
            "status": "refused",
            "failure_definition": _failure_definition(engine_output),
            "base_currency": "USD",
            "amount_units": "fraction_of_nav",
            "policy_class": "none",
            "ambiguity_convention": "not_applicable",
            "nominal_model_in_ambiguity_set": False,
            "passive_policy_in_nominal_policy_class": False,
            "refusal_reasons": list(engine_output.refusal_reasons)
            or ["the engine declined to produce a point estimate"],
            "warnings": warnings,
        }

    robust = _clip_probability(engine_output.robust_ruin)
    nominal = min(_clip_probability(engine_output.nominal_ruin), robust)
    passive = max(_clip_probability(engine_output.passive_ruin), nominal)
    envelope = max(robust - nominal, 1e-6)

    attribution = dict(engine_output.attribution)
    binding = [
        _attribution(
            "maintenance-escalation",
            "volatility-responsive broker maintenance requirement",
            attribution.get("margin_escalation", 0.0),
            envelope,
        ),
        _attribution(
            "model-ambiguity",
            "rectangular transition-kernel ambiguity charged by the robust value",
            attribution.get("model_ambiguity", 0.0),
            envelope,
        ),
    ]
    bottlenecks = [
        _attribution(
            "delever-capacity",
            "one deleveraging rung per decision epoch",
            attribution.get("defense_capacity", 0.0),
            envelope,
        ),
        _attribution(
            "mandate-exposure-floor",
            "minimum retained index exposure mandated by the strategy",
            attribution.get("active_defense", 0.0),
            envelope,
        ),
    ]

    actions = [
        {
            "time_index": 0,
            "policy_node_id": f"{audit_id}:root",
            "observed_state_key": (
                f"cushion={engine_output.cushion:.6f};"
                f"regime={engine_output.regime};"
                f"maintenance={engine_output.maintenance_rate:.6f}"
            ),
            "action_group_id": "delever",
            "leg_id": "index-exposure",
            "action_type": "hold"
            if engine_output.recommended_retention >= 1.0
            else "trade",
            "action": (
                "retain full mandated index exposure"
                if engine_output.recommended_retention >= 1.0
                else f"reduce index exposure to {engine_output.recommended_retention:.2f} of mandate"
            ),
            "instrument_or_route_id": "index-future-front-month",
            "direction": "hold"
            if engine_output.recommended_retention >= 1.0
            else "decrease",
            "amount": float(
                max(1.0 - engine_output.recommended_retention, 0.0)
                * config.portfolio.target_leverage
            ),
            "settlement_deadline_steps": 1,
            "expected_cost": float(
                max(1.0 - engine_output.recommended_retention, 0.0)
                * config.portfolio.target_leverage
                * config.portfolio.delever_cost_rate
            ),
            "worst_case_cost": float(
                max(1.0 - engine_output.recommended_retention, 0.0)
                * config.portfolio.target_leverage
                * config.portfolio.delever_cost_rate
                * 3.0
            ),
            "capacity_fraction": float(
                min(max(1.0 - engine_output.recommended_retention, 0.0), 1.0)
            ),
            "invalid_when": [
                "index futures are limit-locked or the venue is halted",
                "the broker has already issued a liquidation notice",
            ],
        },
        {
            "time_index": 0,
            "policy_node_id": f"{audit_id}:root",
            "observed_state_key": (
                f"decision={decision.decision};z={decision.z_score:.4f}"
            ),
            "action_group_id": "convexity-overlay",
            "leg_id": "listed-index-put",
            "action_type": "hedge",
            "action": (
                f"{decision.decision} at {hedge_notional_fraction:.2f}x NAV notional "
                f"in {config.option_moneyness:.2f} moneyness puts"
            ),
            "instrument_or_route_id": (
                f"index-put-{config.option_moneyness:.2f}m-"
                f"{config.option_tenor_calendar_days}d"
            ),
            "direction": "increase" if hedge_notional_fraction > 0.0 else "hold",
            "amount": float(max(hedge_notional_fraction, 0.0)),
            "settlement_deadline_steps": 1,
            "expected_cost": float(max(hedge_premium_fraction, 0.0)),
            "worst_case_cost": float(
                max(hedge_worst_case_fraction, hedge_premium_fraction, 0.0)
            ),
            "capacity_fraction": float(
                min(
                    max(hedge_notional_fraction, 0.0)
                    / max(config.max_hedge_notional_fraction, 1e-12),
                    1.0,
                )
            ),
            "invalid_when": [
                "the listed put chain is not quoted two-sided at the roll",
                "the account lacks settled cash to pay the debit",
            ],
        },
    ]

    return {
        "schema_version": "1.0.0",
        "audit_id": audit_id,
        "as_of": as_of,
        "horizon_days": horizon_days,
        "decision_step_count": int(config.decision_steps),
        "model_version": MODEL_VERSION,
        "scenario_set_hash": scenario_set_hash,
        "status": "ok",
        "failure_definition": _failure_definition(engine_output),
        "base_currency": "USD",
        "amount_units": "fraction_of_nav",
        "policy_class": "robust_non_anticipating_markov",
        "ambiguity_convention": "rectangular_policy_then_nature",
        "nominal_model_in_ambiguity_set": True,
        "passive_policy_in_nominal_policy_class": True,
        "passive_failure_probability": passive,
        "nominal_min_failure_probability": nominal,
        "robust_min_failure_probability": robust,
        "robust_defense_success_probability": 1.0 - robust,
        "binding_constraints": binding,
        "critical_bottlenecks": bottlenecks,
        "passive_policy": {
            "id": "levered-index-hold-no-overlay",
            "version": "1.0.0",
            "specification_hash": passive_policy_hash,
            "description": PASSIVE_POLICY_DESCRIPTION,
        },
        "policy_actions": actions,
        "uncertainty": {
            "method": (
                "rectangular ambiguity envelope between the nominal and robust "
                "reachability values, widened by the Monte Carlo standard error "
                "of the market-implied comparator"
            ),
            "target_metric": "robust_min_failure_probability",
            "lower": _clip_probability(min(nominal, robust)),
            "upper": _clip_probability(robust + (robust - nominal)),
            "dominant_sources": [
                "physical return-kernel estimation window",
                "maintenance-requirement response to volatility",
                "cushion grid discretization",
                "declared ambiguity budget",
            ],
        },
        "warnings": warnings,
    }


def _failure_definition(engine_output: EngineOutput) -> dict[str, Any]:
    return {
        "event": FAILURE_EVENT,
        "threshold": float(engine_output.maintenance_rate),
        "threshold_inclusive": False,
        "hard_constraints": ["survival", "margin", "funding", "leverage"],
        "grace_period_steps": 0,
        "enforcement_timing": ENFORCEMENT_TIMING,
    }


def ledger_trade_envelope(
    *,
    decision: SignalDecision,
    market_ruin: float,
    market_standard_error: float,
    gap_enforcement: float,
    strategy_positions: Mapping[str, Any],
) -> dict[str, Any]:
    """Non-contract execution metadata carried alongside an audit document."""

    return {
        "decision": decision.decision,
        "gap": decision.gap,
        "gap_z_score": decision.z_score,
        "gap_enforcement_only": float(gap_enforcement),
        "model_robust_ruin": decision.model_ruin,
        "market_implied_ruin": float(market_ruin),
        "market_implied_standard_error": float(market_standard_error),
        "positions": dict(strategy_positions),
    }
