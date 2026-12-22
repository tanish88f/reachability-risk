"""Canonical audit-contract semantics that JSON Schema cannot express alone."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
import math
from numbers import Real
import re
from typing import Any


AUDIT_SCHEMA_VERSION = "1.0.0"

AUDIT_STATUSES = frozenset({"ok", "sensitivity_only", "refused"})
AMOUNT_UNITS = frozenset(
    {
        "base_currency",
        "thousands_of_base_currency",
        "millions_of_base_currency",
        "fraction_of_nav",
        "percent_of_nav",
    }
)
POLICY_CLASSES = frozenset(
    {
        "open_loop",
        "non_anticipating_markov",
        "non_anticipating_history_dependent",
        "robust_non_anticipating_markov",
        "none",
    }
)
AMBIGUITY_CONVENTIONS = frozenset(
    {
        "none",
        "rectangular_policy_then_nature",
        "nonrectangular_precommitted_nature",
        "sensitivity_envelope",
        "not_applicable",
    }
)
HARD_CONSTRAINT_IDS = frozenset(
    {
        "survival",
        "margin",
        "funding",
        "collateral",
        "redemption",
        "leverage",
        "mandate_lower",
        "mandate_upper",
        "cash",
    }
)

_POINT_PROBABILITY_FIELDS = (
    "passive_failure_probability",
    "nominal_min_failure_probability",
    "robust_min_failure_probability",
    "robust_defense_success_probability",
)
_BOUND_FIELDS = (
    "passive_failure",
    "nominal_min_failure",
    "robust_min_failure",
    "robust_defense_success",
)
_BOUND_FOR_POINT = {
    "passive_failure_probability": "passive_failure",
    "nominal_min_failure_probability": "nominal_min_failure",
    "robust_min_failure_probability": "robust_min_failure",
    "robust_defense_success_probability": "robust_defense_success",
}
_DERIVED_OUTPUT_FIELDS = frozenset(
    {
        *_POINT_PROBABILITY_FIELDS,
        "probability_bounds",
        "binding_constraints",
        "critical_bottlenecks",
        "passive_policy",
        "policy_actions",
        "uncertainty",
    }
)
_COMMON_REQUIRED = frozenset(
    {
        "schema_version",
        "audit_id",
        "as_of",
        "horizon_days",
        "decision_step_count",
        "model_version",
        "scenario_set_hash",
        "status",
        "failure_definition",
        "base_currency",
        "amount_units",
        "policy_class",
        "ambiguity_convention",
        "nominal_model_in_ambiguity_set",
        "passive_policy_in_nominal_policy_class",
        "warnings",
    }
)
_ALLOWED_TOP_LEVEL = (
    _COMMON_REQUIRED | _DERIVED_OUTPUT_FIELDS | frozenset({"refusal_reasons"})
)
_HEX_64 = re.compile(r"^[0-9a-fA-F]{64}$")
_CURRENCY = re.compile(r"^[A-Z]{3}$")


class AuditValidationError(ValueError):
    """Raised when a document violates canonical audit semantics."""

    def __init__(self, errors: Sequence[str]):
        self.errors = tuple(errors)
        message = "invalid enforced-wealth audit contract:\n- " + "\n- ".join(
            self.errors
        )
        super().__init__(message)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _check_probability(value: Any, path: str, errors: list[str]) -> float | None:
    if not _is_number(value):
        errors.append(f"{path} must be a finite number")
        return None
    probability = float(value)
    if not 0.0 <= probability <= 1.0:
        errors.append(f"{path} must lie in [0, 1]")
        return None
    return probability


def _check_nonempty_string(value: Any, path: str, errors: list[str]) -> None:
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{path} must be a nonempty string")


def _check_string_array(
    value: Any,
    path: str,
    errors: list[str],
    *,
    nonempty: bool = False,
) -> None:
    if not isinstance(value, list):
        errors.append(f"{path} must be an array")
        return
    if nonempty and not value:
        errors.append(f"{path} must be nonempty")
    for index, item in enumerate(value):
        _check_nonempty_string(item, f"{path}[{index}]", errors)


def _check_interval(
    value: Any, path: str, errors: list[str]
) -> tuple[float, float] | None:
    if not isinstance(value, Mapping):
        errors.append(f"{path} must be an object")
        return None
    unknown = set(value) - {"lower", "upper"}
    if unknown:
        errors.append(f"{path} has unknown fields: {sorted(unknown)}")
    for field in ("lower", "upper"):
        if field not in value:
            errors.append(f"{path}.{field} is required")
    if "lower" not in value or "upper" not in value:
        return None
    lower = _check_probability(value["lower"], f"{path}.lower", errors)
    upper = _check_probability(value["upper"], f"{path}.upper", errors)
    if lower is None or upper is None:
        return None
    if lower > upper:
        errors.append(f"{path}.lower cannot exceed {path}.upper")
        return None
    return lower, upper


def _check_probability_bounds(
    value: Any, errors: list[str]
) -> dict[str, tuple[float, float]]:
    if not isinstance(value, Mapping):
        errors.append("probability_bounds must be an object")
        return {}
    unknown = set(value) - set(_BOUND_FIELDS)
    if unknown:
        errors.append(f"probability_bounds has unknown fields: {sorted(unknown)}")
    bounds: dict[str, tuple[float, float]] = {}
    for field in _BOUND_FIELDS:
        if field not in value:
            errors.append(f"probability_bounds.{field} is required")
            continue
        checked = _check_interval(value[field], f"probability_bounds.{field}", errors)
        if checked is not None:
            bounds[field] = checked
    return bounds


def _check_failure_definition(value: Any, errors: list[str]) -> None:
    required = {
        "event",
        "threshold",
        "threshold_inclusive",
        "hard_constraints",
        "grace_period_steps",
        "enforcement_timing",
    }
    if not isinstance(value, Mapping):
        errors.append("failure_definition must be an object")
        return
    missing = required - set(value)
    unknown = set(value) - required
    for field in sorted(missing):
        errors.append(f"failure_definition.{field} is required")
    if unknown:
        errors.append(f"failure_definition has unknown fields: {sorted(unknown)}")
    if "event" in value:
        _check_nonempty_string(value["event"], "failure_definition.event", errors)
    if "threshold" in value and not _is_number(value["threshold"]):
        errors.append("failure_definition.threshold must be a finite number")
    if "threshold_inclusive" in value and not isinstance(
        value["threshold_inclusive"], bool
    ):
        errors.append("failure_definition.threshold_inclusive must be boolean")
    if "hard_constraints" in value:
        _check_string_array(
            value["hard_constraints"],
            "failure_definition.hard_constraints",
            errors,
            nonempty=True,
        )
        if (
            isinstance(value["hard_constraints"], list)
            and "survival" not in value["hard_constraints"]
        ):
            errors.append("failure_definition.hard_constraints must include 'survival'")
        if isinstance(value["hard_constraints"], list) and all(
            isinstance(identifier, str) for identifier in value["hard_constraints"]
        ):
            identifiers = value["hard_constraints"]
            if len(identifiers) != len(set(identifiers)):
                errors.append("failure_definition.hard_constraints must be unique")
            unknown_identifiers = set(identifiers) - HARD_CONSTRAINT_IDS
            if unknown_identifiers:
                errors.append(
                    "failure_definition.hard_constraints contains unknown IDs: "
                    f"{sorted(unknown_identifiers)}"
                )
    if "grace_period_steps" in value:
        grace = value["grace_period_steps"]
        if isinstance(grace, bool) or not isinstance(grace, int) or grace < 0:
            errors.append(
                "failure_definition.grace_period_steps must be a nonnegative integer"
            )
    if "enforcement_timing" in value:
        _check_nonempty_string(
            value["enforcement_timing"],
            "failure_definition.enforcement_timing",
            errors,
        )


def _check_attributions(value: Any, path: str, errors: list[str]) -> None:
    if not isinstance(value, list):
        errors.append(f"{path} must be an array")
        return
    required = {"id", "label", "marginal_effect", "sensitivity_low", "sensitivity_high"}
    for index, item in enumerate(value):
        item_path = f"{path}[{index}]"
        if not isinstance(item, Mapping):
            errors.append(f"{item_path} must be an object")
            continue
        missing = required - set(item)
        unknown = set(item) - required
        for field in sorted(missing):
            errors.append(f"{item_path}.{field} is required")
        if unknown:
            errors.append(f"{item_path} has unknown fields: {sorted(unknown)}")
        for field in ("id", "label"):
            if field in item:
                _check_nonempty_string(item[field], f"{item_path}.{field}", errors)
        numeric: dict[str, float] = {}
        for field in ("marginal_effect", "sensitivity_low", "sensitivity_high"):
            if field in item:
                if not _is_number(item[field]):
                    errors.append(f"{item_path}.{field} must be a finite number")
                else:
                    numeric[field] = float(item[field])
                    if not -1.0 <= numeric[field] <= 1.0:
                        errors.append(
                            f"{item_path}.{field} must lie in [-1, 1] as a probability effect"
                        )
        if {
            "sensitivity_low",
            "sensitivity_high",
        }.issubset(numeric) and numeric["sensitivity_low"] > numeric[
            "sensitivity_high"
        ]:
            errors.append(f"{item_path}.sensitivity_low cannot exceed sensitivity_high")
        if {
            "marginal_effect",
            "sensitivity_low",
            "sensitivity_high",
        }.issubset(numeric) and not (
            numeric["sensitivity_low"]
            <= numeric["marginal_effect"]
            <= numeric["sensitivity_high"]
        ):
            errors.append(
                f"{item_path}.marginal_effect must lie inside its sensitivity interval"
            )


def _check_policy_actions(
    value: Any, decision_step_count: int | None, errors: list[str]
) -> None:
    if not isinstance(value, list):
        errors.append("policy_actions must be an array")
        return
    if not value:
        errors.append("policy_actions must contain at least one explicit action")
        return
    required = {
        "time_index",
        "policy_node_id",
        "observed_state_key",
        "action_group_id",
        "leg_id",
        "action_type",
        "action",
        "instrument_or_route_id",
        "direction",
        "amount",
        "settlement_deadline_steps",
        "expected_cost",
        "worst_case_cost",
        "capacity_fraction",
        "invalid_when",
    }
    seen_legs: set[tuple[str, str, str]] = set()
    action_types = {
        "trade",
        "hedge",
        "funding",
        "collateral_transfer",
        "redemption_management",
        "cash_reserve",
        "hold",
        "other",
    }
    directions = {"increase", "decrease", "transfer", "reserve", "hold"}
    for index, item in enumerate(value):
        path = f"policy_actions[{index}]"
        if not isinstance(item, Mapping):
            errors.append(f"{path} must be an object")
            continue
        missing = required - set(item)
        unknown = set(item) - required
        for field in sorted(missing):
            errors.append(f"{path}.{field} is required")
        if unknown:
            errors.append(f"{path} has unknown fields: {sorted(unknown)}")
        if "time_index" in item:
            time = item["time_index"]
            if isinstance(time, bool) or not isinstance(time, int) or time < 0:
                errors.append(f"{path}.time_index must be a nonnegative integer")
            elif decision_step_count is not None and time >= decision_step_count:
                errors.append(
                    f"{path}.time_index must be less than decision_step_count"
                )
        for field in (
            "policy_node_id",
            "observed_state_key",
            "action_group_id",
            "leg_id",
            "action",
            "instrument_or_route_id",
        ):
            if field in item:
                _check_nonempty_string(item[field], f"{path}.{field}", errors)
        if all(
            isinstance(item.get(field), str)
            for field in ("policy_node_id", "action_group_id", "leg_id")
        ):
            leg_key = (
                item["policy_node_id"],
                item["action_group_id"],
                item["leg_id"],
            )
            if leg_key in seen_legs:
                errors.append(f"{path} duplicates a policy/action/leg identifier")
            seen_legs.add(leg_key)
        if "action_type" in item and (
            not isinstance(item["action_type"], str)
            or item["action_type"] not in action_types
        ):
            errors.append(f"{path}.action_type is not canonical")
        if "direction" in item and (
            not isinstance(item["direction"], str)
            or item["direction"] not in directions
        ):
            errors.append(f"{path}.direction is not canonical")
        if "settlement_deadline_steps" in item:
            deadline = item["settlement_deadline_steps"]
            if (
                isinstance(deadline, bool)
                or not isinstance(deadline, int)
                or deadline < 0
            ):
                errors.append(
                    f"{path}.settlement_deadline_steps must be a nonnegative integer"
                )
        numbers: dict[str, float] = {}
        for field in (
            "amount",
            "expected_cost",
            "worst_case_cost",
            "capacity_fraction",
        ):
            if field in item:
                if not _is_number(item[field]):
                    errors.append(f"{path}.{field} must be a finite number")
                else:
                    numbers[field] = float(item[field])
        for field in ("amount", "expected_cost", "worst_case_cost"):
            if field in numbers and numbers[field] < 0.0:
                errors.append(f"{path}.{field} must be nonnegative")
        if (
            "capacity_fraction" in numbers
            and not 0.0 <= numbers["capacity_fraction"] <= 1.0
        ):
            errors.append(f"{path}.capacity_fraction must lie in [0, 1]")
        if {
            "expected_cost",
            "worst_case_cost",
        }.issubset(numbers) and numbers["worst_case_cost"] < numbers["expected_cost"]:
            errors.append(f"{path}.worst_case_cost cannot be below expected_cost")
        if "invalid_when" in item:
            _check_string_array(item["invalid_when"], f"{path}.invalid_when", errors)


def _check_uncertainty(
    value: Any, errors: list[str]
) -> tuple[str, float, float] | None:
    required = {"method", "target_metric", "lower", "upper", "dominant_sources"}
    if not isinstance(value, Mapping):
        errors.append("uncertainty must be an object")
        return None
    missing = required - set(value)
    unknown = set(value) - required
    for field in sorted(missing):
        errors.append(f"uncertainty.{field} is required")
    if unknown:
        errors.append(f"uncertainty has unknown fields: {sorted(unknown)}")
    if "method" in value:
        _check_nonempty_string(value["method"], "uncertainty.method", errors)
    target = value.get("target_metric")
    if target not in _POINT_PROBABILITY_FIELDS:
        errors.append(
            "uncertainty.target_metric must name a canonical probability metric"
        )
    if "dominant_sources" in value:
        _check_string_array(
            value["dominant_sources"], "uncertainty.dominant_sources", errors
        )
    if "lower" not in value or "upper" not in value:
        return None
    interval = _check_interval(
        {"lower": value["lower"], "upper": value["upper"]},
        "uncertainty",
        errors,
    )
    if interval is None or target not in _POINT_PROBABILITY_FIELDS:
        return None
    return str(target), interval[0], interval[1]


def _check_passive_policy(value: Any, errors: list[str]) -> None:
    required = {"id", "version", "specification_hash", "description"}
    if not isinstance(value, Mapping):
        errors.append("passive_policy must be an object")
        return
    missing = required - set(value)
    unknown = set(value) - required
    for field in sorted(missing):
        errors.append(f"passive_policy.{field} is required")
    if unknown:
        errors.append(f"passive_policy has unknown fields: {sorted(unknown)}")
    for field in ("id", "version", "description"):
        if field in value:
            _check_nonempty_string(value[field], f"passive_policy.{field}", errors)
    if "specification_hash" in value:
        specification_hash = value["specification_hash"]
        if (
            not isinstance(specification_hash, str)
            or _HEX_64.fullmatch(specification_hash) is None
        ):
            errors.append(
                "passive_policy.specification_hash must be exactly 64 hexadecimal characters"
            )


def audit_validation_errors(
    document: Mapping[str, Any] | Any,
    *,
    probability_tolerance: float = 1e-9,
) -> tuple[str, ...]:
    """Return every detected schema-level and cross-field semantic violation.

    This is intentionally dependency-free.  It mirrors the mandatory JSON
    Schema surface and adds identities/ordering rules that Draft 2020-12 cannot
    conveniently encode.  It does not mutate ``document``.
    """

    tolerance = float(probability_tolerance)
    if not math.isfinite(tolerance) or not 0.0 <= tolerance <= 1e-6:
        raise ValueError("probability_tolerance must be finite and lie in [0, 1e-6]")
    if not isinstance(document, Mapping):
        return ("audit document must be an object",)

    errors: list[str] = []
    keys = set(document)
    for field in sorted(_COMMON_REQUIRED - keys):
        errors.append(f"{field} is required")
    unknown = keys - _ALLOWED_TOP_LEVEL
    if unknown:
        errors.append(f"unknown top-level fields: {sorted(unknown)}")

    if (
        "schema_version" in document
        and document["schema_version"] != AUDIT_SCHEMA_VERSION
    ):
        errors.append(f"schema_version must equal {AUDIT_SCHEMA_VERSION!r}")
    for field in ("audit_id", "model_version"):
        if field in document:
            _check_nonempty_string(document[field], field, errors)
    if "as_of" in document:
        value = document["as_of"]
        if not isinstance(value, str):
            errors.append("as_of must be an RFC-3339 date-time string")
        else:
            try:
                parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
                if parsed.tzinfo is None:
                    errors.append("as_of must include a timezone offset")
            except ValueError:
                errors.append("as_of must be a valid RFC-3339 date-time")
    if "horizon_days" in document:
        raw_horizon = document["horizon_days"]
        if (
            isinstance(raw_horizon, bool)
            or not isinstance(raw_horizon, int)
            or raw_horizon < 1
        ):
            errors.append("horizon_days must be a positive integer")
    decision_steps: int | None = None
    if "decision_step_count" in document:
        raw_steps = document["decision_step_count"]
        if (
            isinstance(raw_steps, bool)
            or not isinstance(raw_steps, int)
            or raw_steps < 1
        ):
            errors.append("decision_step_count must be a positive integer")
        else:
            decision_steps = raw_steps
    if "scenario_set_hash" in document:
        scenario_hash = document["scenario_set_hash"]
        if (
            not isinstance(scenario_hash, str)
            or _HEX_64.fullmatch(scenario_hash) is None
        ):
            errors.append("scenario_set_hash must be exactly 64 hexadecimal characters")

    status = document.get("status")
    if not isinstance(status, str) or status not in AUDIT_STATUSES:
        errors.append(f"status must be one of {sorted(AUDIT_STATUSES)}")
    if "failure_definition" in document:
        _check_failure_definition(document["failure_definition"], errors)
    if "base_currency" in document:
        currency = document["base_currency"]
        if not isinstance(currency, str) or _CURRENCY.fullmatch(currency) is None:
            errors.append("base_currency must be a three-letter uppercase code")
    if "amount_units" in document and (
        not isinstance(document["amount_units"], str)
        or document["amount_units"] not in AMOUNT_UNITS
    ):
        errors.append(f"amount_units must be one of {sorted(AMOUNT_UNITS)}")
    policy_class = document.get("policy_class")
    if "policy_class" in document and (
        not isinstance(policy_class, str) or policy_class not in POLICY_CLASSES
    ):
        errors.append(f"policy_class must be one of {sorted(POLICY_CLASSES)}")
    ambiguity = document.get("ambiguity_convention")
    if "ambiguity_convention" in document and (
        not isinstance(ambiguity, str) or ambiguity not in AMBIGUITY_CONVENTIONS
    ):
        errors.append(
            f"ambiguity_convention must be one of {sorted(AMBIGUITY_CONVENTIONS)}"
        )
    for field in (
        "nominal_model_in_ambiguity_set",
        "passive_policy_in_nominal_policy_class",
    ):
        if field in document and not isinstance(document[field], bool):
            errors.append(f"{field} must be boolean")
    if (
        policy_class == "robust_non_anticipating_markov"
        and isinstance(ambiguity, str)
        and ambiguity not in {"rectangular_policy_then_nature", "sensitivity_envelope"}
    ):
        errors.append(
            "robust_non_anticipating_markov requires a rectangular or sensitivity-envelope ambiguity convention"
        )
    if (
        ambiguity == "rectangular_policy_then_nature"
        and policy_class != "robust_non_anticipating_markov"
    ):
        errors.append(
            "rectangular_policy_then_nature requires policy_class='robust_non_anticipating_markov'"
        )
    if (
        ambiguity == "not_applicable"
        and document.get("nominal_model_in_ambiguity_set") is True
    ):
        errors.append(
            "nominal_model_in_ambiguity_set must be false when ambiguity is not_applicable"
        )
    if (
        ambiguity == "none"
        and document.get("nominal_model_in_ambiguity_set") is not True
    ):
        errors.append(
            "nominal_model_in_ambiguity_set must be true when ambiguity_convention is none"
        )
    if (
        policy_class == "none"
        and document.get("passive_policy_in_nominal_policy_class") is True
    ):
        errors.append(
            "passive_policy_in_nominal_policy_class must be false when policy_class is none"
        )
    if "warnings" in document:
        _check_string_array(document["warnings"], "warnings", errors)

    point_probabilities: dict[str, float] = {}
    for field in _POINT_PROBABILITY_FIELDS:
        if field in document:
            checked = _check_probability(document[field], field, errors)
            if checked is not None:
                point_probabilities[field] = checked
    bounds: dict[str, tuple[float, float]] = {}
    if "probability_bounds" in document:
        bounds = _check_probability_bounds(document["probability_bounds"], errors)
    if "binding_constraints" in document:
        _check_attributions(
            document["binding_constraints"], "binding_constraints", errors
        )
    if "critical_bottlenecks" in document:
        _check_attributions(
            document["critical_bottlenecks"], "critical_bottlenecks", errors
        )
    if "passive_policy" in document:
        _check_passive_policy(document["passive_policy"], errors)
    if "policy_actions" in document:
        _check_policy_actions(document["policy_actions"], decision_steps, errors)
    uncertainty = None
    if "uncertainty" in document:
        uncertainty = _check_uncertainty(document["uncertainty"], errors)

    if status == "ok":
        required = {
            *_POINT_PROBABILITY_FIELDS,
            "binding_constraints",
            "critical_bottlenecks",
            "passive_policy",
            "policy_actions",
            "uncertainty",
        }
        for field in sorted(required - keys):
            errors.append(f"{field} is required when status='ok'")
        if "refusal_reasons" in document:
            errors.append("refusal_reasons is forbidden when status='ok'")
        if "probability_bounds" in document:
            errors.append("probability_bounds is forbidden when status='ok'")
        if policy_class == "none":
            errors.append("policy_class cannot be 'none' when status='ok'")
        if ambiguity == "not_applicable":
            errors.append(
                "ambiguity_convention cannot be 'not_applicable' when status='ok'"
            )

    elif status == "sensitivity_only":
        for field in ("probability_bounds", "uncertainty", "passive_policy"):
            if field not in document:
                errors.append(f"{field} is required when status='sensitivity_only'")
        present_points = keys.intersection(_POINT_PROBABILITY_FIELDS)
        if present_points:
            errors.append(
                "point probabilities are forbidden when status='sensitivity_only'"
            )
        if "policy_actions" in document:
            errors.append("policy_actions is forbidden when status='sensitivity_only'")
        if "refusal_reasons" in document:
            errors.append("refusal_reasons is forbidden when status='sensitivity_only'")
        if policy_class == "none":
            errors.append(
                "policy_class cannot be 'none' when status='sensitivity_only'"
            )
        if ambiguity == "not_applicable":
            errors.append(
                "ambiguity_convention cannot be 'not_applicable' when status='sensitivity_only'"
            )

    elif status == "refused":
        reasons = document.get("refusal_reasons")
        if reasons is None:
            errors.append("refusal_reasons is required when status='refused'")
        else:
            _check_string_array(reasons, "refusal_reasons", errors, nonempty=True)
        forbidden = sorted(keys.intersection(_DERIVED_OUTPUT_FIELDS))
        if forbidden:
            errors.append(
                "refused audits cannot contain probabilities, recommendations, or derived outputs: "
                f"{forbidden}"
            )
        if policy_class != "none":
            errors.append("policy_class must be 'none' when status='refused'")
        if ambiguity != "not_applicable":
            errors.append(
                "ambiguity_convention must be 'not_applicable' when status='refused'"
            )

    # Point identity: optimal robust defence succeeds exactly when robust ruin
    # does not occur under the same event and horizon definition.
    if {
        "robust_min_failure_probability",
        "robust_defense_success_probability",
    }.issubset(point_probabilities):
        risk = point_probabilities["robust_min_failure_probability"]
        success = point_probabilities["robust_defense_success_probability"]
        if abs(success - (1.0 - risk)) > tolerance:
            errors.append(
                "robust_defense_success_probability must equal "
                "1 - robust_min_failure_probability"
            )

    if status == "ok" and document.get("nominal_model_in_ambiguity_set") is True:
        nominal = point_probabilities.get("nominal_min_failure_probability")
        robust = point_probabilities.get("robust_min_failure_probability")
        if nominal is not None and robust is not None and nominal > robust + tolerance:
            errors.append(
                "nominal_min_failure_probability cannot exceed robust_min_failure_probability when nominal_model_in_ambiguity_set is true"
            )
    if status == "ok" and ambiguity == "none":
        nominal = point_probabilities.get("nominal_min_failure_probability")
        robust = point_probabilities.get("robust_min_failure_probability")
        if (
            nominal is not None
            and robust is not None
            and abs(nominal - robust) > tolerance
        ):
            errors.append(
                "nominal and robust minimum failure probabilities must be equal when ambiguity_convention is none"
            )
    if (
        status == "ok"
        and document.get("passive_policy_in_nominal_policy_class") is True
    ):
        nominal = point_probabilities.get("nominal_min_failure_probability")
        passive = point_probabilities.get("passive_failure_probability")
        if (
            nominal is not None
            and passive is not None
            and nominal > passive + tolerance
        ):
            errors.append(
                "nominal_min_failure_probability cannot exceed passive_failure_probability when passive_policy_in_nominal_policy_class is true"
            )

    # Interval complementation reverses endpoints: S=[1-R_upper, 1-R_lower].
    if {"robust_min_failure", "robust_defense_success"}.issubset(bounds):
        risk_lower, risk_upper = bounds["robust_min_failure"]
        success_lower, success_upper = bounds["robust_defense_success"]
        if (
            abs(success_lower - (1.0 - risk_upper)) > tolerance
            or abs(success_upper - (1.0 - risk_lower)) > tolerance
        ):
            errors.append(
                "probability_bounds.robust_defense_success must be the endpoint-reversed complement of robust_min_failure"
            )

    # Sensitivity intervals may be unmatched envelopes, so endpointwise order
    # is not generally inferable.  But disjoint intervals in the wrong order
    # contradict a declared inclusion under every possible pairing.
    if (
        status == "sensitivity_only"
        and document.get("nominal_model_in_ambiguity_set") is True
        and {"nominal_min_failure", "robust_min_failure"}.issubset(bounds)
        and bounds["nominal_min_failure"][0]
        > bounds["robust_min_failure"][1] + tolerance
    ):
        errors.append(
            "nominal sensitivity bounds lie entirely above robust bounds despite declared nominal-model inclusion"
        )
    if (
        status == "sensitivity_only"
        and ambiguity == "none"
        and {"nominal_min_failure", "robust_min_failure"}.issubset(bounds)
        and (
            abs(bounds["nominal_min_failure"][0] - bounds["robust_min_failure"][0])
            > tolerance
            or abs(bounds["nominal_min_failure"][1] - bounds["robust_min_failure"][1])
            > tolerance
        )
    ):
        errors.append(
            "nominal and robust sensitivity bounds must be equal when ambiguity_convention is none"
        )
    if (
        status == "sensitivity_only"
        and document.get("passive_policy_in_nominal_policy_class") is True
        and {"nominal_min_failure", "passive_failure"}.issubset(bounds)
        and bounds["nominal_min_failure"][0] > bounds["passive_failure"][1] + tolerance
    ):
        errors.append(
            "nominal sensitivity bounds lie entirely above passive bounds despite declared passive-policy inclusion"
        )

    if uncertainty is not None:
        target, lower, upper = uncertainty
        point = point_probabilities.get(target)
        if point is not None and not lower - tolerance <= point <= upper + tolerance:
            errors.append("uncertainty interval must contain its target point estimate")
        bound_name = _BOUND_FOR_POINT[target]
        if status == "sensitivity_only" and bound_name in bounds:
            bound_lower, bound_upper = bounds[bound_name]
            if lower > bound_lower + tolerance or upper < bound_upper - tolerance:
                errors.append(
                    "uncertainty interval must contain the target probability bounds"
                )

    return tuple(errors)


def validate_audit_contract(
    document: Mapping[str, Any] | Any,
    *,
    probability_tolerance: float = 1e-9,
) -> None:
    """Raise :class:`AuditValidationError` unless ``document`` is canonical."""

    errors = audit_validation_errors(
        document, probability_tolerance=probability_tolerance
    )
    if errors:
        raise AuditValidationError(errors)
