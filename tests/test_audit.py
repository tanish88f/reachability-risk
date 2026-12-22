from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest

from reachability_risk import (
    AUDIT_SCHEMA_VERSION,
    AuditValidationError,
    audit_validation_errors,
    validate_audit_contract,
)


ROOT = Path(__file__).resolve().parents[1]


def _common(status: str) -> dict[str, object]:
    return {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "audit_id": "audit-001",
        "as_of": "2026-07-19T09:00:00Z",
        "horizon_days": 30,
        "decision_step_count": 120,
        "model_version": "1.2.3",
        "scenario_set_hash": "ab" * 32,
        "status": status,
        "failure_definition": {
            "event": "enforced wealth reaches the survival threshold",
            "threshold": 50.0,
            "threshold_inclusive": True,
            "hard_constraints": [
                "survival",
                "margin",
                "funding",
                "collateral",
                "redemption",
                "leverage",
                "mandate_lower",
                "mandate_upper",
                "cash",
            ],
            "grace_period_steps": 0,
            "enforcement_timing": "initial, pre-trade, and post-shock",
        },
        "base_currency": "GBP",
        "amount_units": "millions_of_base_currency",
        "policy_class": "robust_non_anticipating_markov",
        "ambiguity_convention": "rectangular_policy_then_nature",
        "nominal_model_in_ambiguity_set": True,
        "passive_policy_in_nominal_policy_class": True,
        "warnings": [],
    }


def _uncertainty(
    target: str = "robust_min_failure_probability",
    lower: float = 0.1,
    upper: float = 0.3,
) -> dict[str, object]:
    return {
        "method": "stationary bootstrap plus model envelope",
        "target_metric": target,
        "lower": lower,
        "upper": upper,
        "dominant_sources": ["haircut dynamics"],
    }


def _ok() -> dict[str, object]:
    document = _common("ok")
    document.update(
        {
            "passive_failure_probability": 0.4,
            "nominal_min_failure_probability": 0.15,
            "robust_min_failure_probability": 0.2,
            "robust_defense_success_probability": 0.8,
            "binding_constraints": [],
            "critical_bottlenecks": [],
            "passive_policy": {
                "id": "hold",
                "version": "1.0.0",
                "specification_hash": "cd" * 32,
                "description": "Hold the reference risky book.",
            },
            "policy_actions": [
                {
                    "time_index": 0,
                    "policy_node_id": "t0-current-state",
                    "observed_state_key": "current-audit-state",
                    "action_group_id": "prefund-001",
                    "leg_id": "cash-leg",
                    "action_type": "cash_reserve",
                    "action": "pre-fund collateral",
                    "instrument_or_route_id": "gbp-cash",
                    "direction": "reserve",
                    "amount": 10.0,
                    "settlement_deadline_steps": 0,
                    "expected_cost": 0.1,
                    "worst_case_cost": 0.3,
                    "capacity_fraction": 0.2,
                    "invalid_when": [],
                }
            ],
            "uncertainty": _uncertainty(),
        }
    )
    return document


def _sensitivity() -> dict[str, object]:
    document = _common("sensitivity_only")
    document["ambiguity_convention"] = "sensitivity_envelope"
    document.update(
        {
            "passive_policy": {
                "id": "hold",
                "version": "1.0.0",
                "specification_hash": "cd" * 32,
                "description": "Hold the reference risky book.",
            },
            "probability_bounds": {
                "passive_failure": {"lower": 0.3, "upper": 0.5},
                "nominal_min_failure": {"lower": 0.08, "upper": 0.18},
                "robust_min_failure": {"lower": 0.1, "upper": 0.3},
                "robust_defense_success": {"lower": 0.7, "upper": 0.9},
            },
            "uncertainty": _uncertainty(),
        }
    )
    return document


def _refused() -> dict[str, object]:
    document = _common("refused")
    document["policy_class"] = "none"
    document["ambiguity_convention"] = "not_applicable"
    document["nominal_model_in_ambiguity_set"] = False
    document["passive_policy_in_nominal_policy_class"] = False
    document["refusal_reasons"] = [
        "scenario provenance is missing",
        "liquidity capacity cannot be bounded",
    ]
    return document


@pytest.mark.parametrize("factory", [_ok, _sensitivity, _refused])
def test_all_three_status_contracts_pass_semantic_validation(factory) -> None:
    document = factory()
    before = deepcopy(document)
    validate_audit_contract(document)
    assert document == before
    assert audit_validation_errors(document) == ()


def test_repository_example_is_canonical_sensitivity_only_without_point_advice() -> (
    None
):
    document = json.loads((ROOT / "examples" / "audit.example.json").read_text())
    validate_audit_contract(document)
    assert document["status"] == "sensitivity_only"
    assert "robust_min_failure_probability" not in document
    assert "policy_actions" not in document


def test_json_schema_is_valid_and_accepts_canonical_statuses() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((ROOT / "schemas" / "audit.schema.json").read_text())
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(
        schema, format_checker=jsonschema.FormatChecker()
    )
    for document in (_ok(), _sensitivity(), _refused()):
        validator.validate(document)
    status_constants = {
        branch["properties"]["status"]["const"] for branch in schema["oneOf"]
    }
    assert status_constants == {"ok", "sensitivity_only", "refused"}


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda d: d.__setitem__("robust_min_failure_probability", 1.01),
            r"must lie in \[0, 1\]",
        ),
        (
            lambda d: d.__setitem__("robust_defense_success_probability", 0.79),
            "must equal 1 - robust_min_failure_probability",
        ),
        (
            lambda d: d["uncertainty"].update({"lower": 0.3, "upper": 0.1}),
            "lower cannot exceed",
        ),
        (
            lambda d: d["policy_actions"][0].update(
                {"expected_cost": 0.4, "worst_case_cost": 0.2}
            ),
            "worst_case_cost cannot be below expected_cost",
        ),
        (
            lambda d: d.pop("policy_actions"),
            "policy_actions is required when status='ok'",
        ),
        (
            lambda d: d.__setitem__("schema_version", "2.0.0"),
            "schema_version must equal",
        ),
    ],
)
def test_point_audit_rejects_invalid_probabilities_actions_and_version(
    mutation, message: str
) -> None:
    document = _ok()
    mutation(document)
    with pytest.raises(AuditValidationError, match=message):
        validate_audit_contract(document)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda d: d["probability_bounds"]["robust_min_failure"].update(
                {"lower": 0.4, "upper": 0.2}
            ),
            "lower cannot exceed",
        ),
        (
            lambda d: d["probability_bounds"].__setitem__(
                "robust_defense_success", {"lower": 0.8, "upper": 0.9}
            ),
            "endpoint-reversed complement",
        ),
        (
            lambda d: d.pop("probability_bounds"),
            "probability_bounds is required when status='sensitivity_only'",
        ),
        (
            lambda d: d.__setitem__("robust_min_failure_probability", 0.2),
            "point probabilities are forbidden",
        ),
        (
            lambda d: d["uncertainty"].update({"lower": 0.15, "upper": 0.25}),
            "must contain the target probability bounds",
        ),
    ],
)
def test_sensitivity_audit_rejects_incoherent_bounds(mutation, message: str) -> None:
    document = _sensitivity()
    mutation(document)
    with pytest.raises(AuditValidationError, match=message):
        validate_audit_contract(document)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda d: d.__setitem__("refusal_reasons", []),
            "refusal_reasons must be nonempty",
        ),
        (
            lambda d: d.__setitem__("passive_failure_probability", 0.4),
            "refused audits cannot contain probabilities",
        ),
        (
            lambda d: d.__setitem__("policy_actions", _ok()["policy_actions"]),
            "refused audits cannot contain probabilities",
        ),
        (
            lambda d: d.__setitem__("policy_class", "open_loop"),
            "policy_class must be 'none'",
        ),
        (
            lambda d: d.__setitem__("ambiguity_convention", "none"),
            "ambiguity_convention must be 'not_applicable'",
        ),
        (
            lambda d: d.__setitem__("nominal_model_in_ambiguity_set", True),
            "must be false when ambiguity is not_applicable",
        ),
        (
            lambda d: d.__setitem__("passive_policy_in_nominal_policy_class", True),
            "must be false when policy_class is none",
        ),
    ],
)
def test_refused_audit_cannot_smuggle_estimates_or_recommendations(
    mutation, message: str
) -> None:
    document = _refused()
    mutation(document)
    with pytest.raises(AuditValidationError, match=message):
        validate_audit_contract(document)


@pytest.mark.parametrize(
    "field",
    [
        "failure_definition",
        "base_currency",
        "amount_units",
        "policy_class",
        "ambiguity_convention",
    ],
)
def test_canonical_semantics_are_mandatory(field: str) -> None:
    document = _ok()
    document.pop(field)
    with pytest.raises(AuditValidationError, match=f"{field} is required"):
        validate_audit_contract(document)


def test_validator_aggregates_multiple_failures() -> None:
    document = _ok()
    document["base_currency"] = "gbp"
    document["as_of"] = "not-a-date"
    document["robust_defense_success_probability"] = True
    document["unexpected"] = 1

    errors = audit_validation_errors(document)

    assert len(errors) >= 4
    assert any("base_currency" in error for error in errors)
    assert any("unknown top-level" in error for error in errors)
    with pytest.raises(AuditValidationError) as raised:
        validate_audit_contract(document)
    assert raised.value.errors == errors


def test_probability_tolerance_cannot_disable_semantic_checks() -> None:
    document = _ok()
    document["robust_defense_success_probability"] = 0.0

    with pytest.raises(ValueError, match=r"\[0, 1e-6\]"):
        validate_audit_contract(document, probability_tolerance=1.0)


def test_policy_and_ambiguity_conventions_must_be_compatible() -> None:
    document = _ok()
    document["policy_class"] = "open_loop"

    with pytest.raises(AuditValidationError, match="requires policy_class"):
        validate_audit_contract(document)


def test_action_index_uses_decision_grid_not_calendar_days() -> None:
    document = _ok()
    document["policy_actions"][0]["time_index"] = 119
    validate_audit_contract(document)

    document["policy_actions"][0]["time_index"] = 120
    with pytest.raises(AuditValidationError, match="decision_step_count"):
        validate_audit_contract(document)


def test_failure_constraint_ids_are_unique_and_canonical() -> None:
    document = _ok()
    document["failure_definition"]["hard_constraints"] = [
        "survival",
        "banana",
        "survival",
    ]

    errors = audit_validation_errors(document)

    assert any("must be unique" in error for error in errors)
    assert any("unknown IDs" in error for error in errors)


def test_attribution_point_must_lie_in_probability_effect_interval() -> None:
    document = _ok()
    document["binding_constraints"] = [
        {
            "id": "margin",
            "label": "margin",
            "marginal_effect": 0.9,
            "sensitivity_low": 0.1,
            "sensitivity_high": 0.2,
        }
    ]

    with pytest.raises(AuditValidationError, match="must lie inside"):
        validate_audit_contract(document)


def test_declared_nominal_and_passive_inclusions_activate_value_ordering() -> None:
    document = _ok()
    document["nominal_min_failure_probability"] = 0.9

    errors = audit_validation_errors(document)

    assert any("cannot exceed robust" in error for error in errors)
    assert any("cannot exceed passive" in error for error in errors)


def test_declared_inclusions_reject_disjoint_reversed_sensitivity_ranges() -> None:
    document = _sensitivity()
    document["probability_bounds"]["nominal_min_failure"] = {
        "lower": 0.8,
        "upper": 0.9,
    }
    document["probability_bounds"]["robust_min_failure"] = {
        "lower": 0.1,
        "upper": 0.2,
    }
    document["probability_bounds"]["robust_defense_success"] = {
        "lower": 0.8,
        "upper": 0.9,
    }
    document["probability_bounds"]["passive_failure"] = {
        "lower": 0.05,
        "upper": 0.1,
    }
    document["uncertainty"].update({"lower": 0.1, "upper": 0.2})

    errors = audit_validation_errors(document)

    assert any("entirely above robust" in error for error in errors)
    assert any("entirely above passive" in error for error in errors)


def test_no_ambiguity_means_singleton_nominal_robust_value() -> None:
    document = _ok()
    document["ambiguity_convention"] = "none"
    document["policy_class"] = "non_anticipating_markov"
    document["nominal_model_in_ambiguity_set"] = True

    errors = audit_validation_errors(document)

    assert any("must be equal" in error for error in errors)

    document["robust_min_failure_probability"] = document[
        "nominal_min_failure_probability"
    ]
    document["robust_defense_success_probability"] = (
        1.0 - document["robust_min_failure_probability"]
    )
    assert audit_validation_errors(document) == ()


@pytest.mark.parametrize(
    "field",
    ["status", "amount_units", "policy_class", "ambiguity_convention"],
)
def test_unhashable_enum_values_return_errors_instead_of_crashing(field: str) -> None:
    document = _ok()
    document[field] = []

    errors = audit_validation_errors(document)

    assert any(field in error for error in errors)
