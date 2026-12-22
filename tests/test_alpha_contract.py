"""The alpha pipeline must not weaken the frozen audit contract."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("pandas", reason="the alpha study needs the optional stack")
pytest.importorskip("scipy", reason="the alpha study needs the optional stack")

from reachability_risk.audit import AuditValidationError, validate_audit_contract
from reachability_risk.alpha.config import AlphaConfig
from reachability_risk.alpha.engine import EngineOutput
from reachability_risk.alpha.ledger import AuditLedger, verify_ledger
from reachability_risk.alpha.records import build_audit_document
from reachability_risk.alpha.signal import SignalDecision


def _engine_output(**overrides) -> EngineOutput:
    base = dict(
        cushion=1.0 / 3.0,
        maintenance_rate=0.18,
        regime=2,
        regime_volatility=(0.10, 0.18, 0.34),
        maintenance_rates=(0.06, 0.11, 0.21),
        passive_ruin=0.31,
        nominal_ruin=0.12,
        robust_ruin=0.21,
        recommended_retention=0.9,
        attribution={
            "margin_escalation": 0.08,
            "defense_capacity": 0.05,
            "active_defense": 0.19,
            "model_ambiguity": 0.09,
        },
        warnings=(),
    )
    base.update(overrides)
    return EngineOutput(**base)


def _decision(kind: str = "BUY_CONVEXITY") -> SignalDecision:
    return SignalDecision(
        decision=kind,
        gap=0.04,
        z_score=1.4,
        intensity=1.65,
        model_ruin=0.21,
        market_ruin=0.17,
        history_length=260,
    )


def _document(**kwargs):
    return build_audit_document(
        audit_id="alpha-test-0001",
        as_of="2020-03-20T21:00:00+00:00",
        config=AlphaConfig(),
        engine_output=kwargs.pop("engine_output", _engine_output()),
        scenario_set_hash="a" * 64,
        passive_policy_hash="b" * 64,
        decision=kwargs.pop("decision", _decision()),
        hedge_notional_fraction=1.65,
        hedge_premium_fraction=0.011,
        hedge_worst_case_fraction=0.02,
        **kwargs,
    )


def test_emitted_document_satisfies_the_canonical_contract():
    validate_audit_contract(_document())


def test_refused_engine_output_produces_a_refused_audit():
    output = _engine_output(
        refused=True,
        refusal_reasons=("initial cushion is not a positive finite number",),
        passive_ruin=float("nan"),
        nominal_ruin=float("nan"),
        robust_ruin=float("nan"),
        recommended_retention=float("nan"),
        attribution={},
    )
    document = _document(engine_output=output)
    validate_audit_contract(document)
    assert document["status"] == "refused"
    assert document["policy_class"] == "none"
    assert "robust_min_failure_probability" not in document


def test_document_preserves_the_ordering_invariants():
    document = _document()
    assert (
        document["nominal_min_failure_probability"]
        <= document["robust_min_failure_probability"]
    )
    assert (
        document["nominal_min_failure_probability"]
        <= document["passive_failure_probability"]
    )
    assert document["robust_defense_success_probability"] == pytest.approx(
        1.0 - document["robust_min_failure_probability"]
    )


def test_document_never_claims_objective_probability():
    warnings = " ".join(_document()["warnings"]).lower()
    assert "not objective frequencies" in warnings


def test_inverted_engine_values_are_repaired_not_smuggled_through():
    """A numerically inverted solve must still emit a contract-valid document."""

    output = _engine_output(passive_ruin=0.05, nominal_ruin=0.30, robust_ruin=0.20)
    validate_audit_contract(_document(engine_output=output))


def test_ledger_chains_validates_and_detects_tampering(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = AuditLedger(path)
    first = ledger.append(_document(), trade={"decision": "BUY_CONVEXITY"})
    second = ledger.append(_document(decision=_decision("HOLD")))
    assert second.previous_digest == first.digest()

    count, head = verify_ledger(path)
    assert count == 2
    assert head == ledger.head_digest

    lines = path.read_text(encoding="utf-8").splitlines()
    envelope = json.loads(lines[0])
    envelope["audit"]["robust_min_failure_probability"] = 0.99
    lines[0] = json.dumps(envelope, sort_keys=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises((ValueError, AuditValidationError)):
        verify_ledger(path)


def test_ledger_refuses_a_document_that_breaks_the_contract(tmp_path):
    ledger = AuditLedger(tmp_path / "ledger.jsonl")
    broken = dict(_document())
    broken["robust_defense_success_probability"] = 0.5
    with pytest.raises(AuditValidationError):
        ledger.append(broken)
    assert len(ledger) == 0
