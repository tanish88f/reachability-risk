import json
import math
from pathlib import Path

import jsonschema

from reachability_risk.experiments import run_constructed_world_crucible


ROOT = Path(__file__).resolve().parents[1]


def _assert_close(a, b) -> None:
    """Equal up to the last bit or two of a float, which depends on the platform's math library."""
    if isinstance(b, dict):
        assert set(a) == set(b)
        for key in b:
            _assert_close(a[key], b[key])
    elif isinstance(b, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _assert_close(x, y)
    elif isinstance(b, float):
        assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15)
    else:
        assert a == b


def test_json_artifacts_parse_and_probability_identity_holds() -> None:
    schema = json.loads((ROOT / "schemas" / "audit.schema.json").read_text())
    example = json.loads((ROOT / "examples" / "audit.example.json").read_text())
    results = json.loads(
        (ROOT / "reports" / "constructed_world_results.json").read_text()
    )

    assert schema["$schema"].endswith("2020-12/schema")
    jsonschema.Draft202012Validator(schema).validate(example)
    assert example["status"] == "sensitivity_only"
    risk = example["probability_bounds"]["robust_min_failure"]
    success = example["probability_bounds"]["robust_defense_success"]
    assert 0.0 <= risk["lower"] <= risk["upper"] <= 1.0
    assert success["lower"] == 1.0 - risk["upper"]
    assert success["upper"] == 1.0 - risk["lower"]
    assert results["status"] == "synthetic_evidence_only"
    assert results["all_implemented_regressions_pass"]


def test_frozen_constructed_world_scientific_payload_exactly_reproduces() -> None:
    stored = json.loads(
        (ROOT / "reports" / "constructed_world_results.json").read_text()
    )
    regenerated = run_constructed_world_crucible(
        seed=stored["seed"], n_paths=stored["n_paths"]
    )

    expected_runtime_fields = {
        "python",
        "python_implementation",
        "numpy",
        "platform",
        "byteorder",
    }
    stored_runtime = stored.pop("runtime")
    regenerated_runtime = regenerated.pop("runtime")
    assert set(stored_runtime) == expected_runtime_fields
    assert set(regenerated_runtime) == expected_runtime_fields
    assert all(isinstance(value, str) and value for value in stored_runtime.values())
    assert all(
        isinstance(value, str) and value for value in regenerated_runtime.values()
    )
    _assert_close(regenerated, stored)
