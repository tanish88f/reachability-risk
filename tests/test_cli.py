from __future__ import annotations

import json
from pathlib import Path

from reachability_risk.cli import main


ROOT = Path(__file__).resolve().parents[1]


def test_validate_audit_cli_accepts_canonical_example(capsys) -> None:
    result = main(["validate-audit", str(ROOT / "examples" / "audit.example.json")])

    captured = capsys.readouterr()
    assert result == 0
    assert "valid audit contract v1.0.0" in captured.out
    assert captured.err == ""


def test_validate_audit_cli_refuses_semantically_invalid_document(
    tmp_path, capsys
) -> None:
    document = json.loads((ROOT / "examples" / "audit.example.json").read_text())
    document["probability_bounds"]["robust_defense_success"] = {
        "lower": 0.0,
        "upper": 0.1,
    }
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(document))

    result = main(["validate-audit", str(path)])

    captured = capsys.readouterr()
    assert result == 2
    assert "endpoint-reversed complement" in captured.err
