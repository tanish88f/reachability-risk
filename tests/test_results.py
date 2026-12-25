"""The saved reports agree with the numbers in the paper."""
import json

import reproduce
import within_date_check


def test_saved_reports_match_the_paper():
    reproduce.FAILED.clear()
    reproduce.retail()
    reproduce.pension()
    reproduce.banks()
    assert reproduce.FAILED == []


def test_within_date_check_reproduces_the_saved_file():
    saved = json.loads((reproduce.ROOT / "reports" / "within_date_check.json").read_text(encoding="utf-8"))
    got = within_date_check.compute()
    for outcome, models in saved.items():
        for name, values in models.items():
            if name == "baseline_r2":
                assert abs(got[outcome][name] - values) < 1e-5
            else:
                assert abs(got[outcome][name]["delta_r2"] - values["delta_r2"]) < 1e-5
                assert abs(got[outcome][name]["t"] - values["t"]) < 1e-3


def test_adversary_moves_probability_and_never_lowers_ruin():
    """In the saved pension scheme the robust value is at least the nominal one."""
    mixes = json.loads((reproduce.ROOT / "reports" / "ldi_results.json").read_text(encoding="utf-8"))["counterexample"]
    for mix in mixes.values():
        assert mix["ldi_nominal_ruin"] <= mix["ldi_robust_ruin"] <= 1.0
        assert mix["ldi_nominal_ruin"] <= mix["ldi_passive_ruin"]
