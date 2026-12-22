from reachability_risk.experiments import run_constructed_world_crucible


def test_constructed_world_crucible_closes_synthetic_gates() -> None:
    result = run_constructed_world_crucible(seed=2026, n_paths=2_000)

    assert result["all_implemented_regressions_pass"]
    assert result["counterexample"]["with_liquidation_route"] == 0.0
    assert result["counterexample"]["without_liquidation_route"] == 1.0
    assert result["strategic_control"]["optimal_first_action"] == "prefund"
    assert result["robust_model_error"]["robust_action"] == "delever"
    assert result["decorative_control"]["abstention_pass"]
