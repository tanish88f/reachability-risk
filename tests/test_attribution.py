import pytest

from reachability_risk.attribution import exact_constraint_attribution


def test_shapley_attribution_allocates_interaction_and_satisfies_efficiency() -> None:
    def risk(active: frozenset[str]) -> float:
        value = 0.10
        if "margin" in active:
            value += 0.10
        if "liquidity" in active:
            value += 0.20
        if {"margin", "liquidity"}.issubset(active):
            value += 0.30
        return value

    result = exact_constraint_attribution(("margin", "liquidity"), risk)

    assert result.full_risk == pytest.approx(0.70)
    assert result.unconstrained_risk == pytest.approx(0.10)
    assert result.total_constraint_effect == pytest.approx(0.60)
    assert result.leave_one_out_effects["margin"] == pytest.approx(0.40)
    assert result.leave_one_out_effects["liquidity"] == pytest.approx(0.50)
    assert result.shapley_effects["margin"] == pytest.approx(0.25)
    assert result.shapley_effects["liquidity"] == pytest.approx(0.35)
    assert result.efficiency_residual == pytest.approx(0.0)
    assert result.evaluated_subsets == 4


def test_attribution_rejects_nonprobability_output() -> None:
    with pytest.raises(ValueError, match="probabilities"):
        exact_constraint_attribution(("x",), lambda active: 2.0)
