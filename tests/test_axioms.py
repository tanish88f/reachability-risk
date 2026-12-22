"""The axiom probe must find violations that exist and none that do not."""

from __future__ import annotations

import pytest

from reachability_risk.axioms import (
    MergerCase,
    cash_invariance_bound,
    merger_subadditivity,
    mixture_axioms,
    monotonicity_in_resources,
    scale_invariance,
)


def _coordinates(state):
    return None if state[0] < 0 else tuple(state)


def _grid(function, size: int = 7):
    """A one-axis value surface built from an explicit function of the index."""

    return {(index, 0): float(function(index)) for index in range(size)}


def test_monotonicity_detects_a_genuine_reversal():
    decreasing = _grid(lambda i: 1.0 - i / 10.0)
    holds = monotonicity_in_resources(
        decreasing, coordinates=_coordinates, resource_axes=(0,)
    )
    assert holds.holds
    assert holds.worst_violation == 0.0
    assert holds.comparisons == 6

    broken = dict(decreasing)
    broken[(3, 0)] = 0.05
    fails = monotonicity_in_resources(
        broken, coordinates=_coordinates, resource_axes=(0,)
    )
    assert not fails.holds
    # Index 3 is depressed to 0.05, so the step from 3 to 4 climbs back to 0.6.
    assert fails.worst_violation == pytest.approx(0.55, abs=1e-9)


def test_monotonicity_ignores_states_the_mapping_excludes():
    values = {(-1, 0): 1.0, (0, 0): 0.5, (1, 0): 0.4}
    finding = monotonicity_in_resources(
        values, coordinates=_coordinates, resource_axes=(0,)
    )
    assert finding.holds
    assert finding.comparisons == 1


def test_mixture_axioms_pass_on_a_convex_surface():
    convex = _grid(lambda i: (i - 3.0) ** 2 / 10.0, size=9)
    convexity, quasi = mixture_axioms(convex, coordinates=_coordinates, mixed_axes=(0,))
    assert convexity.holds
    assert quasi.holds
    assert convexity.comparisons > 0


def test_mixture_axioms_detect_a_concave_surface():
    concave = _grid(lambda i: -((i - 3.0) ** 2) / 10.0, size=9)
    convexity, _ = mixture_axioms(concave, coordinates=_coordinates, mixed_axes=(0,))
    assert not convexity.holds
    assert convexity.worst_violation > 0.0


def test_mixture_axioms_detect_a_quasi_convexity_failure():
    """A dip between two high points: the midpoint beats neither endpoint."""

    values = {(0, 0): 0.10, (1, 0): 0.90, (2, 0): 0.20}
    convexity, quasi = mixture_axioms(values, coordinates=_coordinates, mixed_axes=(0,))
    assert not quasi.holds
    assert quasi.worst_violation == pytest.approx(0.70, abs=1e-9)
    assert not convexity.holds
    assert convexity.worst_violation == pytest.approx(0.75, abs=1e-9)


def test_mixture_only_compares_states_that_share_the_fixed_axes():
    values = {(0, 0): 0.1, (2, 0): 0.1, (1, 0): 0.9, (0, 1): 0.0, (2, 1): 0.0}
    _, quasi = mixture_axioms(values, coordinates=_coordinates, mixed_axes=(0,))
    # Only the pair on the first fixed axis has a solved midpoint.
    assert quasi.comparisons == 1


def test_cash_invariance_always_fails_and_reports_a_spread():
    values = _grid(lambda i: max(1.0 - 0.5 * i, 0.0), size=5)
    finding = cash_invariance_bound(
        values, coordinates=_coordinates, resource_axis=0, resource_step=0.5
    )
    assert not finding.holds
    # Sensitivity is 1.0 where the surface falls and 0.0 once it is floored.
    assert finding.worst_violation == pytest.approx(1.0, abs=1e-9)


def test_scale_invariance_reports_exact_agreement_and_disagreement():
    assert scale_invariance(0.25, 0.25, factor=3.0).holds
    broken = scale_invariance(0.25, 0.30, factor=3.0)
    assert not broken.holds
    assert broken.worst_violation == pytest.approx(0.05)


def test_merger_search_reports_the_worst_case_not_the_first():
    cases = [
        MergerCase(label="benign", weight=0.5, left=0.4, right=0.2, merged=0.25),
        MergerCase(label="worst", weight=0.5, left=0.4, right=0.2, merged=0.45),
    ]
    convexity, quasi = merger_subadditivity(cases)
    assert not convexity.holds
    assert not quasi.holds
    assert convexity.worst_violation == pytest.approx(0.15)
    assert quasi.worst_violation == pytest.approx(0.05)
    assert "worst" in quasi.witness
    assert convexity.comparisons == 2


def test_merger_search_can_pass():
    cases = [MergerCase(label="ok", weight=0.5, left=0.4, right=0.2, merged=0.28)]
    convexity, quasi = merger_subadditivity(cases)
    # 0.28 is below both the 0.30 average and the 0.40 worse component.
    assert convexity.holds
    assert quasi.holds

    marginal = [MergerCase(label="mid", weight=0.5, left=0.4, right=0.2, merged=0.35)]
    convexity, quasi = merger_subadditivity(marginal)
    assert not convexity.holds
    assert quasi.holds


def test_merger_search_requires_a_case():
    with pytest.raises(ValueError):
        merger_subadditivity([])
