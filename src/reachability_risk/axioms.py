"""Which axioms the enforced-ruin measure actually satisfies.

``NOVELTY_BOUNDARY.md`` §7.8 forbids claiming that the reported probability is a
coherent risk measure, on the general ground that an exit probability need not
satisfy cash invariance, convexity, subadditivity, or positive homogeneity.
That is a statement about what *may* fail.  This module establishes what does
fail, on the project's own models, with explicit numerical witnesses -- and what
holds, which is the more useful half.

The classical axioms are stated for a functional of a random loss in money
units.  The enforced-ruin value is a functional of a *state* and a *controlled
model*, and it returns a probability.  Restating the axioms honestly rather than
forcing the analogy:

* **Monotonicity in resources.** More posted collateral, weakly lower ruin. This
  is the axiom that survives, and it is the one an ordering needs.
* **Cash invariance.** ``rho(X + c) = rho(X) - c`` cannot hold for a quantity
  bounded in ``[0, 1]``. The probe reports how far from it the measure is, so the
  failure is quantified rather than asserted.
* **Scale invariance.** Multiplying the whole balance sheet -- collateral,
  routes, liability -- by a constant leaves ruin unchanged. This is the honest
  replacement for positive homogeneity, and unlike money-denominated VaR the
  measure has it exactly.
* **Convexity and quasi-convexity in the state.** Does pooling two balance
  sheets produce something no worse than the mixture, or than the worse of the
  two? This is the axiom with real consequences: if it fails, the measure can
  penalise a merger that genuinely diversifies, which is the defect that made
  VaR unacceptable for regulatory use.

Every search here is exhaustive over the solved grid rather than sampled, so a
reported "holds" means no violation exists in the model, not that none was found.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Hashable, Mapping, Sequence


@dataclass(frozen=True, slots=True)
class AxiomFinding:
    """Result of an exhaustive search for violations of one axiom."""

    axiom: str
    holds: bool
    worst_violation: float
    comparisons: int
    witness: str
    interpretation: str

    def as_dict(self) -> dict[str, object]:
        return {
            "axiom": self.axiom,
            "holds": self.holds,
            "worst_violation": self.worst_violation,
            "comparisons": self.comparisons,
            "witness": self.witness,
            "interpretation": self.interpretation,
        }


Coordinates = Callable[[Hashable], tuple[int, ...] | None]


def monotonicity_in_resources(
    values: Mapping[Hashable, float],
    *,
    coordinates: Coordinates,
    resource_axes: Sequence[int],
    tolerance: float = 1e-9,
) -> AxiomFinding:
    """More of any resource, holding the rest fixed, must not raise ruin.

    Checked one axis at a time between adjacent grid points, which is enough:
    monotonicity along every axis in every direction implies it for any
    coordinatewise-dominating pair.
    """

    indexed: dict[tuple[int, ...], float] = {}
    for state, value in values.items():
        key = coordinates(state)
        if key is not None:
            indexed[key] = float(value)

    worst = 0.0
    witness = "none"
    comparisons = 0
    for key, value in indexed.items():
        for axis in resource_axes:
            higher = list(key)
            higher[axis] += 1
            neighbour = indexed.get(tuple(higher))
            if neighbour is None:
                continue
            comparisons += 1
            violation = neighbour - value
            if violation > worst:
                worst = violation
                witness = f"axis {axis}: {key} -> {tuple(higher)} raises ruin by {violation:.6f}"
    return AxiomFinding(
        axiom="monotonicity in resources",
        holds=worst <= tolerance,
        worst_violation=worst,
        comparisons=comparisons,
        witness=witness,
        interpretation=(
            "Adding collateral, or cash already on its way, never raises modelled "
            "ruin. This is the axiom a cross-sectional ordering actually needs."
        ),
    )


def mixture_axioms(
    values: Mapping[Hashable, float],
    *,
    coordinates: Coordinates,
    mixed_axes: Sequence[int],
    tolerance: float = 1e-9,
) -> tuple[AxiomFinding, AxiomFinding]:
    """Exhaustive midpoint search for convexity and quasi-convexity.

    Only pairs whose coordinates share parity on every mixed axis are used, so
    the midpoint lands exactly on a solved grid point and no interpolation error
    can manufacture or hide a violation.  The grids concerned are linear in the
    underlying quantity, so an index midpoint is a genuine fifty-fifty pooling of
    two balance sheets.
    """

    indexed: dict[tuple[int, ...], float] = {}
    for state, value in values.items():
        key = coordinates(state)
        if key is not None:
            indexed[key] = float(value)
    keys = sorted(indexed)

    worst_convex = 0.0
    convex_witness = "none"
    worst_quasi = 0.0
    quasi_witness = "none"
    comparisons = 0

    for index, left in enumerate(keys):
        for right in keys[index + 1 :]:
            fixed_matches = all(
                left[axis] == right[axis]
                for axis in range(len(left))
                if axis not in set(mixed_axes)
            )
            if not fixed_matches:
                continue
            if any((left[axis] + right[axis]) % 2 for axis in mixed_axes):
                continue
            midpoint = list(left)
            for axis in mixed_axes:
                midpoint[axis] = (left[axis] + right[axis]) // 2
            middle = indexed.get(tuple(midpoint))
            if middle is None:
                continue
            comparisons += 1
            average = 0.5 * (indexed[left] + indexed[right])
            convex_gap = middle - average
            if convex_gap > worst_convex:
                worst_convex = convex_gap
                convex_witness = (
                    f"{left} and {right}: pooled {middle:.6f} exceeds the average "
                    f"{average:.6f} by {convex_gap:.6f}"
                )
            quasi_gap = middle - max(indexed[left], indexed[right])
            if quasi_gap > worst_quasi:
                worst_quasi = quasi_gap
                quasi_witness = (
                    f"{left} and {right}: pooled {middle:.6f} exceeds the worse "
                    f"component {max(indexed[left], indexed[right]):.6f}"
                )

    convexity = AxiomFinding(
        axiom="convexity in the state",
        holds=worst_convex <= tolerance,
        worst_violation=worst_convex,
        comparisons=comparisons,
        witness=convex_witness,
        interpretation=(
            "Whether an equal pooling of two balance sheets is no riskier than the "
            "average of their risks. A failure means the measure can charge for a "
            "merger that genuinely diversifies."
        ),
    )
    quasi = AxiomFinding(
        axiom="quasi-convexity in the state",
        holds=worst_quasi <= tolerance,
        worst_violation=worst_quasi,
        comparisons=comparisons,
        witness=quasi_witness,
        interpretation=(
            "The weaker and more consequential property: whether pooling can be "
            "worse than *both* components. A failure here would mean the measure "
            "rejects diversification outright."
        ),
    )
    return convexity, quasi


def cash_invariance_bound(
    values: Mapping[Hashable, float],
    *,
    coordinates: Coordinates,
    resource_axis: int,
    resource_step: float,
) -> AxiomFinding:
    """Quantify the failure of ``rho(X + c) = rho(X) - c``.

    A probability lives in ``[0, 1]``; a cash-invariant measure must move one for
    one with money.  The failure is therefore structural rather than incidental,
    and the useful output is its size: the marginal value of a unit of collateral
    ranges from nothing at all, where the scheme is already safe or already lost,
    to a large jump in the region where the boundary actually binds.  A
    translation axiom would have made that number a constant.
    """

    indexed: dict[tuple[int, ...], float] = {}
    for state, value in values.items():
        key = coordinates(state)
        if key is not None:
            indexed[key] = float(value)

    largest = 0.0
    smallest = float("inf")
    witness = "none"
    comparisons = 0
    for key, value in indexed.items():
        higher = list(key)
        higher[resource_axis] += 1
        neighbour = indexed.get(tuple(higher))
        if neighbour is None:
            continue
        comparisons += 1
        sensitivity = abs(value - neighbour) / resource_step
        if sensitivity > largest:
            largest = sensitivity
            witness = (
                f"marginal value of collateral ranges from 0 to {sensitivity:.4f} "
                f"per unit; the maximum is at {key}"
            )
        smallest = min(smallest, sensitivity)

    return AxiomFinding(
        axiom="cash invariance",
        holds=False,
        worst_violation=float(
            largest - (0.0 if smallest == float("inf") else smallest)
        ),
        comparisons=comparisons,
        witness=witness,
        interpretation=(
            "Cannot hold: the measure is a probability and cannot move one for one "
            "with money. The reported figure is the spread in the marginal value of "
            "collateral across the grid. A translation axiom would require that "
            "spread to be zero; here collateral is worth nothing in wide regions "
            "and worth a great deal in a narrow one."
        ),
    )


def scale_invariance(
    base_value: float, scaled_value: float, *, factor: float, tolerance: float = 1e-9
) -> AxiomFinding:
    """Multiplying the whole balance sheet must leave ruin unchanged.

    This is the honest replacement for positive homogeneity.  A money-denominated
    measure scales with the institution; a survival probability should not, and
    the difference is why the two cannot share an axiom list.
    """

    deviation = abs(base_value - scaled_value)
    return AxiomFinding(
        axiom="scale invariance",
        holds=deviation <= tolerance,
        worst_violation=float(deviation),
        comparisons=1,
        witness=(
            f"scaling every quantity by {factor} moved ruin from {base_value:.9f} "
            f"to {scaled_value:.9f}"
        ),
        interpretation=(
            "Positive homogeneity in money units is meaningless for a probability. "
            "The property that matters is that the measure is a pure function of "
            "balance-sheet structure and not of the institution's size."
        ),
    )


@dataclass(frozen=True, slots=True)
class MergerCase:
    """One re-solved pooling of two schemes."""

    label: str
    weight: float
    left: float
    right: float
    merged: float

    @property
    def convex_gap(self) -> float:
        return self.merged - (
            self.weight * self.left + (1.0 - self.weight) * self.right
        )

    @property
    def quasi_gap(self) -> float:
        return self.merged - max(self.left, self.right)


def merger_subadditivity(
    cases: Sequence[MergerCase], *, tolerance: float = 1e-9
) -> tuple[AxiomFinding, AxiomFinding]:
    """Search re-solved mergers for convexity and quasi-convexity violations.

    Unlike the midpoint search this re-solves the control problem for each merged
    entity, so the merged scheme's route topology is the *pooled* topology rather
    than a point on the original grid.  That distinction turns out to matter: a
    state midpoint holds route capacity fixed while a real merger adds it, and
    the two questions have different answers.  This is the version a supervisor
    would actually ask about.
    """

    if not cases:
        raise ValueError("at least one merger case is required")

    worst_convex = max(cases, key=lambda case: case.convex_gap)
    worst_quasi = max(cases, key=lambda case: case.quasi_gap)
    convexity = AxiomFinding(
        axiom="merger convexity",
        holds=worst_convex.convex_gap <= tolerance,
        worst_violation=float(worst_convex.convex_gap),
        comparisons=len(cases),
        witness=(
            f"{worst_convex.label} at weight {worst_convex.weight:.2f}: components "
            f"{worst_convex.left:.6f} and {worst_convex.right:.6f}, merged "
            f"{worst_convex.merged:.6f}"
        ),
        interpretation=(
            "Whether a pooled scheme is no riskier than the weighted average of "
            "its components' risks. A failure means the measure charges for a "
            "merger even when the merger genuinely pools liquidity."
        ),
    )
    quasi = AxiomFinding(
        axiom="merger quasi-convexity",
        holds=worst_quasi.quasi_gap <= tolerance,
        worst_violation=float(worst_quasi.quasi_gap),
        comparisons=len(cases),
        witness=(
            f"{worst_quasi.label} at weight {worst_quasi.weight:.2f}: components "
            f"{worst_quasi.left:.6f} and {worst_quasi.right:.6f}, merged "
            f"{worst_quasi.merged:.6f}"
        ),
        interpretation=(
            "The consequential property: whether pooling can be worse than *both* "
            "components. A failure would mean the measure rejects diversification "
            "outright, which is the defect that disqualified VaR for regulatory use."
        ),
    )
    return convexity, quasi
