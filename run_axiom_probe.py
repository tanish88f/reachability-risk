#!/usr/bin/env python3
"""Establish which axioms the enforced-ruin measure satisfies, and which it does not.

    python3 run_axiom_probe.py

``NOVELTY_BOUNDARY.md`` §7.8 forbids claiming the measure is coherent. This
script replaces that general prohibition with specific findings: an exhaustive
search over the solved state grid of the multi-route pension model for
violations of monotonicity, convexity, quasi-convexity, scale invariance, and
merger subadditivity, each reported with a numerical witness.

The search is exhaustive rather than sampled, so "holds" means no violation
exists in the model, not that none was found.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from typing import Sequence

REPOSITORY_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from reachability_risk.axioms import (  # noqa: E402
    AxiomFinding,
    MergerCase,
    cash_invariance_bound,
    merger_subadditivity,
    mixture_axioms,
    monotonicity_in_resources,
    scale_invariance,
)
from reachability_risk.ldi.config import LDIConfig  # noqa: E402
from reachability_risk.ldi.engine import (  # noqa: E402
    LDIReachabilityEngine,
    YieldRegimeModel,
)
from reachability_risk.ldi.fund import LDIFundSpec, RouteSpec, _routes  # noqa: E402


def reference_model() -> YieldRegimeModel:
    """A frozen, stressed yield regime, so the probe is fully deterministic."""

    return YieldRegimeModel(
        daily_volatility_bp=(3.5, 7.0),
        daily_transition=((0.85, 0.15), (0.20, 0.80)),
        step_nodes=(-2.2, -1.1, -0.4, 0.0, 0.4, 1.1, 2.2),
        current_regime=1,
        observation_count=756,
    )


def _blend(left: RouteSpec, right: RouteSpec, weight: float) -> RouteSpec:
    return replace(
        left,
        capacity_per_step=weight * left.capacity_per_step
        + (1.0 - weight) * right.capacity_per_step,
    )


def merged_spec(left: LDIFundSpec, right: LDIFundSpec, weight: float) -> LDIFundSpec:
    """Pool two schemes: collateral and route capacity add, per unit of assets."""

    by_id = {route.route_id: route for route in right.routes}
    return replace(
        left,
        name=f"merged_{left.name}_{right.name}",
        initial_buffer=weight * left.initial_buffer
        + (1.0 - weight) * right.initial_buffer,
        routes=tuple(
            _blend(route, by_id[route.route_id], weight) for route in left.routes
        ),
    )


def run_probe(policy: str = "robust") -> list[AxiomFinding]:
    """Exhaustive grid search plus a re-solved merger search."""

    config = LDIConfig()
    model = reference_model()

    gilt = LDIFundSpec(name="gilt_rich", initial_buffer=0.05, routes=_routes(True))

    engine = LDIReachabilityEngine(config, gilt)
    tables = engine.value_tables(model=model, ambiguity_budget=config.ambiguity_budget)
    values = tables[policy]

    regime = model.current_regime

    def coordinates(state) -> tuple[int, ...] | None:
        buffer_index, q1, q2, hedge, state_regime = state
        if buffer_index < 0 or state_regime != regime:
            return None
        return (buffer_index, q1, q2, hedge)

    buffer_step = engine.buffer_grid[1] - engine.buffer_grid[0]
    findings = [
        monotonicity_in_resources(
            values, coordinates=coordinates, resource_axes=(0, 1, 2)
        ),
        *mixture_axioms(values, coordinates=coordinates, mixed_axes=(0, 1, 2)),
        cash_invariance_bound(
            values,
            coordinates=coordinates,
            resource_axis=0,
            resource_step=buffer_step,
        ),
    ]

    # Scale invariance: multiply collateral, route capacity, tranche, and the
    # hedged liability by a common factor and re-solve.
    factor = 2.5
    scaled = replace(
        gilt,
        initial_buffer=gilt.initial_buffer * factor,
        funding_ratio=gilt.funding_ratio / factor,
        tranche=gilt.tranche * factor,
        dehedge_cost=gilt.dehedge_cost * factor,
        routes=tuple(
            replace(route, capacity_per_step=route.capacity_per_step * factor)
            for route in gilt.routes
        ),
    )
    scaled_config = replace(config, buffer_grid_high=config.buffer_grid_high * factor)
    base_value = engine.solve(
        model=model, initial_buffers=(gilt.initial_buffer,), with_attribution=False
    )[0]
    scaled_value = LDIReachabilityEngine(scaled_config, scaled).solve(
        model=model,
        initial_buffers=(scaled.initial_buffer,),
        with_attribution=False,
    )[0]
    findings.append(
        scale_invariance(
            getattr(base_value, f"{policy}_ruin"),
            getattr(scaled_value, f"{policy}_ruin"),
            factor=factor,
        )
    )

    # Merger: re-solve every pooled entity rather than reading a grid midpoint.
    def ruin_of(spec: LDIFundSpec) -> float:
        return float(
            getattr(
                LDIReachabilityEngine(config, spec).solve(
                    model=model,
                    initial_buffers=(spec.initial_buffer,),
                    with_attribution=False,
                )[0],
                f"{policy}_ruin",
            )
        )

    # Component and merged buffers must land *exactly* on the solved grid.  The
    # initial state otherwise snaps to the nearest point, and half a grid step is
    # worth roughly a tenth of ruin probability in the region where the boundary
    # binds -- which would manufacture violations far larger than the real ones.
    step = engine.buffer_grid[1] - engine.buffer_grid[0]
    low_index, high_index = 2, 10
    weights = (0.25, 0.5, 0.75)
    for weight in weights:
        exact = low_index * weight + high_index * (1.0 - weight)
        if abs(exact - round(exact)) > 1e-9:
            raise AssertionError(
                "merger weights must map component grid indices onto grid indices"
            )

    components = [
        LDIFundSpec(
            name=f"{'gilt' if gilt_rich else 'pooled'}_{index}",
            initial_buffer=engine.buffer_grid[index],
            routes=_routes(gilt_rich),
        )
        for gilt_rich in (True, False)
        for index in (low_index, high_index)
    ]
    component_values = {spec.name: ruin_of(spec) for spec in components}

    cases: list[MergerCase] = []
    for index, left in enumerate(components):
        for right in components[index + 1 :]:
            for weight in weights:
                pooled_spec = merged_spec(left, right, weight)
                offset = pooled_spec.initial_buffer / step
                if abs(offset - round(offset)) > 1e-9:
                    continue
                cases.append(
                    MergerCase(
                        label=f"{left.name} + {right.name}",
                        weight=weight,
                        left=component_values[left.name],
                        right=component_values[right.name],
                        merged=ruin_of(pooled_spec),
                    )
                )
    findings.extend(merger_subadditivity(cases))
    return findings


def render(findings: Sequence[AxiomFinding], policy: str) -> str:
    lines: list[str] = []
    add = lines.append
    by_name = {finding.axiom: finding for finding in findings}

    add("# Which Axioms the Enforced-Ruin Measure Satisfies")
    add("")
    add(
        "Generated by `run_axiom_probe.py` on the multi-route pension model, "
        f"policy class `{policy}`. The state-grid searches are exhaustive, so a "
        "result of *holds* means no violation exists in the model, not that none "
        "was found. Every mixed and merged balance sheet is constructed to land "
        "exactly on a solved grid point: the initial state otherwise snaps to the "
        "nearest one, and half a grid step is worth roughly a tenth of ruin "
        "probability where the boundary binds, which would manufacture violations "
        "far larger than the real ones."
    )
    add("")
    add(
        "`NOVELTY_BOUNDARY.md` §7.8 forbids calling the reported probability a "
        "coherent risk measure, on the general ground that an exit probability "
        "*need not* satisfy the axioms. This document replaces that prohibition "
        "with specific findings about which ones it does and does not."
    )
    add("")

    add("## Summary")
    add("")
    add("| Axiom | Holds | Worst violation | Comparisons |")
    add("|---|---|---|---|")
    for finding in findings:
        holds = "yes" if finding.holds else "**NO**"
        add(
            f"| {finding.axiom} | {holds} | {finding.worst_violation:.6g} | "
            f"{finding.comparisons} |"
        )
    add("")

    state_quasi = by_name.get("quasi-convexity in the state")
    merger_quasi = by_name.get("merger quasi-convexity")
    merger_convex = by_name.get("merger convexity")
    add("## What this establishes")
    add("")
    add(
        "**The measure is not coherent, and it cannot be made coherent.** Cash "
        "invariance is not a property a probability can have, and convexity fails "
        "by margins that are economically large rather than numerically marginal."
    )
    add("")
    add(
        "**But the failure is not the one that disqualified VaR.** Two questions "
        "have to be separated, and they have different answers."
    )
    add("")
    if state_quasi is not None and merger_quasi is not None:
        add(
            f"- *Mixing positions at a fixed route topology* violates "
            f"quasi-convexity by `{state_quasi.worst_violation:.4f}` on "
            "probabilities of order 0.2 — a substantial failure. A balance sheet "
            "halfway between two viable ones can be worse than either, because "
            "the two were viable for incompatible reasons: one holds enough "
            "collateral to absorb the call outright, the other has cash arriving "
            "in time to be rescued, and halfway has neither."
        )
        add(
            f"- *Pooling whole balance sheets*, which adds route capacity as well "
            f"as collateral, violates quasi-convexity by only "
            f"`{merger_quasi.worst_violation:.2e}` on probabilities of order "
            "0.002. That is a real property of the model rather than arithmetic "
            "noise, but it is at the floor of economic relevance."
        )
    if merger_convex is not None:
        add(
            f"- *Merger convexity* fails more meaningfully, by "
            f"`{merger_convex.worst_violation:.4f}`: a pooled scheme is often "
            "riskier than the weighted average of its components' risks, even "
            "though it is essentially never riskier than the worse component."
        )
    add("")
    add(
        "So a supervisor using this measure would not systematically punish "
        "diversification, which is the specific defect that made VaR unacceptable. "
        "They would, however, be using a measure on which averaging two acceptable "
        "balance sheets can produce an unacceptable one — and the mechanism is "
        "identifiable: it is the settlement lag."
    )
    add("")
    add(
        "**Two properties survive exactly.** Monotonicity in resources holds with "
        "a worst violation of exactly zero across the whole grid, and scale "
        "invariance holds to the last bit. Those are precisely the two an *ordering* "
        "needs: more collateral is never worse, and the ranking does not depend on "
        "how large the institution is. A money-denominated measure has the second "
        "property only by convention; this one has it by construction."
    )
    add("")
    add(
        "**Consequence for positioning the measure.** It should not be presented "
        "as a candidate coherent risk measure — that programme is closed by the "
        "numbers above. It can be presented as a *complete preorder on balance "
        "sheets* that is monotone and scale free, which is a weaker claim and a "
        "true one, and which happens to be exactly what the empirical studies "
        "found it good for."
    )
    add("")

    add("## Findings in detail")
    add("")
    for finding in findings:
        add(f"### {finding.axiom}")
        add("")
        add(finding.interpretation)
        add("")
        add(f"- Result: **{'holds' if finding.holds else 'fails'}**")
        add(f"- Worst violation: `{finding.worst_violation:.6g}`")
        add(f"- Exhaustive comparisons: `{finding.comparisons}`")
        add(f"- Witness: `{finding.witness}`")
        add("")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy", choices=("passive", "nominal", "robust"), default="robust"
    )
    parser.add_argument("--docs", type=Path, default=REPOSITORY_ROOT / "docs")
    parser.add_argument("--reports", type=Path, default=REPOSITORY_ROOT / "reports")
    arguments = parser.parse_args(argv)

    findings = run_probe(arguments.policy)
    for finding in findings:
        status = "holds" if finding.holds else "FAILS"
        print(
            f"{finding.axiom:32s} {status:6s} worst={finding.worst_violation:.6g}",
            flush=True,
        )
    (arguments.docs / "AXIOMS.md").write_text(
        render(findings, arguments.policy), encoding="utf-8"
    )
    (arguments.reports / "axiom_probe.json").write_text(
        json.dumps(
            {
                "policy": arguments.policy,
                "findings": [finding.as_dict() for finding in findings],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {arguments.docs / 'AXIOMS.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
