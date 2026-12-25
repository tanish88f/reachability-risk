#!/usr/bin/env python3
"""Check properties of the controlled ruin probability on the solved pension model.

    python analysis/axiom_probe.py

An exhaustive search over the solved state grid of the multi-route pension model for
violations of monotonicity, convexity, quasi-convexity, scale invariance and merger
subadditivity, each reported with a numerical witness. "Holds" means that no violation
exists on this grid.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from typing import Sequence

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy", choices=("passive", "nominal", "robust"), default="robust"
    )
    parser.add_argument("--reports", type=Path, default=REPOSITORY_ROOT / "reports")
    arguments = parser.parse_args(argv)

    findings = run_probe(arguments.policy)
    for finding in findings:
        status = "holds" if finding.holds else "FAILS"
        print(
            f"{finding.axiom:32s} {status:6s} worst={finding.worst_violation:.6g}",
            flush=True,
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
    print(f"wrote {arguments.reports / 'axiom_probe.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
