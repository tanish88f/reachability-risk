"""A liability-driven pension scheme whose enforcement boundary is not a scalar.

The retail study in :mod:`reachability_risk.alpha` measured the value of active
reachability where the survival state collapses to one coordinate, and found it
to be zero.  This module builds the opposite case on purpose.

A hedged pension scheme owes variation margin when long gilt yields rise.  The
cash to meet it can come from several places, and the places differ in *when*
they deliver, not only in how much:

* repo against the gilt book settles next step;
* an outright gilt sale settles next step but permanently shrinks the collateral
  that backs future repo;
* listed equity settles next step at a wider spread;
* a pooled-fund redemption carries a notice period and settles two steps later;
* sponsor support cannot arrive inside a two-week horizon at all.

The consequence is that the survival state contains a *pipeline* -- cash already
requested but not yet arrived -- and cash in the pipeline does not pay today's
call.  Two schemes with identical total liquid assets and identical collateral
headroom therefore have different survival probabilities if their assets sit
behind different settlement lags.  That is the counterexample of ``THEORY.md``
§K2 written in the institutional structure of an actual pension scheme, and it
is the thing a scalar headroom statistic cannot represent.

Nothing here asserts that the difference is *large*.  Measuring it is the point.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from ..network import RouteEdge, TransformationNetwork


#: Basis-point value of one unit of hedged liability per unit of duration.
BASIS_POINT = 1.0e-4


@dataclass(frozen=True, slots=True)
class RouteSpec:
    """One liquidity route available to the scheme."""

    route_id: str
    source: str
    delay: int
    capacity_per_step: float
    unit_cost: float
    stress_capacity_multiplier: float
    stress_cost_multiplier: float
    consumes_collateral: bool = False

    def capacity(self, stressed: bool) -> float:
        multiplier = self.stress_capacity_multiplier if stressed else 1.0
        return float(self.capacity_per_step * multiplier)

    def cost(self, stressed: bool) -> float:
        multiplier = self.stress_cost_multiplier if stressed else 1.0
        return float(self.unit_cost * multiplier)


@dataclass(frozen=True, slots=True)
class LDIFundSpec:
    """A representative hedged scheme, measured in fractions of asset value.

    ``hedge_levels`` is the ladder of retained hedge ratios; dropping a rung is
    an immediate reduction in margin sensitivity bought with a transaction cost
    and a permanent loss of liability hedging.  The last rung is the mandate
    floor: a scheme allowed to abandon its hedge entirely has no survival
    problem, only a governance one.
    """

    name: str
    liability_duration: float = 20.0
    funding_ratio: float = 1.0
    initial_buffer: float = 0.06
    hedge_levels: tuple[float, ...] = (1.0, 0.8, 0.6)
    dehedge_cost: float = 0.004
    routes: tuple[RouteSpec, ...] = ()
    #: Tranche size drawn by a single route action, as a fraction of assets.
    tranche: float = 0.03

    @property
    def liability(self) -> float:
        if self.funding_ratio <= 0.0:
            raise ValueError("funding_ratio must be strictly positive")
        return 1.0 / self.funding_ratio

    def pv01(self, hedge_ratio: float) -> float:
        """Margin owed per basis point of yield rise, as a fraction of assets."""

        return float(
            hedge_ratio * self.liability_duration * self.liability * BASIS_POINT
        )

    def margin_call(self, hedge_ratio: float, yield_change_bp: float) -> float:
        """Cash owed over a step; negative means collateral is returned."""

        return float(self.pv01(hedge_ratio) * yield_change_bp)

    def yield_headroom_bp(self, buffer: float, hedge_ratio: float = 1.0) -> float:
        """Basis points of yield rise the posted buffer alone can absorb.

        This is the scheme's standard industry metric and the primary passive
        adversary in the kill test.
        """

        sensitivity = self.pv01(hedge_ratio)
        if sensitivity <= 0.0:
            return float("inf")
        return float(buffer / sensitivity)

    def liquid_assets(self, *, max_delay: int, stressed: bool) -> float:
        """Assets reachable within ``max_delay`` steps, net of nothing."""

        return float(
            sum(
                route.capacity(stressed)
                for route in self.routes
                if route.delay <= max_delay
            )
        )

    def network(self, *, stressed: bool, horizon: int) -> TransformationNetwork:
        """The declared route topology, with stress-scaled capacity and cost."""

        edges = [
            RouteEdge(
                route_id=route.route_id,
                source=route.source,
                target="collateral",
                capacity=route.capacity(stressed),
                unit_cost=route.cost(stressed),
                delay=route.delay,
            )
            for route in self.routes
            if route.delay <= horizon
        ]
        return TransformationNetwork(edges)

    def maximum_deliverable(self, *, stressed: bool, horizon: int) -> float:
        """Largest amount the route topology can deliver inside ``horizon``.

        Computed by the repository's own min-cost flow planner rather than by
        summing capacities, so route delays and the horizon interact exactly as
        the network says they do.
        """

        network = self.network(stressed=stressed, horizon=horizon)
        inventories = {
            route.source: route.capacity(stressed) * horizon
            for route in self.routes
            if route.delay <= horizon
        }
        if not inventories:
            return 0.0
        plan = network.plan(
            inventories,
            target="collateral",
            demand=sum(inventories.values()),
            horizon=horizon,
        )
        return float(plan.delivered)


@dataclass(frozen=True, slots=True)
class RouteAction:
    """A precomputed admissible defence, priced by the route network."""

    action_id: str
    label: str
    arrives_next_step: float
    arrives_in_two_steps: float
    immediate_cost: float
    hedge_rungs_dropped: int
    collateral_consumed: float
    route_ids: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_hold(self) -> bool:
        return (
            self.arrives_next_step == 0.0
            and self.arrives_in_two_steps == 0.0
            and self.hedge_rungs_dropped == 0
        )


def build_action_menu(spec: LDIFundSpec, *, stressed: bool) -> tuple[RouteAction, ...]:
    """Price one tranche through each route, and the de-hedging alternative.

    Each route action is validated against the min-cost flow planner: the amount
    recorded as arriving is what the network says can actually be delivered by
    that route's deadline, not the tranche the caller asked for.
    """

    actions: list[RouteAction] = [
        RouteAction(
            action_id="hold",
            label="post nothing beyond the existing buffer",
            arrives_next_step=0.0,
            arrives_in_two_steps=0.0,
            immediate_cost=0.0,
            hedge_rungs_dropped=0,
            collateral_consumed=0.0,
        )
    ]

    for route in spec.routes:
        if route.delay > 2:
            # Routes that cannot land inside the pipeline the state tracks are
            # inadmissible defences over this horizon.  Sponsor support is the
            # canonical case, and its exclusion is a finding rather than an
            # omission: a scheme cannot be rescued on a timescale it does not have.
            continue
        capacity = route.capacity(stressed)
        if capacity <= 0.0:
            continue
        network = TransformationNetwork(
            [
                RouteEdge(
                    route_id=route.route_id,
                    source=route.source,
                    target="collateral",
                    capacity=capacity,
                    unit_cost=route.cost(stressed),
                    delay=route.delay,
                )
            ]
        )
        requested = min(spec.tranche, capacity)
        plan = network.plan(
            {route.source: requested},
            target="collateral",
            demand=requested,
            horizon=route.delay,
        )
        delivered = float(plan.delivered)
        if delivered <= 0.0:
            continue
        cost = float(plan.total_cost)
        net = max(delivered - cost, 0.0)
        actions.append(
            RouteAction(
                action_id=route.route_id,
                label=f"draw {delivered:.3f} of assets through {route.route_id}",
                arrives_next_step=net if route.delay == 1 else 0.0,
                arrives_in_two_steps=net if route.delay == 2 else 0.0,
                immediate_cost=0.0,
                hedge_rungs_dropped=0,
                collateral_consumed=delivered if route.consumes_collateral else 0.0,
                route_ids=(route.route_id,),
            )
        )

    if len(spec.hedge_levels) > 1:
        actions.append(
            RouteAction(
                action_id="dehedge",
                label="reduce the liability hedge by one rung",
                arrives_next_step=0.0,
                arrives_in_two_steps=0.0,
                immediate_cost=spec.dehedge_cost,
                hedge_rungs_dropped=1,
                collateral_consumed=0.0,
            )
        )
    return tuple(actions)


def _routes(gilt_rich: bool) -> tuple[RouteSpec, ...]:
    """Two route topologies with the same total liquidity behind different lags."""

    # Total per-step liquidity is held identical across the two topologies at
    # 0.087 of assets.  Only the split between next-step and two-step settlement
    # differs, so every passive headroom statistic assigns them the same number
    # and only a model that carries the settlement lag can tell them apart.
    gilt_capacity = 0.040 if gilt_rich else 0.012
    pooled_capacity = 0.012 if gilt_rich else 0.054
    return (
        RouteSpec(
            route_id="gilt_repo",
            source="gilts",
            delay=1,
            capacity_per_step=gilt_capacity,
            unit_cost=0.004,
            # Repo capacity against gilts collapses when dealers widen haircuts,
            # which is the documented mechanism of the 2022 episode.
            stress_capacity_multiplier=0.45,
            stress_cost_multiplier=3.0,
        ),
        RouteSpec(
            route_id="gilt_sale",
            source="gilts",
            delay=1,
            capacity_per_step=gilt_capacity * 0.5,
            unit_cost=0.006,
            stress_capacity_multiplier=0.6,
            stress_cost_multiplier=4.0,
            # Flagged but not tracked: the reduced state does not carry the
            # shrinkage of the repo-eligible book that an outright sale causes.
            # The simplification understates the cost of this route and so
            # favours the active policy, which makes a negative result stronger
            # and a positive one weaker.
            consumes_collateral=True,
        ),
        RouteSpec(
            route_id="listed_equity_sale",
            source="listed",
            delay=1,
            capacity_per_step=0.015,
            unit_cost=0.003,
            stress_capacity_multiplier=0.8,
            stress_cost_multiplier=2.5,
        ),
        RouteSpec(
            route_id="pooled_redemption",
            source="pooled",
            delay=2,
            capacity_per_step=pooled_capacity,
            unit_cost=0.001,
            stress_capacity_multiplier=0.7,
            stress_cost_multiplier=2.0,
        ),
        RouteSpec(
            route_id="sponsor_call",
            source="sponsor",
            delay=4,
            capacity_per_step=0.050,
            unit_cost=0.0,
            stress_capacity_multiplier=1.0,
            stress_cost_multiplier=1.0,
        ),
    )


#: Collateral buffers evaluated at every date, as fractions of scheme assets.
#: Five levels rather than two because they are free: schemes that share a route
#: topology are read off one value function, so widening the cross-section costs
#: nothing and gives the within-date test real degrees of freedom.
BUFFER_LEVELS: tuple[float, ...] = (0.03, 0.05, 0.07, 0.09, 0.12)


def scheme_profiles() -> tuple[LDIFundSpec, ...]:
    """Ten schemes: two route topologies across five collateral buffers.

    At any fixed buffer the two topologies are the empirical instance of the
    insufficiency counterexample.  They hold the *same* total liquid assets and
    start from the *same* posted buffer, so every passive headroom statistic
    that ignores settlement timing assigns them the same number.  They differ
    only in how much of that liquidity sits behind a notice period, which is
    exactly the coordinate a scalar drops and the reachability value keeps.
    """

    return tuple(
        LDIFundSpec(
            name=f"{'gilt_rich' if gilt_rich else 'pooled_rich'}_{int(buffer * 1000):03d}",
            initial_buffer=buffer,
            routes=_routes(gilt_rich),
        )
        for gilt_rich in (True, False)
        for buffer in BUFFER_LEVELS
    )


def profile_summary(spec: LDIFundSpec) -> Mapping[str, float]:
    """Passive descriptors of a scheme, for the kill test's baseline."""

    return {
        "initial_buffer": spec.initial_buffer,
        "yield_headroom_bp": spec.yield_headroom_bp(spec.initial_buffer),
        "fast_liquidity": spec.liquid_assets(max_delay=1, stressed=False),
        "total_liquidity": spec.liquid_assets(max_delay=2, stressed=False),
        "fast_liquidity_stressed": spec.liquid_assets(max_delay=1, stressed=True),
        "total_liquidity_stressed": spec.liquid_assets(max_delay=2, stressed=True),
    }
