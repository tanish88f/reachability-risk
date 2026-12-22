"""Capacity-, cost-, and delay-aware collateral transformation routes.

The implementation uses a time-expanded network and a successive shortest
augmenting-path min-cost-flow algorithm.  It is intentionally small and
auditable; route capacity is interpreted as per decision step.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import inf, isfinite
from types import MappingProxyType
from typing import Mapping, Sequence


@dataclass(frozen=True, slots=True)
class RouteEdge:
    """A directed transformation or liquidation route."""

    route_id: str
    source: str
    target: str
    capacity: float
    unit_cost: float
    delay: int = 1

    def __post_init__(self) -> None:
        if not self.route_id or not self.source or not self.target:
            raise ValueError("route_id, source, and target must be nonempty")
        if self.source == self.target:
            raise ValueError("a route must connect distinct nodes")
        capacity = float(self.capacity)
        cost = float(self.unit_cost)
        if not isfinite(capacity) or capacity < 0.0:
            raise ValueError("capacity must be finite and nonnegative")
        if not isfinite(cost) or cost < 0.0:
            raise ValueError("unit_cost must be finite and nonnegative")
        if isinstance(self.delay, bool) or int(self.delay) != self.delay:
            raise ValueError("delay must be an integer")
        if self.delay < 1:
            raise ValueError("delay must be at least one step")
        object.__setattr__(self, "capacity", capacity)
        object.__setattr__(self, "unit_cost", cost)
        object.__setattr__(self, "delay", int(self.delay))


@dataclass(frozen=True, slots=True)
class RoutePlan:
    """Minimum-cost delivery result for a declared transformation network."""

    demand: float
    delivered: float
    unmet: float
    total_cost: float
    edge_flows: Mapping[str, float]
    temporal_edge_flows: Mapping[tuple[str, int], float]
    effective_route_capacity: Mapping[str, float]
    edge_utilization: Mapping[str, float]
    saturated_routes: tuple[str, ...]

    @property
    def feasible(self) -> bool:
        return self.unmet <= 1e-10


@dataclass(slots=True)
class _ResidualEdge:
    to: int
    reverse: int
    capacity: float
    cost: float
    tag: tuple[str, int] | None = None
    direction: int = 0


class TransformationNetwork:
    """Time-expanded min-cost route planner.

    Inventories are placed at time zero.  Material may wait at any node at no
    cost, traverse an edge after its declared delay, and satisfy target demand
    at any time no later than ``horizon``.  Each route's capacity is available
    at every departure time for which it can arrive within the horizon.
    """

    def __init__(self, edges: Sequence[RouteEdge]) -> None:
        clean = tuple(edges)
        ids = [edge.route_id for edge in clean]
        if len(ids) != len(set(ids)):
            raise ValueError("route_id values must be unique")
        self.edges = clean
        self.nodes = frozenset(
            node for edge in clean for node in (edge.source, edge.target)
        )

    @staticmethod
    def _add_edge(
        graph: list[list[_ResidualEdge]],
        source: int,
        target: int,
        capacity: float,
        cost: float,
        *,
        tag: tuple[str, int] | None = None,
    ) -> None:
        forward_index = len(graph[target])
        reverse_index = len(graph[source])
        graph[source].append(
            _ResidualEdge(
                to=target,
                reverse=forward_index,
                capacity=capacity,
                cost=cost,
                tag=tag,
                direction=1 if tag is not None else 0,
            )
        )
        graph[target].append(
            _ResidualEdge(
                to=source,
                reverse=reverse_index,
                capacity=0.0,
                cost=-cost,
                tag=tag,
                direction=-1 if tag is not None else 0,
            )
        )

    def plan(
        self,
        inventories: Mapping[str, float],
        *,
        target: str,
        demand: float,
        horizon: int,
    ) -> RoutePlan:
        """Deliver as much demand as possible, then minimize linear route cost."""

        demand = float(demand)
        if not isfinite(demand) or demand < 0.0:
            raise ValueError("demand must be finite and nonnegative")
        if not target:
            raise ValueError("target must be nonempty")
        if isinstance(horizon, bool) or int(horizon) != horizon or horizon < 0:
            raise ValueError("horizon must be a nonnegative integer")
        horizon = int(horizon)

        inventory: dict[str, float] = {}
        for node, raw_amount in inventories.items():
            amount = float(raw_amount)
            if not node or not isfinite(amount) or amount < 0.0:
                raise ValueError(
                    "inventory names must be nonempty and amounts nonnegative"
                )
            if amount > 0.0:
                inventory[node] = amount

        nodes = set(self.nodes) | set(inventory) | {target}
        ordered_nodes = sorted(nodes)
        expanded = [
            (node, time) for time in range(horizon + 1) for node in ordered_nodes
        ]
        index = {node_time: i for i, node_time in enumerate(expanded)}
        source_index = len(expanded)
        sink_index = source_index + 1
        graph: list[list[_ResidualEdge]] = [[] for _ in range(sink_index + 1)]

        total_inventory = sum(inventory.values())
        large_capacity = max(total_inventory, demand, 1.0)

        for node in ordered_nodes:
            for time in range(horizon):
                self._add_edge(
                    graph,
                    index[(node, time)],
                    index[(node, time + 1)],
                    large_capacity,
                    0.0,
                )

        forward_reachable = {(node, 0) for node in inventory}
        for time in range(horizon + 1):
            for node in ordered_nodes:
                if (node, time) not in forward_reachable:
                    continue
                if time < horizon:
                    forward_reachable.add((node, time + 1))
                for edge in self.edges:
                    arrival = time + edge.delay
                    if (
                        edge.capacity > 0.0
                        and edge.source == node
                        and arrival <= horizon
                    ):
                        forward_reachable.add((edge.target, arrival))

        backward_reachable = {(target, time) for time in range(horizon + 1)}
        for time in range(horizon, -1, -1):
            for node in ordered_nodes:
                if time < horizon and (node, time + 1) in backward_reachable:
                    backward_reachable.add((node, time))
                for edge in self.edges:
                    arrival = time + edge.delay
                    if (
                        edge.capacity > 0.0
                        and edge.source == node
                        and arrival <= horizon
                        and (edge.target, arrival) in backward_reachable
                    ):
                        backward_reachable.add((node, time))

        effective_tags: set[tuple[str, int]] = set()
        for edge in self.edges:
            if edge.capacity == 0.0:
                continue
            for time in range(horizon + 1 - edge.delay):
                self._add_edge(
                    graph,
                    index[(edge.source, time)],
                    index[(edge.target, time + edge.delay)],
                    edge.capacity,
                    edge.unit_cost,
                    tag=(edge.route_id, time),
                )
                if (edge.source, time) in forward_reachable and (
                    edge.target,
                    time + edge.delay,
                ) in backward_reachable:
                    effective_tags.add((edge.route_id, time))

        for node, amount in inventory.items():
            self._add_edge(graph, source_index, index[(node, 0)], amount, 0.0)
        for time in range(horizon + 1):
            self._add_edge(
                graph, index[(target, time)], sink_index, large_capacity, 0.0
            )

        delivered = 0.0
        total_cost = 0.0
        temporal_flow: dict[tuple[str, int], float] = {}
        tolerance = 1e-12

        while delivered + tolerance < demand:
            distance = [inf] * len(graph)
            parent: list[tuple[int, int] | None] = [None] * len(graph)
            distance[source_index] = 0.0

            # Residual reverse edges can have negative costs, so use
            # Bellman-Ford.  The time-expanded graphs here are deliberately
            # small and auditability is preferable to a complex optimizer.
            for _ in range(len(graph) - 1):
                changed = False
                for u, adjacency in enumerate(graph):
                    if distance[u] == inf:
                        continue
                    for edge_index, residual in enumerate(adjacency):
                        if residual.capacity <= tolerance:
                            continue
                        candidate = distance[u] + residual.cost
                        if candidate + tolerance < distance[residual.to]:
                            distance[residual.to] = candidate
                            parent[residual.to] = (u, edge_index)
                            changed = True
                if not changed:
                    break

            if parent[sink_index] is None:
                break

            augmentation = demand - delivered
            cursor = sink_index
            while cursor != source_index:
                parent_item = parent[cursor]
                if parent_item is None:  # pragma: no cover - defensive guard
                    raise RuntimeError("broken residual path")
                u, edge_index = parent_item
                augmentation = min(augmentation, graph[u][edge_index].capacity)
                cursor = u

            cursor = sink_index
            while cursor != source_index:
                u, edge_index = parent[cursor]  # type: ignore[misc]
                residual = graph[u][edge_index]
                reverse = graph[residual.to][residual.reverse]
                residual.capacity -= augmentation
                reverse.capacity += augmentation
                if residual.tag is not None:
                    temporal_flow[residual.tag] = (
                        temporal_flow.get(residual.tag, 0.0)
                        + residual.direction * augmentation
                    )
                cursor = u

            delivered += augmentation
            total_cost += augmentation * distance[sink_index]

        edge_flows: dict[str, float] = {edge.route_id: 0.0 for edge in self.edges}
        for (route_id, _), flow in temporal_flow.items():
            edge_flows[route_id] += flow
        edge_flows = {
            route_id: max(0.0, flow)
            for route_id, flow in edge_flows.items()
            if flow > tolerance
        }

        capacity_by_id = {edge.route_id: edge.capacity for edge in self.edges}
        effective_capacity: dict[str, float] = {}
        utilization: dict[str, float] = {}
        for edge in self.edges:
            total_capacity = edge.capacity * sum(
                1 for route_id, _ in effective_tags if route_id == edge.route_id
            )
            effective_capacity[edge.route_id] = total_capacity
            utilization[edge.route_id] = (
                edge_flows.get(edge.route_id, 0.0) / total_capacity
                if total_capacity > 0.0
                else 0.0
            )
        saturated = tuple(
            sorted(
                route_id
                for (route_id, _), flow in temporal_flow.items()
                if capacity_by_id[route_id] > 0.0
                and flow >= capacity_by_id[route_id] - tolerance
            )
        )

        unmet = max(0.0, demand - delivered)
        return RoutePlan(
            demand=demand,
            delivered=delivered,
            unmet=unmet,
            total_cost=max(0.0, total_cost),
            edge_flows=MappingProxyType(edge_flows),
            temporal_edge_flows=MappingProxyType(
                {
                    tag: max(0.0, flow)
                    for tag, flow in temporal_flow.items()
                    if flow > tolerance
                }
            ),
            effective_route_capacity=MappingProxyType(effective_capacity),
            edge_utilization=MappingProxyType(utilization),
            saturated_routes=tuple(dict.fromkeys(saturated)),
        )
