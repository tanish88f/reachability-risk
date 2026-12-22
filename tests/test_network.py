import pytest

from reachability_risk.network import RouteEdge, TransformationNetwork


def test_min_cost_route_respects_capacity_and_uses_fallback() -> None:
    network = TransformationNetwork(
        [
            RouteEdge("cheap", "bond", "cash", capacity=4.0, unit_cost=0.01),
            RouteEdge("to_repo", "bond", "repo", capacity=10.0, unit_cost=0.02),
            RouteEdge("repo_cash", "repo", "cash", capacity=10.0, unit_cost=0.03),
        ]
    )
    plan = network.plan({"bond": 10.0}, target="cash", demand=7.0, horizon=2)

    assert plan.feasible
    assert plan.delivered == pytest.approx(7.0)
    assert plan.edge_flows["cheap"] == pytest.approx(7.0)
    # Per-step capacity is available at t=0 and t=1, so the direct route can
    # carry all seven units by the two-step deadline.
    assert plan.total_cost == pytest.approx(0.07)


def test_deadline_can_make_cheap_multistep_route_unavailable() -> None:
    network = TransformationNetwork(
        [
            RouteEdge("fast", "bond", "cash", capacity=2.0, unit_cost=0.10),
            RouteEdge("slow_a", "bond", "repo", capacity=10.0, unit_cost=0.01),
            RouteEdge("slow_b", "repo", "cash", capacity=10.0, unit_cost=0.01),
        ]
    )
    urgent = network.plan({"bond": 5.0}, target="cash", demand=5.0, horizon=1)
    patient = network.plan({"bond": 5.0}, target="cash", demand=5.0, horizon=2)

    assert urgent.delivered == pytest.approx(2.0)
    assert urgent.unmet == pytest.approx(3.0)
    assert not urgent.feasible
    assert patient.feasible
    assert patient.total_cost == pytest.approx(0.10)


def test_inventory_already_at_target_has_zero_cost() -> None:
    plan = TransformationNetwork([]).plan(
        {"cash": 3.0}, target="cash", demand=2.0, horizon=0
    )
    assert plan.feasible
    assert plan.delivered == pytest.approx(2.0)
    assert plan.total_cost == 0.0


def test_temporal_schedule_and_utilization_exclude_unusable_instances() -> None:
    network = TransformationNetwork(
        [
            RouteEdge("a_x", "a", "x", capacity=5.0, unit_cost=0.0),
            RouteEdge("x_cash", "x", "cash", capacity=5.0, unit_cost=0.0),
        ]
    )
    plan = network.plan({"a": 5.0}, target="cash", demand=5.0, horizon=2)

    assert plan.feasible
    assert plan.temporal_edge_flows[("a_x", 0)] == pytest.approx(5.0)
    assert plan.temporal_edge_flows[("x_cash", 1)] == pytest.approx(5.0)
    assert plan.effective_route_capacity["a_x"] == pytest.approx(5.0)
    assert plan.effective_route_capacity["x_cash"] == pytest.approx(5.0)
    assert plan.edge_utilization["a_x"] == pytest.approx(1.0)
    assert plan.edge_utilization["x_cash"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "edge",
    [
        RouteEdge("ok", "a", "b", 1.0, 0.0),
    ],
)
def test_zero_horizon_prevents_route_use(edge: RouteEdge) -> None:
    plan = TransformationNetwork([edge]).plan(
        {"a": 1.0}, target="b", demand=1.0, horizon=0
    )
    assert plan.delivered == 0.0
    assert plan.unmet == 1.0
