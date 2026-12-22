"""The declared benchmark operational policy for a hedged pension scheme.

The realized outcome this study regresses on must not come from the engine, or
the kill test would be marking its own homework.  It comes from a *collateral
waterfall*: the standing operational rule a scheme's administrator follows when
margin is called.

The rule implemented here is deliberately not a straw man.  It is delay aware:
when the buffer is thin it draws on routes that settle next step, and only
reaches for the cheaper but slower notice-period route when it has room to wait.
An operational policy that ignored settlement lags would make the engine look
good for free.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fund import LDIFundSpec, RouteAction, build_action_menu


@dataclass(frozen=True, slots=True)
class WaterfallOutcome:
    """What actually happened to a scheme over one realized yield path."""

    breached: bool
    steps_survived: int
    worst_buffer: float
    total_drawn: float
    routes_used: tuple[str, ...]


def _choose(
    menu: tuple[RouteAction, ...], *, urgent: bool, remaining: dict[str, float]
) -> RouteAction | None:
    """Largest admissible draw, restricted to next-step settlement when urgent.

    Amounts are already net of route cost, so maximizing delivered cash is the
    same ordering an administrator would use after netting the haircut.  The
    urgency filter is what makes this a fair adversary: it refuses a
    notice-period route when the buffer will not survive the notice.
    """

    candidates = [
        action
        for action in menu
        if action.route_ids
        and remaining.get(action.route_ids[0], 0.0) > 0.0
        and (action.arrives_next_step > 0.0 or not urgent)
    ]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda action: action.arrives_next_step + action.arrives_in_two_steps,
    )


def run_waterfall(
    spec: LDIFundSpec,
    yield_changes_bp: np.ndarray,
    *,
    stressed: bool,
    step_budget: int | None = None,
) -> WaterfallOutcome:
    """Replay a scheme through a realized path under the benchmark waterfall.

    ``yield_changes_bp`` is one entry per decision step, in basis points.  A
    breach is recorded when the posted buffer cannot meet a call at the moment
    it is due; cash already requested but not yet settled does not count, which
    is the whole reason the settlement lag matters.
    """

    menu = build_action_menu(spec, stressed=stressed)
    changes = np.asarray(yield_changes_bp, dtype=np.float64)
    remaining = {
        route.route_id: route.capacity(stressed) * (step_budget or changes.size)
        for route in spec.routes
    }

    buffer = spec.initial_buffer
    arriving_next = 0.0
    arriving_later = 0.0
    worst = buffer
    drawn_total = 0.0
    used: list[str] = []

    for step, change in enumerate(changes):
        call = spec.margin_call(1.0, float(change))
        if buffer - call < 0.0:
            return WaterfallOutcome(
                breached=True,
                steps_survived=step,
                worst_buffer=float(min(worst, buffer - call)),
                total_drawn=float(drawn_total),
                routes_used=tuple(used),
            )
        urgent = buffer - call < spec.tranche
        action = _choose(menu, urgent=urgent, remaining=remaining)
        if action is not None:
            route_id = action.route_ids[0]
            drawn = action.arrives_next_step + action.arrives_in_two_steps
            remaining[route_id] = max(remaining[route_id] - drawn, 0.0)
            drawn_total += drawn
            arriving_next += action.arrives_next_step
            arriving_later += action.arrives_in_two_steps
            used.append(route_id)

        buffer = buffer - call + arriving_next
        arriving_next = arriving_later
        arriving_later = 0.0
        worst = min(worst, buffer)

    return WaterfallOutcome(
        breached=False,
        steps_survived=int(changes.size),
        worst_buffer=float(worst),
        total_drawn=float(drawn_total),
        routes_used=tuple(used),
    )


def passive_outcome(
    spec: LDIFundSpec, yield_changes_bp: np.ndarray
) -> WaterfallOutcome:
    """Replay with no route draws at all: the undefended comparator."""

    changes = np.asarray(yield_changes_bp, dtype=np.float64)
    buffer = spec.initial_buffer
    worst = buffer
    for step, change in enumerate(changes):
        call = spec.margin_call(1.0, float(change))
        if buffer - call < 0.0:
            return WaterfallOutcome(
                breached=True,
                steps_survived=step,
                worst_buffer=float(buffer - call),
                total_drawn=0.0,
                routes_used=(),
            )
        buffer -= call
        worst = min(worst, buffer)
    return WaterfallOutcome(
        breached=False,
        steps_survived=int(changes.size),
        worst_buffer=float(worst),
        total_drawn=0.0,
        routes_used=(),
    )
