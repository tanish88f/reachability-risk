"""Enforced-survival model for a deposit-funded bank facing a run.

The model has **no fitted parameters**.  Every intensity and cost below is
declared in advance, identical for every bank and every quarter, and the entire
cross-sectional content is the balance-sheet structure each institution reports.
Nothing can therefore be overfitted to the failures being predicted -- which is
the only way a cross-sectional claim on 226 real failures is worth making.

The state is normalised by *uninsured deposits*, because those are what runs.
Under that normalisation the outflow process is identical across banks and the
whole of the heterogeneity lives in the initial state:

* ``buffer`` -- cash and fed funds sold, available the moment a withdrawal is
  presented;
* ``pipeline`` -- cash already raised but not yet settled, which does **not** pay
  today's withdrawal;
* ``fast capacity`` -- available-for-sale securities, plus securities pledgeable
  at the Home Loan Bank net of advances already drawn.  Pledging is the cheap
  route and does not touch the accounting;
* ``slow capacity`` -- held-to-maturity securities, saleable only by
  crystallising their unrealised loss and, under US GAAP, tainting the
  remainder of the portfolio.

Two banks with the same securities-to-assets ratio and the same capital can sit
in very different places in that state, and the reachability value is the only
statistic here that reads all four coordinates at once.

The failure modelled is a **liquidity** failure: withdrawals presented that
cannot be met when due.  It is not a credit failure.  That distinction is a
prediction, not a caveat -- the model should discriminate in the 2023 episode,
which was a run on duration-impaired balance sheets, and should discriminate
much less in 2008-2011, which was a wave of credit losses on commercial real
estate.  A model that did equally well in both would be suspicious.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from ..robust import (
    RobustFiniteStateReachabilityProblem,
    solve_robust_finite_horizon_reachability,
)
from ..solver import FiniteStateReachabilityProblem, solve_finite_horizon_reachability


State = tuple[int, int, int, int, int]
Action = int

CALM, RUN = 0, 1


@dataclass(frozen=True, slots=True)
class RunModelSpec:
    """Declared, unfitted parameters of the run and of the liquidity routes."""

    #: Decision epochs, each roughly three business days.
    decision_steps: int = 4

    #: Withdrawal per step as a fraction of uninsured deposits.  The stressed
    #: figure is deliberately conservative: Silicon Valley Bank lost about a
    #: quarter of *all* deposits in a single day.
    calm_outflow: float = 0.015
    run_outflow: float = 0.100
    #: Dispersion of the withdrawal around its regime mean, as a multiple.
    outflow_nodes: tuple[float, ...] = (0.25, 0.6, 1.0, 1.5, 2.2)

    #: Regime persistence: a run is sticky, and calm quarters rarely become runs.
    calm_to_run: float = 0.10
    run_to_calm: float = 0.30

    #: Cost of raising one unit through each route.  The fast route is a pledge
    #: or a sale at a carrying mark already struck.  The slow route crystallises
    #: an unrealised loss: fifteen percent is close to what the 2022 rate move
    #: had done to long-duration held-to-maturity books.
    fast_cost: float = 0.02
    slow_cost: float = 0.15
    #: Haircut applied to securities pledged rather than sold.
    pledge_haircut: float = 0.05

    #: Tranche drawn by one route action, in units of uninsured deposits.
    tranche: float = 0.25

    #: Grids, in units of uninsured deposits.
    buffer_points: int = 13
    buffer_high: float = 0.60
    pipeline_points: int = 4
    fast_points: int = 5
    fast_high: float = 1.00
    slow_points: int = 4
    slow_high: float = 1.00

    def outflow_mean(self, regime: int) -> float:
        return self.run_outflow if regime == RUN else self.calm_outflow

    def transition(self) -> np.ndarray:
        return np.asarray(
            [
                [1.0 - self.calm_to_run, self.calm_to_run],
                [self.run_to_calm, 1.0 - self.run_to_calm],
            ],
            dtype=np.float64,
        )


@dataclass(frozen=True, slots=True)
class BankPosition:
    """One bank's starting coordinates, in units of uninsured deposits."""

    buffer: float
    fast_capacity: float
    slow_capacity: float

    @classmethod
    def from_ratios(
        cls,
        *,
        immediate_ratio: float,
        afs_ratio: float,
        htm_ratio: float,
        fhlb_ratio: float,
        uninsured_share: float,
        deposits_ratio: float,
    ) -> "BankPosition | None":
        """Map call-report ratios onto the model's state.

        All inputs are fractions of assets; the output is in units of uninsured
        deposits, which is what the run consumes.  A bank with no uninsured
        deposits has no run to survive and is excluded rather than scored as
        infinitely safe.

        The two capacities are *disjoint*, because the same bond cannot be both
        pledged and sold.  Available-for-sale securities are already carried at
        fair value, so realising them changes nothing that is not already in
        equity: they are the cheap route.  Held-to-maturity securities can only
        be turned into cash by crystallising their unrealised loss and tainting
        the rest of the portfolio: they are the expensive one.  Home Loan Bank
        advances already drawn have consumed pledgeable collateral and are
        subtracted from the cheap route first.
        """

        uninsured = uninsured_share * deposits_ratio
        if not np.isfinite(uninsured) or uninsured <= 0.0:
            return None
        encumbrance = max(fhlb_ratio, 0.0)
        cheap = max(afs_ratio, 0.0) - encumbrance
        expensive = max(htm_ratio, 0.0)
        if cheap < 0.0:
            # Advances have eaten through the available-for-sale book and are
            # encumbering held-to-maturity collateral as well.
            expensive = max(expensive + cheap, 0.0)
            cheap = 0.0
        return cls(
            buffer=max(immediate_ratio, 0.0) / uninsured,
            fast_capacity=cheap / uninsured,
            slow_capacity=expensive / uninsured,
        )


class BankRunEngine:
    """Solves the run-survival problem once; every bank is then a lookup."""

    def __init__(self, spec: RunModelSpec | None = None) -> None:
        self.spec = spec or RunModelSpec()
        self.buffer_grid = [
            float(value)
            for value in np.linspace(
                0.0, self.spec.buffer_high, self.spec.buffer_points
            )
        ]
        self.pipeline_grid = [
            float(value)
            for value in np.linspace(0.0, self.spec.tranche, self.spec.pipeline_points)
        ]
        self.fast_grid = [
            float(value)
            for value in np.linspace(0.0, self.spec.fast_high, self.spec.fast_points)
        ]
        self.slow_grid = [
            float(value)
            for value in np.linspace(0.0, self.spec.slow_high, self.spec.slow_points)
        ]
        self._tables: dict[str, Mapping[State, float]] | None = None

    @staticmethod
    def _bracket(grid: Sequence[float], value: float) -> tuple[int, int, float]:
        last = len(grid) - 1
        if value <= grid[0]:
            return 0, 0, 1.0
        if value >= grid[last]:
            return last, last, 1.0
        upper = bisect_left(grid, value)
        if upper <= 0:
            return 0, 0, 1.0
        lower = upper - 1
        span = grid[upper] - grid[lower]
        weight = 1.0 if span <= 0.0 else (grid[upper] - value) / span
        return lower, upper, weight

    @staticmethod
    def _nearest(grid: Sequence[float], value: float) -> int:
        low, high, weight = BankRunEngine._bracket(grid, value)
        return low if weight >= 0.5 else high

    def states(self) -> tuple[State, ...]:
        # Buffer index -1 is the absorbing failure state: withdrawals were
        # presented that could not be met when due.
        return tuple(
            (buffer, pipeline, fast, slow, regime)
            for buffer in range(-1, len(self.buffer_grid))
            for pipeline in range(len(self.pipeline_grid))
            for fast in range(len(self.fast_grid))
            for slow in range(len(self.slow_grid))
            for regime in (CALM, RUN)
        )

    def _kernels(
        self,
    ) -> tuple[
        dict[tuple[int, State, Action], dict[State, float]],
        dict[tuple[int, State], tuple[Action, ...]],
    ]:
        spec = self.spec
        transition = spec.transition()
        nodes = np.asarray(spec.outflow_nodes, dtype=np.float64)
        node_probability = 1.0 / nodes.size

        kernels: dict[tuple[int, State, Action], dict[State, float]] = {}
        actions: dict[tuple[int, State], tuple[Action, ...]] = {}

        for step in range(spec.decision_steps):
            for regime in (CALM, RUN):
                outflows = spec.outflow_mean(regime) * nodes
                successors = [
                    (target, float(transition[regime, target]))
                    for target in (CALM, RUN)
                ]
                for fast_index, fast_value in enumerate(self.fast_grid):
                    for slow_index, slow_value in enumerate(self.slow_grid):
                        admissible: list[Action] = [0]
                        if fast_value > 0.0:
                            admissible.append(1)
                        if slow_value > 0.0:
                            admissible.append(2)
                        allowed = tuple(admissible)
                        for pipe_index, pipe_value in enumerate(self.pipeline_grid):
                            for buffer_index in range(-1, len(self.buffer_grid)):
                                state: State = (
                                    buffer_index,
                                    pipe_index,
                                    fast_index,
                                    slow_index,
                                    regime,
                                )
                                actions[(step, state)] = allowed
                                if buffer_index < 0:
                                    for action in allowed:
                                        kernels[(step, state, action)] = {state: 1.0}
                                    continue
                                for action in allowed:
                                    kernels[(step, state, action)] = self._distribution(
                                        buffer=self.buffer_grid[buffer_index],
                                        pipeline=pipe_value,
                                        fast_value=fast_value,
                                        slow_value=slow_value,
                                        fast_index=fast_index,
                                        slow_index=slow_index,
                                        action=action,
                                        outflows=outflows,
                                        node_probability=node_probability,
                                        successors=successors,
                                    )
        return kernels, actions

    def _distribution(
        self,
        *,
        buffer: float,
        pipeline: float,
        fast_value: float,
        slow_value: float,
        fast_index: int,
        slow_index: int,
        action: Action,
        outflows: np.ndarray,
        node_probability: float,
        successors: Sequence[tuple[int, float]],
    ) -> dict[State, float]:
        spec = self.spec
        immediate = 0.0
        delayed = 0.0
        next_fast, next_slow = fast_index, slow_index
        if action == 1:
            # Secured borrowing against the unencumbered available-for-sale book
            # settles the same day.  This is the route that actually defends a
            # bank against withdrawals presented this morning.
            amount = min(spec.tranche, fast_value)
            immediate = amount * (1.0 - spec.fast_cost)
            next_fast = self._nearest(self.fast_grid, max(fast_value - amount, 0.0))
        elif action == 2:
            # Selling held-to-maturity securities settles next step, crystallises
            # the unrealised loss, and taints the remainder of the portfolio.
            amount = min(spec.tranche, slow_value)
            delayed = amount * (1.0 - spec.slow_cost)
            next_slow = self._nearest(self.slow_grid, max(slow_value - amount, 0.0))

        available = buffer + immediate
        distribution: dict[State, float] = {}
        for outflow in outflows:
            settled = available - float(outflow)
            if settled < 0.0:
                for regime, probability in successors:
                    key = (-1, 0, next_fast, next_slow, regime)
                    distribution[key] = (
                        distribution.get(key, 0.0) + node_probability * probability
                    )
                continue
            low, high, weight = self._bracket(self.buffer_grid, settled + pipeline)
            pipe = self._nearest(self.pipeline_grid, delayed)
            for regime, probability in successors:
                mass = node_probability * probability
                for index, share in ((low, weight), (high, 1.0 - weight)):
                    if share <= 0.0:
                        continue
                    key = (index, pipe, next_fast, next_slow, regime)
                    distribution[key] = distribution.get(key, 0.0) + mass * share
        return distribution

    @staticmethod
    def _tilt(
        distribution: Mapping[State, float], budget: float, rank: Sequence[State]
    ) -> dict[State, float]:
        tilted = dict(distribution)
        if budget <= 0.0 or not rank:
            return tilted
        worst = rank[0]
        movable = budget
        for state in reversed(rank[1:]):
            if movable <= 0.0:
                break
            available = min(tilted.get(state, 0.0), movable)
            if available <= 0.0:
                continue
            tilted[state] -= available
            tilted[worst] = tilted.get(worst, 0.0) + available
            movable -= available
        return {state: mass for state, mass in tilted.items() if mass > 0.0}

    def value_tables(
        self, *, ambiguity_budget: float = 0.05
    ) -> dict[str, Mapping[State, float]]:
        """Solve once; cache the passive, nominal, and robust value surfaces."""

        if self._tables is not None:
            return self._tables

        states = self.states()
        kernels, action_sets = self._kernels()
        horizon = self.spec.decision_steps

        def ruined(state: State) -> bool:
            return state[0] < 0

        def solve(passive: bool):
            return solve_finite_horizon_reachability(
                FiniteStateReachabilityProblem[State, Action](
                    horizon=horizon,
                    states=states,
                    actions=(lambda time, state: (0,))
                    if passive
                    else (lambda time, state: action_sets[(time, state)]),
                    transition=lambda time, state, action: kernels[
                        (time, state, action)
                    ],
                    is_ruined=ruined,
                )
            )

        passive = solve(True)
        nominal = solve(False)
        grid = self.buffer_grid
        vertices = {
            key: (
                distribution,
                self._tilt(
                    distribution,
                    ambiguity_budget,
                    sorted(
                        distribution,
                        key=lambda s: (s[0] >= 0, grid[s[0]] if s[0] >= 0 else -1.0),
                    ),
                ),
            )
            for key, distribution in kernels.items()
        }
        robust = solve_robust_finite_horizon_reachability(
            RobustFiniteStateReachabilityProblem[State, Action](
                horizon=horizon,
                states=states,
                actions=lambda time, state: action_sets[(time, state)],
                ambiguity_vertices=lambda time, state, action: vertices[
                    (time, state, action)
                ],
                is_ruined=ruined,
            )
        )
        self._tables = {
            "passive": dict(passive.values[0]),
            "nominal": dict(nominal.values[0]),
            "robust": dict(robust.values[0]),
        }
        return self._tables

    def score(self, position: BankPosition, *, regime: int = RUN) -> dict[str, float]:
        """Ruin probability for one bank, by interpolation on the buffer axis.

        Capacity and pipeline coordinates snap to the nearest grid point; the
        buffer, which is the coordinate the failure test reads, is interpolated
        so that a bank is not rounded across the boundary.
        """

        tables = self.value_tables()
        low, high, weight = self._bracket(self.buffer_grid, position.buffer)
        fast = self._nearest(self.fast_grid, position.fast_capacity)
        slow = self._nearest(self.slow_grid, position.slow_capacity)
        scores: dict[str, float] = {}
        for name, table in tables.items():
            left = table[(low, 0, fast, slow, regime)]
            right = table[(high, 0, fast, slow, regime)]
            scores[name] = float(weight * left + (1.0 - weight) * right)
        return scores
