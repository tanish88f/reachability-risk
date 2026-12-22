"""Multi-route enforced-wealth reachability for a hedged pension scheme.

This is the first place in the repository where the route topology of
:mod:`reachability_risk.network` is used to define the action correspondence of
the finite-state solver rather than being audited on its own.  ``NOVELTY_BOUNDARY``
§2.3 names that integration as the main novelty candidate; this module is what
it costs to actually build it, and the kill test is what it is worth.

State
-----
``(buffer, arriving_next, arriving_in_two, hedge_rung, regime)``

* ``buffer`` -- posted eligible collateral, as a fraction of scheme assets;
* ``arriving_next`` / ``arriving_in_two`` -- the settlement pipeline: cash the
  scheme has already requested that has not yet arrived;
* ``hedge_rung`` -- retained liability hedge, floored by mandate;
* ``regime`` -- yield-volatility state, which drives both the size of the margin
  call and the capacity of every route that could meet it.

Timing
------
A margin call is settled from the buffer *before* anything requested this step
arrives.  Cash in the pipeline does not pay today's call.  That single rule is
what makes the pipeline a necessary state coordinate and what a scalar headroom
statistic cannot represent.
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
from .config import LDIConfig
from .fund import LDIFundSpec, RouteAction, build_action_menu


State = tuple[int, int, int, int, int]
Action = int

TRADING_DAYS_PER_YEAR = 252


@dataclass(frozen=True, slots=True)
class YieldRegimeModel:
    """Causally estimated regime dynamics for daily yield changes, in bp."""

    daily_volatility_bp: tuple[float, ...]
    daily_transition: tuple[tuple[float, ...], ...]
    step_nodes: tuple[float, ...]
    current_regime: int
    observation_count: int

    @property
    def n_regimes(self) -> int:
        return len(self.daily_volatility_bp)

    def step_transition(self, step_days: int) -> np.ndarray:
        matrix = np.asarray(self.daily_transition, dtype=np.float64)
        return np.linalg.matrix_power(matrix, int(step_days))

    def annualized_volatility_bp(self, regime: int) -> float:
        return float(self.daily_volatility_bp[regime] * np.sqrt(TRADING_DAYS_PER_YEAR))


def estimate_yield_regime_model(
    changes_bp: np.ndarray,
    *,
    n_regimes: int,
    n_nodes: int,
    step_days: int,
    volatility_window: int = 21,
) -> YieldRegimeModel:
    """Estimate regimes and step shock nodes from past yield changes only.

    Changes are modelled in basis points rather than in logs: a margin call is
    linear in the yield move, and at the yield levels of 2020 and 2021 a
    proportional model would badly understate the 2022 episode.
    """

    series = np.asarray(changes_bp, dtype=np.float64)
    series = series[np.isfinite(series)]
    if series.size < volatility_window + 40 * n_regimes:
        raise ValueError("insufficient history to estimate a yield regime model")

    kernel = np.ones(volatility_window) / volatility_window
    trailing = np.sqrt(np.convolve(series**2, kernel, mode="valid"))
    labelled = series[volatility_window - 1 :]
    cutpoints = np.quantile(trailing, np.linspace(0.0, 1.0, n_regimes + 1)[1:-1])
    labels = np.searchsorted(cutpoints, trailing, side="right").astype(np.int64)

    volatility: list[float] = []
    for regime in range(n_regimes):
        selected = labelled[labels == regime]
        volatility.append(
            float(np.std(selected, ddof=1))
            if selected.size >= 5
            else float(np.std(labelled, ddof=1))
        )
    volatility = [max(value, 1e-4) for value in volatility]
    volatility = list(np.sort(np.asarray(volatility)))

    counts = np.zeros((n_regimes, n_regimes), dtype=np.float64)
    for source, target in zip(labels[:-1], labels[1:]):
        counts[source, target] += 1.0
    counts += 1.0
    transition = counts / counts.sum(axis=1, keepdims=True)

    standardized = labelled / np.asarray([volatility[label] for label in labels])
    cumulative = np.concatenate(([0.0], np.cumsum(standardized)))
    sums = cumulative[step_days:] - cumulative[:-step_days]
    edges = np.quantile(sums, np.linspace(0.0, 1.0, n_nodes + 1))
    nodes: list[float] = []
    for index in range(n_nodes):
        low, high = edges[index], edges[index + 1]
        if index == n_nodes - 1:
            selected = sums[(sums >= low) & (sums <= high)]
        else:
            selected = sums[(sums >= low) & (sums < high)]
        nodes.append(
            float(np.mean(selected)) if selected.size else float((low + high) / 2)
        )

    return YieldRegimeModel(
        daily_volatility_bp=tuple(float(value) for value in volatility),
        daily_transition=tuple(tuple(float(x) for x in row) for row in transition),
        step_nodes=tuple(nodes),
        current_regime=int(labels[-1]),
        observation_count=int(series.size),
    )


@dataclass(frozen=True, slots=True)
class LDIEngineOutput:
    """One solved multi-route reachability audit for a scheme and a date."""

    scheme: str
    buffer: float
    hedge_ratio: float
    regime: int
    regime_volatility_bp: tuple[float, ...]
    passive_ruin: float
    nominal_ruin: float
    robust_ruin: float
    recommended_action: str
    attribution: Mapping[str, float]
    warnings: tuple[str, ...] = ()


class LDIReachabilityEngine:
    """Builds and solves the scheme's multi-route reachability problem."""

    def __init__(self, config: LDIConfig, spec: LDIFundSpec) -> None:
        self.config = config
        self.spec = spec
        self.buffer_grid = [
            float(value)
            for value in np.linspace(
                0.0, config.buffer_grid_high, config.buffer_grid_points
            )
        ]
        self.pipeline_grid = [
            float(value)
            for value in np.linspace(0.0, spec.tranche, config.pipeline_grid_points)
        ]
        self.hedge_levels = tuple(spec.hedge_levels)
        self.step_days = self._step_days(
            config.horizon_trading_days, config.decision_steps
        )

    @staticmethod
    def _step_days(horizon: int, steps: int) -> tuple[int, ...]:
        base, remainder = divmod(int(horizon), int(steps))
        return tuple(base + (1 if index < remainder else 0) for index in range(steps))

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

    def _states(self, n_regimes: int) -> tuple[State, ...]:
        # Index -1 of the buffer coordinate is the absorbing failure state: the
        # scheme could not post, so the hedge was closed out. It is reached
        # exactly when the post-margin buffer would be negative.
        return tuple(
            (buffer, q1, q2, hedge, regime)
            for buffer in range(-1, len(self.buffer_grid))
            for q1 in range(len(self.pipeline_grid))
            for q2 in range(len(self.pipeline_grid))
            for hedge in range(len(self.hedge_levels))
            for regime in range(n_regimes)
        )

    def _menus(self, n_regimes: int) -> tuple[tuple[RouteAction, ...], ...]:
        """Action menus by regime; the top regime is the stressed topology."""

        return tuple(
            build_action_menu(self.spec, stressed=regime == n_regimes - 1)
            for regime in range(n_regimes)
        )

    def _build_kernels(
        self,
        model: YieldRegimeModel,
        *,
        menus: Sequence[Sequence[RouteAction]],
    ) -> tuple[
        dict[tuple[int, State, Action], dict[State, float]],
        dict[tuple[int, State, Action], dict[State, float]],
        dict[tuple[int, State], tuple[Action, ...]],
    ]:
        """Build the nominal kernel and its settlement-lag counterfactual together.

        The two differ only in which pipeline bucket a notice-period route lands
        in.  Everything upstream of that -- the margin call, the post-settlement
        buffer, and its grid brackets -- is identical, so computing them in one
        pass rather than two rebuilds avoids repeating the expensive half.
        """

        buffer_grid = self.buffer_grid
        pipeline_grid = self.pipeline_grid
        n_regimes = model.n_regimes
        nodes = np.asarray(model.step_nodes, dtype=np.float64)
        node_probability = 1.0 / nodes.size

        kernels: dict[tuple[int, State, Action], dict[State, float]] = {}
        counterfactual: dict[tuple[int, State, Action], dict[State, float]] = {}
        action_sets: dict[tuple[int, State], tuple[Action, ...]] = {}
        n_hedge = len(self.hedge_levels)

        for step, days in enumerate(self.step_days):
            regime_transition = model.step_transition(days)
            root = float(np.sqrt(days))
            for regime in range(n_regimes):
                menu = menus[regime]
                shocks = model.daily_volatility_bp[regime] * root * nodes
                successors = [
                    (target, float(regime_transition[regime, target]))
                    for target in range(n_regimes)
                    if regime_transition[regime, target] > 0.0
                ]
                for hedge_index in range(n_hedge):
                    admissible = tuple(
                        index
                        for index, action in enumerate(menu)
                        if hedge_index + action.hedge_rungs_dropped < n_hedge
                    ) or (0,)
                    # The margin owed depends only on the retained hedge and the
                    # shock, so it is priced once per action here rather than
                    # once per buffer, pipeline, and node inside the loop.
                    calls = {
                        index: (
                            self.spec.margin_call(
                                self.hedge_levels[
                                    hedge_index + menu[index].hedge_rungs_dropped
                                ],
                                1.0,
                            )
                            * shocks
                        )
                        for index in admissible
                    }
                    for q1_index, q1_value in enumerate(pipeline_grid):
                        for q2_index, q2_value in enumerate(pipeline_grid):
                            for buffer_index in range(-1, len(buffer_grid)):
                                state: State = (
                                    buffer_index,
                                    q1_index,
                                    q2_index,
                                    hedge_index,
                                    regime,
                                )
                                action_sets[(step, state)] = admissible
                                if buffer_index < 0:
                                    for index in admissible:
                                        kernels[(step, state, index)] = {state: 1.0}
                                        counterfactual[(step, state, index)] = {
                                            state: 1.0
                                        }
                                    continue
                                buffer_value = buffer_grid[buffer_index]
                                for index in admissible:
                                    action = menu[index]
                                    nominal, lagged = self._distribution(
                                        buffer_value=buffer_value,
                                        q1_value=q1_value,
                                        q2_value=q2_value,
                                        hedge_index=hedge_index,
                                        action=action,
                                        calls=calls[index],
                                        node_probability=node_probability,
                                        successors=successors,
                                    )
                                    kernels[(step, state, index)] = nominal
                                    counterfactual[(step, state, index)] = lagged
        return kernels, counterfactual, action_sets

    def _distribution(
        self,
        *,
        buffer_value: float,
        q1_value: float,
        q2_value: float,
        hedge_index: int,
        action: RouteAction,
        calls: np.ndarray,
        node_probability: float,
        successors: Sequence[tuple[int, float]],
    ) -> tuple[dict[State, float], dict[State, float]]:
        buffer_grid = self.buffer_grid
        pipeline_grid = self.pipeline_grid
        next_hedge_index = hedge_index + action.hedge_rungs_dropped
        posted = buffer_value - action.immediate_cost

        arriving_next = action.arrives_next_step
        arriving_later = action.arrives_in_two_steps
        # The counterfactual settles the notice-period route next step instead.
        fast_next = arriving_next + arriving_later
        fast_later = 0.0

        nominal: dict[State, float] = {}
        lagged: dict[State, float] = {}
        for call in calls:
            settled = posted - float(call)
            if settled < 0.0:
                for next_regime, regime_probability in successors:
                    key = (-1, 0, 0, next_hedge_index, next_regime)
                    mass = node_probability * regime_probability
                    nominal[key] = nominal.get(key, 0.0) + mass
                    lagged[key] = lagged.get(key, 0.0) + mass
                continue
            b_low, b_high, b_weight = self._bracket(buffer_grid, settled + q1_value)
            for target, arriving, later in (
                (nominal, arriving_next, arriving_later),
                (lagged, fast_next, fast_later),
            ):
                q1_low, q1_high, q1_weight = self._bracket(
                    pipeline_grid, q2_value + arriving
                )
                q2_low, q2_high, q2_weight = self._bracket(pipeline_grid, later)
                for next_regime, regime_probability in successors:
                    mass = node_probability * regime_probability
                    for b_index, b_share in (
                        (b_low, b_weight),
                        (b_high, 1.0 - b_weight),
                    ):
                        if b_share <= 0.0:
                            continue
                        for q1_i, q1_share in (
                            (q1_low, q1_weight),
                            (q1_high, 1.0 - q1_weight),
                        ):
                            if q1_share <= 0.0:
                                continue
                            for q2_i, q2_share in (
                                (q2_low, q2_weight),
                                (q2_high, 1.0 - q2_weight),
                            ):
                                if q2_share <= 0.0:
                                    continue
                                key = (
                                    b_index,
                                    q1_i,
                                    q2_i,
                                    next_hedge_index,
                                    next_regime,
                                )
                                target[key] = target.get(key, 0.0) + (
                                    mass * b_share * q1_share * q2_share
                                )
        return nominal, lagged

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
            tilted[state] = tilted[state] - available
            tilted[worst] = tilted.get(worst, 0.0) + available
            movable -= available
        return {state: mass for state, mass in tilted.items() if mass > 0.0}

    def value_tables(
        self,
        *,
        model: YieldRegimeModel,
        ambiguity_budget: float = 0.05,
    ) -> dict[str, Mapping[State, float]]:
        """Time-zero ruin probability at *every* state, for each policy class.

        A backward induction already computes the value at every state; returning
        only the initial one throws that away.  The axiomatic probe needs the
        whole surface and gets it for the price of the solve that was happening
        anyway.
        """

        menus = self._menus(model.n_regimes)
        states = self._states(model.n_regimes)
        horizon = len(self.step_days)
        kernels, _, action_sets = self._build_kernels(model, menus=menus)

        def ruined(state: State) -> bool:
            return state[0] < 0

        passive = solve_finite_horizon_reachability(
            FiniteStateReachabilityProblem[State, Action](
                horizon=horizon,
                states=states,
                actions=lambda time, state: (0,),
                transition=lambda time, state, action: kernels[(time, state, action)],
                is_ruined=ruined,
            )
        )
        nominal = solve_finite_horizon_reachability(
            FiniteStateReachabilityProblem[State, Action](
                horizon=horizon,
                states=states,
                actions=lambda time, state: action_sets[(time, state)],
                transition=lambda time, state, action: kernels[(time, state, action)],
                is_ruined=ruined,
            )
        )
        buffer_grid = self.buffer_grid
        vertices = {
            key: (
                (distribution,)
                if ambiguity_budget <= 0.0
                else (
                    distribution,
                    self._tilt(
                        distribution,
                        ambiguity_budget,
                        sorted(
                            distribution,
                            key=lambda s: (
                                s[0] >= 0,
                                buffer_grid[s[0]] if s[0] >= 0 else -1.0,
                                -s[4],
                            ),
                        ),
                    ),
                )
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
        return {
            "passive": dict(passive.values[0]),
            "nominal": dict(nominal.values[0]),
            "robust": dict(robust.values[0]),
        }

    def solve(
        self,
        *,
        model: YieldRegimeModel,
        initial_buffers: Sequence[float],
        ambiguity_budget: float = 0.05,
        with_attribution: bool = True,
    ) -> tuple[LDIEngineOutput, ...]:
        """Solve the scheme's reachability problem once for every buffer level.

        The value function covers the whole state space, so schemes that share a
        route topology and differ only in how much collateral they start with
        are read off a single solve rather than re-solved.
        """

        menus = self._menus(model.n_regimes)
        states = self._states(model.n_regimes)
        horizon = len(self.step_days)
        initials = [self._initial_state(model, value) for value in initial_buffers]

        def ruined(state: State) -> bool:
            return state[0] < 0

        kernels, counterfactual, action_sets = self._build_kernels(model, menus=menus)

        def solve_nominal(
            table: Mapping[tuple[int, State, Action], Mapping[State, float]],
            *,
            passive: bool,
        ):
            problem = FiniteStateReachabilityProblem[State, Action](
                horizon=horizon,
                states=states,
                actions=(lambda time, state: (0,))
                if passive
                else (lambda time, state: action_sets[(time, state)]),
                transition=lambda time, state, action: table[(time, state, action)],
                is_ruined=ruined,
            )
            return solve_finite_horizon_reachability(problem)

        passive = solve_nominal(kernels, passive=True)
        nominal = solve_nominal(kernels, passive=False)

        buffer_grid = self.buffer_grid
        vertices: dict[
            tuple[int, State, Action], tuple[Mapping[State, float], ...]
        ] = {}
        for key, distribution in kernels.items():
            if ambiguity_budget <= 0.0:
                vertices[key] = (distribution,)
                continue
            ranked = sorted(
                distribution,
                key=lambda s: (
                    s[0] >= 0,
                    buffer_grid[s[0]] if s[0] >= 0 else -1.0,
                    -s[4],
                ),
            )
            vertices[key] = (
                distribution,
                self._tilt(distribution, ambiguity_budget, ranked),
            )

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
        instant = (
            solve_nominal(counterfactual, passive=False) if with_attribution else None
        )

        menu = menus[model.current_regime]
        outputs: list[LDIEngineOutput] = []
        for buffer_value, initial in zip(initial_buffers, initials):
            passive_value = float(passive.ruin_probability(initial))
            nominal_value = float(nominal.ruin_probability(initial))
            robust_value = float(robust.ruin_probability(initial))
            try:
                recommended = menu[int(robust.action(initial, 0))].action_id
            except KeyError:
                recommended = "hold"
            attribution: dict[str, float] = {}
            if instant is not None:
                attribution["settlement_lag"] = nominal_value - float(
                    instant.ruin_probability(initial)
                )
                attribution["active_defense"] = passive_value - nominal_value
                attribution["model_ambiguity"] = robust_value - nominal_value
            outputs.append(
                LDIEngineOutput(
                    scheme=self.spec.name,
                    buffer=float(buffer_value),
                    hedge_ratio=self.hedge_levels[0],
                    regime=int(model.current_regime),
                    regime_volatility_bp=tuple(
                        model.annualized_volatility_bp(k)
                        for k in range(model.n_regimes)
                    ),
                    passive_ruin=passive_value,
                    nominal_ruin=nominal_value,
                    robust_ruin=robust_value,
                    recommended_action=recommended,
                    attribution=attribution,
                )
            )
        return tuple(outputs)

    def _initial_state(self, model: YieldRegimeModel, buffer: float) -> State:
        low, high, weight = self._bracket(self.buffer_grid, buffer)
        index = low if weight >= 0.5 else high
        return (index, 0, 0, 0, int(model.current_regime))
