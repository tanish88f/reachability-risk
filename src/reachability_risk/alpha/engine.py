"""Enforced-wealth engine wrapper for a representative constrained retail account.

The account is a leveraged long index position financed on broker margin.  Its
survival state collapses exactly to the *cushion*

``rho = equity / risky notional``,

because both equity and notional scale with the same market factor.  Forced
liquidation is the event ``rho < maintenance_rate``.  Writing ``f`` for the
notional retained over a step and ``g`` for the gross step return, the cushion
recursion is

``rho' = (rho / f + g - 1 - cost(f) / f - financing(rho, f) / f) / g``,

which is a genuine controlled Markov chain in ``rho``: it is exactly the
compact enforced-wealth kernel of :mod:`reachability_risk.model` written in the
one state coordinate that survives the reduction.  Nothing here weakens the
theorem; it instantiates it.

Three ingredients make the enforced problem differ from a price-barrier
problem, and they are the only places this module can add information:

1. the maintenance requirement escalates with the volatility regime, so the
   boundary moves toward the account exactly when the account moves toward the
   boundary;
2. defensive deleveraging is capacity limited to one rung of a fixed ladder per
   decision epoch and is floored by a mandate; and
3. the defense is optimized, not assumed.

The physical transition law is estimated from realized returns only.  No option
data enters the engine, so the model-implied and market-implied probabilities
are informationally distinct by construction and the kill-gate regression is
not comparing a quantity with itself.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from typing import Hashable, Mapping, Sequence

import numpy as np

from ..robust import (
    RobustFiniteStateReachabilityProblem,
    solve_robust_finite_horizon_reachability,
)
from ..solver import (
    FiniteStateReachabilityProblem,
    solve_finite_horizon_reachability,
)
from .config import AlphaConfig, RetailPortfolioSpec, TRADING_DAYS_PER_YEAR


State = tuple[int, int, int]
Action = int


@dataclass(frozen=True, slots=True)
class RegimeModel:
    """Causally estimated volatility-regime dynamics and step shock nodes."""

    daily_volatility: tuple[float, ...]
    daily_transition: tuple[tuple[float, ...], ...]
    step_nodes: tuple[float, ...]
    current_regime: int
    observation_count: int

    @property
    def n_regimes(self) -> int:
        return len(self.daily_volatility)

    def annualized_volatility(self, regime: int) -> float:
        return float(self.daily_volatility[regime] * np.sqrt(TRADING_DAYS_PER_YEAR))

    def step_transition(self, step_days: int) -> np.ndarray:
        matrix = np.asarray(self.daily_transition, dtype=np.float64)
        return np.linalg.matrix_power(matrix, int(step_days))


def estimate_regime_model(
    returns: np.ndarray,
    *,
    n_regimes: int,
    n_nodes: int,
    step_days: int,
    volatility_window: int = 21,
) -> RegimeModel:
    """Estimate regimes, transitions, and step shock nodes from past returns.

    ``returns`` must contain only log returns realized on or before the decision
    date.  Regime labels are quantiles of trailing realized volatility computed
    inside the same window, so the labelling uses no future information and no
    global sample statistic.
    """

    series = np.asarray(returns, dtype=np.float64)
    if series.ndim != 1:
        raise ValueError("returns must be one-dimensional")
    if series.size < volatility_window + n_regimes * 20:
        raise ValueError("insufficient history to estimate a regime model")
    if n_regimes < 1 or n_nodes < 2 or step_days < 1:
        raise ValueError("invalid regime-model dimensions")

    squared = series**2
    kernel = np.ones(volatility_window) / volatility_window
    trailing = np.sqrt(np.convolve(squared, kernel, mode="valid"))
    labelled = series[volatility_window - 1 :]

    cutpoints = np.quantile(trailing, np.linspace(0.0, 1.0, n_regimes + 1)[1:-1])
    labels = np.searchsorted(cutpoints, trailing, side="right").astype(np.int64)

    volatility: list[float] = []
    for regime in range(n_regimes):
        selected = labelled[labels == regime]
        if selected.size < 5:
            volatility.append(float(np.std(labelled, ddof=1)))
        else:
            volatility.append(float(np.std(selected, ddof=1)))
    # Guard against a degenerate or non-monotone volatility ladder.
    volatility = [max(value, 1e-5) for value in volatility]
    volatility = list(np.maximum.accumulate(np.sort(np.asarray(volatility))))

    counts = np.zeros((n_regimes, n_regimes), dtype=np.float64)
    for source, target in zip(labels[:-1], labels[1:]):
        counts[source, target] += 1.0
    counts += 1.0  # Laplace smoothing keeps every row a proper distribution.
    transition = counts / counts.sum(axis=1, keepdims=True)

    standardized = labelled / np.asarray([volatility[label] for label in labels])
    if standardized.size <= step_days:
        raise ValueError("insufficient history for step-level aggregation")
    cumulative = np.concatenate(([0.0], np.cumsum(standardized)))
    sums = cumulative[step_days:] - cumulative[:-step_days]
    probabilities = np.linspace(0.0, 1.0, n_nodes + 1)
    edges = np.quantile(sums, probabilities)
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

    return RegimeModel(
        daily_volatility=tuple(float(value) for value in volatility),
        daily_transition=tuple(tuple(float(x) for x in row) for row in transition),
        step_nodes=tuple(nodes),
        current_regime=int(labels[-1]),
        observation_count=int(series.size),
    )


@dataclass(frozen=True, slots=True)
class EngineOutput:
    """One solved enforced-wealth audit for a single decision date."""

    cushion: float
    maintenance_rate: float
    regime: int
    regime_volatility: tuple[float, ...]
    maintenance_rates: tuple[float, ...]
    passive_ruin: float
    nominal_ruin: float
    robust_ruin: float
    recommended_retention: float
    attribution: Mapping[str, float]
    warnings: tuple[str, ...]
    refused: bool = False
    refusal_reasons: tuple[str, ...] = ()


class EnforcedWealthEngine:
    """Builds and solves the retail enforced-wealth reachability problem."""

    def __init__(self, config: AlphaConfig) -> None:
        self.config = config
        self.spec: RetailPortfolioSpec = config.portfolio
        self.rho_grid = np.geomspace(
            config.equity_grid_low, config.equity_grid_high, config.equity_grid_points
        )
        self._grid_list = [float(value) for value in self.rho_grid]
        self.ladder = tuple(config.portfolio.exposure_levels)
        self.step_days = self._step_days(
            config.horizon_trading_days, config.decision_steps
        )

    @staticmethod
    def _step_days(horizon: int, steps: int) -> tuple[int, ...]:
        base, remainder = divmod(int(horizon), int(steps))
        return tuple(base + (1 if index < remainder else 0) for index in range(steps))

    def _maintenance_rates(self, model: RegimeModel) -> tuple[float, ...]:
        return tuple(
            self.spec.maintenance_rate(model.annualized_volatility(regime))
            for regime in range(model.n_regimes)
        )

    def _cushion_index(self, cushion: float) -> tuple[int, int, float]:
        """Return the bracketing grid indices and the lower-point weight.

        Written against plain Python floats rather than NumPy scalars: this is
        the innermost operation of the kernel build and the per-call overhead of
        scalar NumPy dominates the whole solve otherwise.
        """

        grid = self._grid_list
        last = len(grid) - 1
        if cushion <= grid[0]:
            return 0, 0, 1.0
        if cushion >= grid[last]:
            return last, last, 1.0
        upper = bisect_left(grid, cushion)
        if upper <= 0:
            return 0, 0, 1.0
        lower = upper - 1
        span = grid[upper] - grid[lower]
        weight = 1.0 if span <= 0.0 else (grid[upper] - cushion) / span
        return lower, upper, weight

    def _next_cushion(
        self, cushion: float, retained: float, gross: float, step_days: int, rate: float
    ) -> float:
        spec = self.spec
        years = step_days / TRADING_DAYS_PER_YEAR
        cost = spec.delever_cost_rate * (1.0 - retained)
        equity_per_notional = cushion - cost
        debt_per_notional = max(retained - equity_per_notional, 0.0)
        financing = (rate + spec.financing_spread) * years * debt_per_notional
        numerator = equity_per_notional + retained * (gross - 1.0) - financing
        return float(numerator / (retained * gross))

    def _build_kernels(
        self,
        model: RegimeModel,
        *,
        rate: float,
        volatility_scale: float,
        max_rung_advance: int,
    ) -> tuple[
        dict[tuple[int, State, Action], dict[State, float]],
        dict[tuple[int, State], tuple[Action, ...]],
    ]:
        """Precompute the exact transition kernel for every step and action."""

        grid = self.rho_grid
        n_rho = grid.size
        n_ret = len(self.ladder)
        n_reg = model.n_regimes
        nodes = np.asarray(model.step_nodes, dtype=np.float64)
        node_probability = 1.0 / nodes.size

        kernels: dict[tuple[int, State, Action], dict[State, float]] = {}
        action_sets: dict[tuple[int, State], tuple[Action, ...]] = {}
        for step, days in enumerate(self.step_days):
            regime_transition = model.step_transition(days)
            volatility = np.asarray(model.daily_volatility) * volatility_scale
            gross = {
                regime: np.exp(volatility[regime] * np.sqrt(days) * nodes)
                for regime in range(n_reg)
            }
            for retention_index in range(n_ret):
                targets = tuple(
                    range(
                        retention_index,
                        min(retention_index + max_rung_advance, n_ret - 1) + 1,
                    )
                )
                for regime in range(n_reg):
                    successors = [
                        (target, float(regime_transition[regime, target]))
                        for target in range(n_reg)
                        if regime_transition[regime, target] > 0.0
                    ]
                    for rho_index in range(n_rho):
                        state: State = (rho_index, retention_index, regime)
                        action_sets[(step, state)] = targets
                        cushion = float(grid[rho_index])
                        for action in targets:
                            retained = (
                                self.ladder[action] / self.ladder[retention_index]
                            )
                            distribution: dict[State, float] = {}
                            for node_index in range(nodes.size):
                                value = self._next_cushion(
                                    cushion,
                                    retained,
                                    float(gross[regime][node_index]),
                                    days,
                                    rate,
                                )
                                low, high, weight = self._cushion_index(value)
                                for next_regime, regime_probability in successors:
                                    mass = node_probability * regime_probability
                                    if weight > 0.0:
                                        key = (low, action, next_regime)
                                        distribution[key] = (
                                            distribution.get(key, 0.0) + mass * weight
                                        )
                                    if weight < 1.0:
                                        key = (high, action, next_regime)
                                        distribution[key] = distribution.get(
                                            key, 0.0
                                        ) + mass * (1.0 - weight)
                            kernels[(step, state, action)] = distribution
        return kernels, action_sets

    @staticmethod
    def _tilt(
        distribution: Mapping[State, float],
        budget: float,
        rank: Sequence[State],
    ) -> dict[State, float]:
        """Move ``budget`` of probability mass toward the worst-ranked state."""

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

    def _build_vertices(
        self,
        kernels: Mapping[tuple[int, State, Action], Mapping[State, float]],
        *,
        n_regimes: int,
        budget: float,
    ) -> dict[tuple[int, State, Action], tuple[Mapping[State, float], ...]]:
        """Precompute a rectangular ambiguity polytope containing the nominal law.

        Two adverse vertices are declared per state and action: one moves a
        fixed probability budget toward the lowest reachable cushion, the other
        toward the highest-volatility regime.  Both are reallocations of the
        nominal kernel over states it already reaches, so the nominal law is a
        member of the set by construction and ``nominal <= robust`` holds
        exactly, as the audit contract requires.
        """

        grid = self.rho_grid
        top_regime = n_regimes - 1
        vertices: dict[
            tuple[int, State, Action], tuple[Mapping[State, float], ...]
        ] = {}
        for key, nominal in kernels.items():
            if budget <= 0.0:
                vertices[key] = (nominal,)
                continue
            downside = self._tilt(
                nominal, budget, sorted(nominal, key=lambda s: (grid[s[0]], s[2]))
            )
            stress = self._tilt(
                nominal,
                budget,
                sorted(nominal, key=lambda s: (-(s[2] == top_regime), grid[s[0]])),
            )
            vertices[key] = (nominal, downside, stress)
        return vertices

    def solve(
        self,
        *,
        cushion: float,
        model: RegimeModel,
        risk_free_rate: float,
        volatility_scale: float = 1.0,
        ambiguity_budget: float = 0.05,
        with_attribution: bool = True,
    ) -> EngineOutput:
        """Solve passive, nominal, and robust reachability for one decision date."""

        maintenance = self._maintenance_rates(model)
        grid = self.rho_grid
        warnings: list[str] = []

        if not np.isfinite(cushion) or cushion <= 0.0:
            return EngineOutput(
                cushion=float(cushion),
                maintenance_rate=float(maintenance[model.current_regime]),
                regime=int(model.current_regime),
                regime_volatility=tuple(
                    model.annualized_volatility(k) for k in range(model.n_regimes)
                ),
                maintenance_rates=maintenance,
                passive_ruin=float("nan"),
                nominal_ruin=float("nan"),
                robust_ruin=float("nan"),
                recommended_retention=float("nan"),
                attribution={},
                warnings=("cushion is not a positive finite number",),
                refused=True,
                refusal_reasons=("initial cushion is not a positive finite number",),
            )

        def ruined(state: State) -> bool:
            return bool(grid[state[0]] < maintenance[state[2]])

        states = tuple(
            (rho, ret, reg)
            for rho in range(grid.size)
            for ret in range(len(self.ladder))
            for reg in range(model.n_regimes)
        )

        horizon = len(self.step_days)
        kernels, action_sets = self._build_kernels(
            model,
            rate=risk_free_rate,
            volatility_scale=volatility_scale,
            max_rung_advance=1,
        )
        initial = self._initial_state(cushion, model)
        if ruined(initial):
            warnings.append(
                "the account is already at or beyond its maintenance boundary"
            )

        def nominal_value_for(
            rates: Sequence[float],
            table: Mapping[tuple[int, State, Action], Mapping[State, float]],
            sets: Mapping[tuple[int, State], tuple[Action, ...]],
        ) -> float:
            def is_ruined(state: State) -> bool:
                return bool(grid[state[0]] < rates[state[2]])

            problem = FiniteStateReachabilityProblem[State, Action](
                horizon=horizon,
                states=states,
                actions=lambda time, state: sets[(time, state)],
                transition=lambda time, state, action: table[(time, state, action)],
                is_ruined=is_ruined,
            )
            return float(
                solve_finite_horizon_reachability(problem).ruin_probability(initial)
            )

        passive_problem = FiniteStateReachabilityProblem[State, Action](
            horizon=horizon,
            states=states,
            actions=lambda time, state: (state[1],),
            transition=lambda time, state, action: kernels[(time, state, action)],
            is_ruined=ruined,
        )
        passive_value = float(
            solve_finite_horizon_reachability(passive_problem).ruin_probability(initial)
        )

        nominal_problem = FiniteStateReachabilityProblem[State, Action](
            horizon=horizon,
            states=states,
            actions=lambda time, state: action_sets[(time, state)],
            transition=lambda time, state, action: kernels[(time, state, action)],
            is_ruined=ruined,
        )
        nominal_value = float(
            solve_finite_horizon_reachability(nominal_problem).ruin_probability(initial)
        )

        vertices = self._build_vertices(
            kernels, n_regimes=model.n_regimes, budget=ambiguity_budget
        )
        robust_problem = RobustFiniteStateReachabilityProblem[State, Action](
            horizon=horizon,
            states=states,
            actions=lambda time, state: action_sets[(time, state)],
            ambiguity_vertices=lambda time, state, action: vertices[
                (time, state, action)
            ],
            is_ruined=ruined,
        )
        robust = solve_robust_finite_horizon_reachability(robust_problem)
        robust_value = float(robust.ruin_probability(initial))
        try:
            recommended = float(self.ladder[int(robust.action(initial, 0))])
        except KeyError:
            recommended = float(self.ladder[initial[1]])

        attribution: dict[str, float] = {}
        if with_attribution:
            static = tuple(
                self.spec.maintenance_rate(model.annualized_volatility(0))
                for _ in maintenance
            )
            attribution["margin_escalation"] = nominal_value - nominal_value_for(
                static, kernels, action_sets
            )
            wide_kernels, wide_sets = self._build_kernels(
                model,
                rate=risk_free_rate,
                volatility_scale=volatility_scale,
                max_rung_advance=len(self.ladder) - 1,
            )
            attribution["defense_capacity"] = nominal_value - nominal_value_for(
                maintenance, wide_kernels, wide_sets
            )
            attribution["active_defense"] = passive_value - nominal_value
            attribution["model_ambiguity"] = robust_value - nominal_value

        return EngineOutput(
            cushion=float(cushion),
            maintenance_rate=float(maintenance[model.current_regime]),
            regime=int(model.current_regime),
            regime_volatility=tuple(
                model.annualized_volatility(k) for k in range(model.n_regimes)
            ),
            maintenance_rates=maintenance,
            passive_ruin=passive_value,
            nominal_ruin=nominal_value,
            robust_ruin=robust_value,
            recommended_retention=recommended,
            attribution=attribution,
            warnings=tuple(warnings),
        )

    def _initial_state(self, cushion: float, model: RegimeModel) -> State:
        low, high, weight = self._cushion_index(cushion)
        index = low if weight >= 0.5 else high
        return (index, 0, int(model.current_regime))


def cushion_from_leverage(leverage: float) -> float:
    """Initial cushion of an account holding ``leverage`` times its equity."""

    if not leverage > 0.0:
        raise ValueError("leverage must be strictly positive")
    return 1.0 / float(leverage)


def regime_key(state: Hashable) -> str:
    """Stable text key for an observed solver state, used by the audit ledger."""

    return "|".join(str(part) for part in tuple(state))  # type: ignore[arg-type]
