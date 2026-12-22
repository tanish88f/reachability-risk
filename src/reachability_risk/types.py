"""Typed domain objects for enforced-wealth reachability models.

The core implementation uses *dollar-valued* risky positions rather than units.
This keeps the state compact: a market return multiplies each position and a
defence action is a vector of dollar trades.  ``cash < 0`` denotes drawn
unsecured funding.  Shadow positions follow the intended, unconstrained book;
enforced positions include defence trades, while execution costs, redemptions,
and funding charges enter the enforced cash and wealth ledger.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Hashable, Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatVector = NDArray[np.float64]
BoolVector = NDArray[np.bool_]


def _readonly_float_vector(value: ArrayLike, name: str) -> FloatVector:
    vector = np.asarray(value, dtype=np.float64)
    if vector.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional vector")
    if vector.size == 0:
        raise ValueError(f"{name} cannot be empty")
    if np.any(np.isnan(vector)):
        raise ValueError(f"{name} cannot contain NaN")
    vector = np.array(vector, dtype=np.float64, copy=True)
    vector.setflags(write=False)
    return vector


def _readonly_bool_vector(value: ArrayLike, name: str) -> BoolVector:
    vector = np.asarray(value, dtype=np.bool_)
    if vector.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional vector")
    if vector.size == 0:
        raise ValueError(f"{name} cannot be empty")
    vector = np.array(vector, dtype=np.bool_, copy=True)
    vector.setflags(write=False)
    return vector


def _finite_scalar(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


@dataclass(frozen=True, slots=True)
class LiquiditySpec:
    """Finite-liquidity execution model inputs.

    ``dollar_depth`` is the executable reference depth/volume for each asset.
    The cost of a dollar trade :math:`q_i` is

    .. math::

        |q_i| s_i + \\eta_i |q_i|
        (|q_i| / D_i)^{\\gamma-1}.

    This nests linear spread costs and a convex temporary-impact term.  The
    formula is deliberately transparent and does not claim a universal impact
    law; callers can stress every input by state.
    """

    dollar_depth: FloatVector
    half_spread_bps: FloatVector
    impact_coefficient: FloatVector
    impact_exponent: float = 1.5
    max_trade_dollars: FloatVector | None = None

    def __post_init__(self) -> None:
        depth = _readonly_float_vector(self.dollar_depth, "dollar_depth")
        spread = _readonly_float_vector(self.half_spread_bps, "half_spread_bps")
        impact = _readonly_float_vector(self.impact_coefficient, "impact_coefficient")
        if not (depth.size == spread.size == impact.size):
            raise ValueError("liquidity vectors must have equal length")
        if np.any(~np.isfinite(depth)) or np.any(depth <= 0.0):
            raise ValueError("dollar_depth must be finite and strictly positive")
        if np.any(~np.isfinite(spread)) or np.any(spread < 0.0):
            raise ValueError("half_spread_bps must be finite and nonnegative")
        if np.any(~np.isfinite(impact)) or np.any(impact < 0.0):
            raise ValueError("impact_coefficient must be finite and nonnegative")
        exponent = _finite_scalar(self.impact_exponent, "impact_exponent")
        if exponent < 1.0:
            raise ValueError("impact_exponent must be at least one")
        capacity = self.max_trade_dollars
        if capacity is not None:
            capacity = _readonly_float_vector(capacity, "max_trade_dollars")
            if capacity.size != depth.size:
                raise ValueError(
                    "max_trade_dollars and liquidity vectors must have equal length"
                )
            if np.any(~np.isfinite(capacity)) or np.any(capacity < 0.0):
                raise ValueError("max_trade_dollars must be finite and nonnegative")
        object.__setattr__(self, "dollar_depth", depth)
        object.__setattr__(self, "half_spread_bps", spread)
        object.__setattr__(self, "impact_coefficient", impact)
        object.__setattr__(self, "impact_exponent", exponent)
        object.__setattr__(self, "max_trade_dollars", capacity)

    @property
    def n_assets(self) -> int:
        return int(self.dollar_depth.size)

    def cost_components(self, trades: ArrayLike) -> FloatVector:
        """Return nonnegative per-asset execution costs."""

        trade = _readonly_float_vector(trades, "trades")
        if trade.size != self.n_assets:
            raise ValueError("trades and liquidity vectors must have equal length")
        if np.any(~np.isfinite(trade)):
            raise ValueError("trades must be finite")
        if not self.trade_is_feasible(trade):
            raise ValueError("trade exceeds declared per-step execution capacity")
        absolute = np.abs(trade)
        spread_cost = absolute * self.half_spread_bps / 10_000.0
        participation = absolute / self.dollar_depth
        with np.errstate(over="ignore", invalid="ignore"):
            impact_cost = (
                self.impact_coefficient
                * absolute
                * np.power(participation, self.impact_exponent - 1.0)
            )
            costs = np.asarray(spread_cost + impact_cost, dtype=np.float64)
        if np.any(~np.isfinite(costs)):
            raise OverflowError("execution cost overflowed; rescale the model")
        costs.setflags(write=False)
        return costs

    def trade_is_feasible(self, trades: ArrayLike, *, tolerance: float = 1e-10) -> bool:
        """Return whether a trade fits the declared per-step venue capacity."""

        trade = _readonly_float_vector(trades, "trades")
        if trade.size != self.n_assets:
            raise ValueError("trades and liquidity vectors must have equal length")
        if np.any(~np.isfinite(trade)):
            raise ValueError("trades must be finite")
        tolerance = float(tolerance)
        if not np.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("tolerance must be finite and nonnegative")
        if self.max_trade_dollars is None:
            return True
        return bool(np.all(np.abs(trade) <= self.max_trade_dollars + tolerance))

    def execution_cost(self, trades: ArrayLike) -> float:
        """Return total spread plus temporary-impact cost."""

        return float(np.sum(self.cost_components(trades), dtype=np.float64))


@dataclass(frozen=True, slots=True)
class ConstraintSet:
    """State-contingent institutional constraints.

    The arrays are asset-level.  Margin and eligible collateral are evaluated
    on absolute and positive risky positions respectively.  Cash can be posted
    as collateral; negative cash consumes ``funding_limit``.  Mandates are
    expressed as risky-position weights relative to positive net wealth.
    """

    margin_rates: FloatVector
    collateral_haircuts: FloatVector
    collateral_eligible: BoolVector
    funding_limit: float
    collateral_call: float
    redemption_due: float
    max_leverage: float
    mandate_min_weights: FloatVector
    mandate_max_weights: FloatVector
    minimum_cash: float = -np.inf

    def __post_init__(self) -> None:
        margins = _readonly_float_vector(self.margin_rates, "margin_rates")
        haircuts = _readonly_float_vector(
            self.collateral_haircuts, "collateral_haircuts"
        )
        eligible = _readonly_bool_vector(
            self.collateral_eligible, "collateral_eligible"
        )
        lower = _readonly_float_vector(self.mandate_min_weights, "mandate_min_weights")
        upper = _readonly_float_vector(self.mandate_max_weights, "mandate_max_weights")
        sizes = {margins.size, haircuts.size, eligible.size, lower.size, upper.size}
        if len(sizes) != 1:
            raise ValueError("all constraint vectors must have equal length")
        if np.any(~np.isfinite(margins)) or np.any(margins < 0.0):
            raise ValueError("margin_rates must be finite and nonnegative")
        if np.any(~np.isfinite(haircuts)) or np.any(
            (haircuts < 0.0) | (haircuts > 1.0)
        ):
            raise ValueError("collateral_haircuts must lie in [0, 1]")
        if np.any(np.isnan(lower)) or np.any(np.isnan(upper)):
            raise ValueError("mandate weights cannot contain NaN")
        if np.any(lower > upper):
            raise ValueError("mandate_min_weights cannot exceed maximum weights")

        funding_limit = float(self.funding_limit)
        collateral_call = float(self.collateral_call)
        redemption_due = float(self.redemption_due)
        max_leverage = float(self.max_leverage)
        minimum_cash = float(self.minimum_cash)
        if np.isnan(funding_limit) or funding_limit < 0.0:
            raise ValueError("funding_limit must be nonnegative")
        if not np.isfinite(collateral_call) or collateral_call < 0.0:
            raise ValueError("collateral_call must be finite and nonnegative")
        if not np.isfinite(redemption_due) or redemption_due < 0.0:
            raise ValueError("redemption_due must be finite and nonnegative")
        if np.isnan(max_leverage) or max_leverage <= 0.0:
            raise ValueError("max_leverage must be strictly positive")
        if np.isnan(minimum_cash) or minimum_cash == np.inf:
            raise ValueError("minimum_cash must be finite or negative infinity")

        object.__setattr__(self, "margin_rates", margins)
        object.__setattr__(self, "collateral_haircuts", haircuts)
        object.__setattr__(self, "collateral_eligible", eligible)
        object.__setattr__(self, "mandate_min_weights", lower)
        object.__setattr__(self, "mandate_max_weights", upper)
        object.__setattr__(self, "funding_limit", funding_limit)
        object.__setattr__(self, "collateral_call", collateral_call)
        object.__setattr__(self, "redemption_due", redemption_due)
        object.__setattr__(self, "max_leverage", max_leverage)
        object.__setattr__(self, "minimum_cash", minimum_cash)

    @property
    def n_assets(self) -> int:
        return int(self.margin_rates.size)

    @classmethod
    def unconstrained(cls, n_assets: int) -> "ConstraintSet":
        """Construct a permissive constraint set for controlled experiments."""

        if isinstance(n_assets, bool) or int(n_assets) != n_assets or n_assets <= 0:
            raise ValueError("n_assets must be a positive integer")
        n = int(n_assets)
        return cls(
            margin_rates=np.zeros(n),
            collateral_haircuts=np.zeros(n),
            collateral_eligible=np.ones(n, dtype=bool),
            funding_limit=np.inf,
            collateral_call=0.0,
            redemption_due=0.0,
            max_leverage=np.inf,
            mandate_min_weights=np.full(n, -np.inf),
            mandate_max_weights=np.full(n, np.inf),
            minimum_cash=-np.inf,
        )


@dataclass(frozen=True, slots=True)
class DecisionContext:
    """Information observable to a defence policy before the next return shock."""

    liquidity: LiquiditySpec
    constraints: ConstraintSet
    cash_rate: float = 0.0
    funding_rate: float = 0.0
    label: str = ""

    def __post_init__(self) -> None:
        if self.liquidity.n_assets != self.constraints.n_assets:
            raise ValueError("liquidity and constraint dimensions must match")
        cash_rate = _finite_scalar(self.cash_rate, "cash_rate")
        funding_rate = _finite_scalar(self.funding_rate, "funding_rate")
        if cash_rate <= -1.0 or funding_rate <= -1.0:
            raise ValueError("cash and funding rates must exceed -100%")
        object.__setattr__(self, "cash_rate", cash_rate)
        object.__setattr__(self, "funding_rate", funding_rate)

    @property
    def n_assets(self) -> int:
        return self.liquidity.n_assets


@dataclass(frozen=True, slots=True)
class MarketStep:
    """One realized market transition.

    A policy observes ``context`` but never ``returns``. The hidden outcome is
    sampled only after action selection, preventing look-ahead while permitting
    an explicitly action-responsive environment.
    """

    returns: FloatVector
    context: DecisionContext
    next_regime: Hashable = 0
    next_context: DecisionContext | None = None
    reference_returns: FloatVector | None = None
    reference_redemption_due: float | None = None
    reference_cash_rate: float | None = None
    reference_funding_rate: float | None = None

    def __post_init__(self) -> None:
        returns = _readonly_float_vector(self.returns, "returns")
        if returns.size != self.context.n_assets:
            raise ValueError("returns and context dimensions must match")
        if (
            self.next_context is not None
            and self.next_context.n_assets != self.context.n_assets
        ):
            raise ValueError("current and next context dimensions must match")
        if np.any(~np.isfinite(returns)) or np.any(returns <= -1.0):
            raise ValueError("returns must be finite and strictly greater than -1")
        reference_returns = self.reference_returns
        if reference_returns is not None:
            reference_returns = _readonly_float_vector(
                reference_returns, "reference_returns"
            )
            if reference_returns.size != returns.size:
                raise ValueError("returns and reference_returns dimensions must match")
            if np.any(~np.isfinite(reference_returns)) or np.any(
                reference_returns <= -1.0
            ):
                raise ValueError(
                    "reference_returns must be finite and strictly greater than -1"
                )
        reference_redemption = self.reference_redemption_due
        if reference_redemption is not None:
            reference_redemption = float(reference_redemption)
            if not np.isfinite(reference_redemption) or reference_redemption < 0.0:
                raise ValueError(
                    "reference_redemption_due must be finite and nonnegative"
                )
        reference_cash_rate = self.reference_cash_rate
        if reference_cash_rate is not None:
            reference_cash_rate = _finite_scalar(
                reference_cash_rate, "reference_cash_rate"
            )
            if reference_cash_rate <= -1.0:
                raise ValueError("reference_cash_rate must exceed -100%")
        reference_funding_rate = self.reference_funding_rate
        if reference_funding_rate is not None:
            reference_funding_rate = _finite_scalar(
                reference_funding_rate, "reference_funding_rate"
            )
            if reference_funding_rate <= -1.0:
                raise ValueError("reference_funding_rate must exceed -100%")
        try:
            hash(self.next_regime)
        except TypeError as exc:
            raise ValueError("next_regime must be hashable") from exc
        object.__setattr__(self, "returns", returns)
        object.__setattr__(self, "reference_returns", reference_returns)
        object.__setattr__(self, "reference_redemption_due", reference_redemption)
        object.__setattr__(self, "reference_cash_rate", reference_cash_rate)
        object.__setattr__(self, "reference_funding_rate", reference_funding_rate)

    @property
    def enforcement_context(self) -> DecisionContext:
        """Context revealed after the shock and used for final enforcement."""

        return self.context if self.next_context is None else self.next_context

    @property
    def shadow_returns(self) -> FloatVector:
        """Exogenous reference returns used by the no-defence comparator.

        ``returns`` may include action-induced price response.  Environments
        with action-dependent outcomes must therefore supply
        ``reference_returns`` from the common exogenous tape.  Omitting it is
        an explicit assertion that the defence action does not alter returns.
        """

        return (
            self.returns if self.reference_returns is None else self.reference_returns
        )

    @property
    def shadow_redemption_due(self) -> float:
        """External drain on the common no-defence reference ledger."""

        if self.reference_redemption_due is not None:
            return self.reference_redemption_due
        return self.enforcement_context.constraints.redemption_due

    @property
    def shadow_cash_rate(self) -> float:
        """Common reference rate for nonnegative shadow cash."""

        return (
            self.context.cash_rate
            if self.reference_cash_rate is None
            else self.reference_cash_rate
        )

    @property
    def shadow_funding_rate(self) -> float:
        """Common reference rate for negative shadow cash."""

        return (
            self.context.funding_rate
            if self.reference_funding_rate is None
            else self.reference_funding_rate
        )


@dataclass(frozen=True, slots=True)
class MarketOutcome:
    """Hidden outcome sampled only after a defense action is selected."""

    returns: FloatVector
    next_regime: Hashable = 0
    next_context: DecisionContext | None = None
    reference_returns: FloatVector | None = None
    reference_redemption_due: float | None = None
    reference_cash_rate: float | None = None
    reference_funding_rate: float | None = None

    def __post_init__(self) -> None:
        returns = _readonly_float_vector(self.returns, "returns")
        if np.any(~np.isfinite(returns)) or np.any(returns <= -1.0):
            raise ValueError("returns must be finite and strictly greater than -1")
        if self.next_context is not None and self.next_context.n_assets != returns.size:
            raise ValueError("returns and next_context dimensions must match")
        reference_returns = self.reference_returns
        if reference_returns is not None:
            reference_returns = _readonly_float_vector(
                reference_returns, "reference_returns"
            )
            if reference_returns.size != returns.size:
                raise ValueError("returns and reference_returns dimensions must match")
            if np.any(~np.isfinite(reference_returns)) or np.any(
                reference_returns <= -1.0
            ):
                raise ValueError(
                    "reference_returns must be finite and strictly greater than -1"
                )
        reference_redemption = self.reference_redemption_due
        if reference_redemption is not None:
            reference_redemption = float(reference_redemption)
            if not np.isfinite(reference_redemption) or reference_redemption < 0.0:
                raise ValueError(
                    "reference_redemption_due must be finite and nonnegative"
                )
        reference_cash_rate = self.reference_cash_rate
        if reference_cash_rate is not None:
            reference_cash_rate = _finite_scalar(
                reference_cash_rate, "reference_cash_rate"
            )
            if reference_cash_rate <= -1.0:
                raise ValueError("reference_cash_rate must exceed -100%")
        reference_funding_rate = self.reference_funding_rate
        if reference_funding_rate is not None:
            reference_funding_rate = _finite_scalar(
                reference_funding_rate, "reference_funding_rate"
            )
            if reference_funding_rate <= -1.0:
                raise ValueError("reference_funding_rate must exceed -100%")
        try:
            hash(self.next_regime)
        except TypeError as exc:
            raise ValueError("next_regime must be hashable") from exc
        object.__setattr__(self, "returns", returns)
        object.__setattr__(self, "reference_returns", reference_returns)
        object.__setattr__(self, "reference_redemption_due", reference_redemption)
        object.__setattr__(self, "reference_cash_rate", reference_cash_rate)
        object.__setattr__(self, "reference_funding_rate", reference_funding_rate)


@dataclass(frozen=True, slots=True)
class DefenseAction:
    """Dollar trades executed before a market transition."""

    trades: FloatVector
    label: str = ""

    def __post_init__(self) -> None:
        trades = _readonly_float_vector(self.trades, "trades")
        if np.any(~np.isfinite(trades)):
            raise ValueError("trades must be finite")
        object.__setattr__(self, "trades", trades)

    @classmethod
    def hold(cls, n_assets: int, label: str = "hold") -> "DefenseAction":
        if isinstance(n_assets, bool) or int(n_assets) != n_assets or n_assets <= 0:
            raise ValueError("n_assets must be a positive integer")
        return cls(np.zeros(int(n_assets), dtype=np.float64), label=label)


@dataclass(frozen=True, slots=True)
class PortfolioState:
    """Joint shadow/enforced balance-sheet state."""

    t: int
    positions: FloatVector
    cash: float
    shadow_positions: FloatVector
    shadow_cash: float
    regime: Hashable = 0
    ruined: bool = False
    cumulative_execution_cost: float = 0.0
    cumulative_redemptions: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.t, bool) or int(self.t) != self.t or self.t < 0:
            raise ValueError("t must be a nonnegative integer")
        positions = _readonly_float_vector(self.positions, "positions")
        shadow_positions = _readonly_float_vector(
            self.shadow_positions, "shadow_positions"
        )
        if positions.size != shadow_positions.size:
            raise ValueError("enforced and shadow positions must have equal length")
        if np.any(~np.isfinite(positions)) or np.any(~np.isfinite(shadow_positions)):
            raise ValueError("positions must be finite")
        cash = _finite_scalar(self.cash, "cash")
        shadow_cash = _finite_scalar(self.shadow_cash, "shadow_cash")
        execution_cost = _finite_scalar(
            self.cumulative_execution_cost, "cumulative_execution_cost"
        )
        redemptions = _finite_scalar(
            self.cumulative_redemptions, "cumulative_redemptions"
        )
        if execution_cost < 0.0 or redemptions < 0.0:
            raise ValueError("cumulative costs and redemptions must be nonnegative")
        try:
            hash(self.regime)
        except TypeError as exc:
            raise ValueError("regime must be hashable") from exc
        object.__setattr__(self, "t", int(self.t))
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "shadow_positions", shadow_positions)
        object.__setattr__(self, "cash", cash)
        object.__setattr__(self, "shadow_cash", shadow_cash)
        object.__setattr__(self, "cumulative_execution_cost", execution_cost)
        object.__setattr__(self, "cumulative_redemptions", redemptions)

    @classmethod
    def initial(
        cls,
        positions: ArrayLike,
        cash: float,
        *,
        shadow_positions: ArrayLike | None = None,
        shadow_cash: float | None = None,
        regime: Hashable = 0,
    ) -> "PortfolioState":
        enforced = _readonly_float_vector(positions, "positions")
        shadow = enforced if shadow_positions is None else shadow_positions
        return cls(
            t=0,
            positions=enforced,
            cash=cash,
            shadow_positions=shadow,
            shadow_cash=cash if shadow_cash is None else shadow_cash,
            regime=regime,
        )

    @property
    def n_assets(self) -> int:
        return int(self.positions.size)

    @property
    def enforced_wealth(self) -> float:
        return float(self.cash + np.sum(self.positions, dtype=np.float64))

    @property
    def shadow_wealth(self) -> float:
        return float(self.shadow_cash + np.sum(self.shadow_positions, dtype=np.float64))

    @property
    def gross_exposure(self) -> float:
        return float(np.sum(np.abs(self.positions), dtype=np.float64))

    @property
    def leverage(self) -> float:
        wealth = self.enforced_wealth
        if wealth <= 0.0:
            return np.inf if self.gross_exposure > 0.0 else 0.0
        return self.gross_exposure / wealth


@dataclass(frozen=True, slots=True)
class ConstraintReport:
    """Signed buffers; negative values indicate a constraint breach."""

    survival_buffer: float
    margin_buffer: float
    funding_buffer: float
    collateral_buffer: float
    redemption_buffer: float
    leverage_buffer: float
    mandate_lower_buffer: float
    mandate_upper_buffer: float
    cash_buffer: float
    margin_required: float
    available_collateral: float
    violations: tuple[str, ...] = field(default_factory=tuple)

    @property
    def feasible(self) -> bool:
        return not self.violations


@dataclass(frozen=True, slots=True)
class TransitionResult:
    """Auditable result of one enforced-wealth transition."""

    state: PortfolioState
    constraints: ConstraintReport
    action: DefenseAction
    execution_cost: float
    shadow_ruined: bool
    newly_ruined: bool


@dataclass(frozen=True, slots=True)
class PolicyEvaluation:
    """Monte Carlo output for a single defence policy."""

    n_paths: int
    horizon: int
    ruin_probability: float
    ruin_standard_error: float
    ruin_confidence_interval: tuple[float, float]
    shadow_ruin_probability: float
    mean_final_enforced_wealth: float
    mean_final_shadow_wealth: float
    mean_wealth_gap: float
    mean_execution_cost: float
    mean_time_to_ruin: float
    constraint_breach_counts: Mapping[str, int]
    ruined: BoolVector
    shadow_ruined: BoolVector
    final_enforced_wealth: FloatVector
    final_shadow_wealth: FloatVector
    execution_costs: FloatVector
    times_to_ruin: FloatVector

    def __post_init__(self) -> None:
        if self.n_paths <= 0 or self.horizon < 0:
            raise ValueError("invalid Monte Carlo dimensions")
        for name in (
            "ruined",
            "shadow_ruined",
            "final_enforced_wealth",
            "final_shadow_wealth",
            "execution_costs",
            "times_to_ruin",
        ):
            value = getattr(self, name)
            if name in {"ruined", "shadow_ruined"}:
                array = _readonly_bool_vector(value, name)
            else:
                array = _readonly_float_vector(value, name)
            if array.size != self.n_paths:
                raise ValueError(f"{name} must contain n_paths observations")
            object.__setattr__(self, name, array)
        counts: dict[str, int] = {}
        for name, count in self.constraint_breach_counts.items():
            if not isinstance(name, str) or not name:
                raise ValueError("constraint breach names must be nonempty strings")
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError(
                    "constraint breach counts must be nonnegative integers"
                )
            counts[name] = count
        object.__setattr__(self, "constraint_breach_counts", MappingProxyType(counts))
