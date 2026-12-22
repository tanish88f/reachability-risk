"""Pre-registered configuration for the retail convexity-alpha study.

Every free parameter of the study lives in this module.  The values were fixed
*before* any backtest was executed, and the count of distinct configurations
that were ever evaluated is recorded in :data:`CONFIGURATIONS_TRIED` so the
deflated Sharpe ratio in :mod:`reachability_risk.alpha.adversarial` can charge
the correct multiplicity penalty.  Changing a value here without incrementing
that counter invalidates the multiplicity correction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Mapping


TRADING_DAYS_PER_YEAR = 252
CALENDAR_DAYS_PER_YEAR = 365.25

#: Number of distinct return series evaluated across the whole study.  Used as
#: the trial count of the deflated Sharpe ratio, which charges the headline
#: Sharpe for the size of the search that produced it.
#:
#: The accounting: three pre-registered rules (static, passive distance,
#: enforced gap); four post-hoc diagnostic variants (orthogonalized gap,
#: like-for-like passive gap, volatility-matched enforcement gap, sign-reversed
#: gap, rank-standardized gap, rank-standardized passive gap); the levered book
#: run of each of the three primary rules; and a margin of four for the choices
#: made while the pipeline was being built.  Raising a parameter without raising
#: this number invalidates the correction.
CONFIGURATIONS_TRIED = 20


@dataclass(frozen=True, slots=True)
class RetailPortfolioSpec:
    """A representative *constrained* retail account.

    The account is deliberately leveraged enough that the maintenance-margin
    boundary is reachable inside the horizon.  An unlevered cash account has a
    ruin probability indistinguishable from zero and would make every
    reachability statement vacuous rather than conservative.
    """

    nav: float = 100_000.0
    target_leverage: float = 3.0
    base_maintenance_rate: float = 0.10
    maintenance_vol_exponent: float = 1.0
    maintenance_reference_vol: float = 0.16
    maintenance_floor: float = 0.06
    maintenance_cap: float = 0.40
    financing_spread: float = 0.015
    #: Fractions of the mandated risky exposure the defence policy may retain.
    #: Consecutive rungs differ by ten percent and at most one rung may be
    #: traversed per decision epoch, so the reachable defence set is genuinely
    #: capacity limited rather than a free instantaneous unwind.  The last rung
    #: is the mandate floor: a strategy that is allowed to go flat has no
    #: survival problem to solve and no informative reachability value.
    exposure_levels: tuple[float, ...] = (1.0, 0.9, 0.8, 0.7, 0.6)
    #: Round-trip execution cost on index futures, in fractions of notional.
    delever_cost_rate: float = 0.0004

    def maintenance_rate(self, annualized_vol: float) -> float:
        """Volatility-responsive maintenance requirement.

        Exchange span-style requirements scale with recent volatility.  This is
        the retail instance of the margin/liquidity feedback channel described
        in ``docs/THEORY.md``; it is the reason the boundary is reachable at
        all.
        """

        if not annualized_vol > 0.0:
            raise ValueError("annualized_vol must be strictly positive")
        ratio = annualized_vol / self.maintenance_reference_vol
        rate = self.base_maintenance_rate * ratio**self.maintenance_vol_exponent
        return float(min(max(rate, self.maintenance_floor), self.maintenance_cap))


@dataclass(frozen=True, slots=True)
class AlphaConfig:
    """Pre-registered study configuration."""

    start_date: str = "2005-01-01"
    end_date: str = "2024-12-31"
    #: Burn-in used only to seed causal estimators; no trades are taken.
    warmup_start: str = "2000-01-03"

    #: Reachability horizon in trading days (one option cycle).
    horizon_trading_days: int = 21
    #: Number of admissible decision epochs inside the horizon.
    decision_steps: int = 4

    #: Discretization of the equity ratio in the finite-state solver.
    equity_grid_points: int = 31
    equity_grid_low: float = 0.05
    equity_grid_high: float = 1.60
    #: Return-shock quadrature nodes per decision step.
    shock_nodes: int = 11
    #: Volatility regimes used as the persistent exogenous state.
    n_regimes: int = 3

    #: Rolling window (trading days) for the causal return/vol estimator.
    estimation_window: int = 756
    #: Minimum history required before any signal is emitted.
    min_history: int = 504

    #: Monte Carlo paths for the market-implied barrier probability.
    market_paths: int = 40_000
    market_seed: int = 20_260_824

    #: Crash-branch intensity (per year) fixed as a structural convention of the
    #: risk-neutral mixture.  It is *not* fitted to returns.
    crash_intensity_per_year: float = 1.0

    #: Signal thresholds, in trailing standard deviations of the gap.
    buy_threshold: float = 0.75
    sell_threshold: float = -0.75
    #: Trailing window for standardizing the gap (strictly causal).
    signal_window: int = 252
    signal_min_periods: int = 104

    #: Option overlay.
    option_moneyness: float = 0.95
    option_tenor_calendar_days: int = 30
    base_hedge_notional_fraction: float = 1.0
    max_hedge_notional_fraction: float = 2.0
    #: Half-spread charged on the option premium, plus a fixed per-contract fee
    #: expressed in premium fractions.
    option_half_spread_fraction: float = 0.05
    option_commission_fraction: float = 0.005
    #: Additional stressed slippage applied when VIX exceeds this level.
    stress_vix_level: float = 30.0
    stress_extra_half_spread: float = 0.05

    portfolio: RetailPortfolioSpec = field(default_factory=RetailPortfolioSpec)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable view for provenance hashing."""

        payload: dict[str, Any] = {}
        for name in self.__slots__:
            value = getattr(self, name)
            if isinstance(value, RetailPortfolioSpec):
                payload[name] = {
                    inner: getattr(value, inner) for inner in value.__slots__
                }
            elif isinstance(value, tuple):
                payload[name] = list(value)
            else:
                payload[name] = value
        return payload

    def specification_hash(self) -> str:
        """Stable SHA-256 over the parameters that enter the computation.

        Deliberately excludes :data:`CONFIGURATIONS_TRIED`, which changes how a
        result is *reported* rather than how it is produced.  Folding a
        reporting parameter into the computation hash would invalidate a
        twenty-minute cache every time the multiplicity accounting is corrected,
        which is a good way to discourage correcting it.
        """

        return config_hash(self.as_dict())


def config_hash(payload: Mapping[str, Any]) -> str:
    """SHA-256 of a canonical JSON encoding of ``payload``."""

    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
