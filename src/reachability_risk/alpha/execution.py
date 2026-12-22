"""Retail execution layer: instruments, costs, sizing, and roll mechanics.

The overlay trades one instrument: a listed index put roughly one month out and
roughly five percent out of the money, rolled on the monthly expiry cycle.  A
retail account reaches this through SPX, XSP, or SPY contracts; the study uses
index points so the result does not depend on contract multipliers.

Costs are charged on the way in and, when a position is closed before expiry,
on the way out.  A short-convexity signal never sells naked options; it only
declines to own the hedge.  That restriction is a deliberate limit on what this
study is willing to recommend, not an oversight: a naked short-gamma retail
position has an unbounded loss and its own margin failure mode, which is the
exact event the engine is built to avoid.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from .config import AlphaConfig
from .market_implied import RiskNeutralCalibration, calibrate_nig, nig_put_price


@dataclass(frozen=True, slots=True)
class ExecutionConfig:
    """Cost model for the convexity overlay."""

    half_spread_fraction: float
    commission_fraction: float
    stress_vix_level: float
    stress_extra_half_spread: float

    @classmethod
    def from_alpha_config(cls, config: AlphaConfig) -> "ExecutionConfig":
        return cls(
            half_spread_fraction=config.option_half_spread_fraction,
            commission_fraction=config.option_commission_fraction,
            stress_vix_level=config.stress_vix_level,
            stress_extra_half_spread=config.stress_extra_half_spread,
        )

    def half_spread(self, vix: float) -> float:
        extra = self.stress_extra_half_spread if vix > self.stress_vix_level else 0.0
        return self.half_spread_fraction + extra

    def buy_price(self, mid: float, vix: float) -> float:
        return float(mid * (1.0 + self.half_spread(vix) + self.commission_fraction))

    def sell_price(self, mid: float, vix: float) -> float:
        return float(
            max(mid * (1.0 - self.half_spread(vix) - self.commission_fraction), 0.0)
        )


@dataclass(frozen=True, slots=True)
class OptionQuote:
    """A single dated put quote with its calibration provenance."""

    spot: float
    strike: float
    tenor_years: float
    mid: float
    buy: float
    sell: float
    calibration: RiskNeutralCalibration

    @property
    def moneyness(self) -> float:
        return float(self.strike / self.spot)


def price_put(
    *,
    spot: float,
    moneyness: float,
    tenor_calendar_days: float,
    vix: float,
    skew_index: float,
    risk_free_rate: float,
    dividend_yield: float,
    execution: ExecutionConfig,
) -> OptionQuote:
    """Price a listed index put from the published VIX and SKEW quotes."""

    if spot <= 0.0 or moneyness <= 0.0:
        raise ValueError("spot and moneyness must be strictly positive")
    if tenor_calendar_days <= 0.0:
        raise ValueError("tenor_calendar_days must be strictly positive")
    tenor_years = float(tenor_calendar_days) / 365.25
    volatility = float(vix) / 100.0
    if not math.isfinite(volatility) or volatility <= 0.0:
        raise ValueError("vix must be finite and strictly positive")
    from .market_implied import skewness_from_skew_index

    calibration = calibrate_nig(
        total_variance=volatility**2 * tenor_years,
        skewness=skewness_from_skew_index(skew_index),
        forward_drift=(float(risk_free_rate) - float(dividend_yield)) * tenor_years,
        horizon_years=tenor_years,
    )
    strike = float(spot) * float(moneyness)
    mid = nig_put_price(
        calibration, spot=float(spot), strike=strike, risk_free_rate=risk_free_rate
    )
    return OptionQuote(
        spot=float(spot),
        strike=strike,
        tenor_years=tenor_years,
        mid=mid,
        buy=execution.buy_price(mid, float(vix)),
        sell=execution.sell_price(mid, float(vix)),
        calibration=calibration,
    )


def put_intrinsic(strike: float, spot: float) -> float:
    """Cash settlement value of a European put at expiry."""

    return float(max(float(strike) - float(spot), 0.0))
