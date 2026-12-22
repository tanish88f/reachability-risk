"""Convexity signal derived from the model/market ruin-probability gap.

The gap is standardized against its own trailing history so the thresholds mean
the same thing in 2007 and in 2021.  Every statistic used for standardization
is computed from values observed strictly before the decision date: the window
is closed on the left and open on the right, and a signal is withheld until the
minimum history is available.  That is the only defence against look-ahead that
actually works, so it is enforced structurally here rather than checked later.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, Literal

from .config import AlphaConfig


Decision = Literal["BUY_CONVEXITY", "HOLD", "SELL_CONVEXITY", "ABSTAIN"]


@dataclass(frozen=True, slots=True)
class SignalDecision:
    """One emitted convexity decision and the evidence behind it."""

    decision: Decision
    gap: float
    z_score: float
    intensity: float
    model_ruin: float
    market_ruin: float
    history_length: int
    reasons: tuple[str, ...] = ()

    @property
    def actionable(self) -> bool:
        return self.decision in {"BUY_CONVEXITY", "SELL_CONVEXITY"}


class SignalGenerator:
    """Causal standardizer and threshold rule for the ruin-probability gap."""

    def __init__(self, config: AlphaConfig) -> None:
        self.config = config
        self._history: Deque[float] = deque(maxlen=config.signal_window)

    @property
    def history_length(self) -> int:
        return len(self._history)

    def _statistics(self) -> tuple[float, float]:
        count = len(self._history)
        mean = math.fsum(self._history) / count
        variance = math.fsum((value - mean) ** 2 for value in self._history) / (
            count - 1
        )
        return mean, math.sqrt(max(variance, 0.0))

    def observe(self, gap: float) -> None:
        """Add a realized gap to the trailing window *after* it has been used."""

        if math.isfinite(gap):
            self._history.append(float(gap))

    def evaluate(
        self, *, model_ruin: float, market_ruin: float, reasons: tuple[str, ...] = ()
    ) -> SignalDecision:
        """Emit a decision without consuming the current observation.

        The caller must invoke :meth:`observe` afterwards.  Splitting the two
        steps makes it impossible for the current gap to enter its own
        standardization.
        """

        gap = float(model_ruin) - float(market_ruin)
        if not math.isfinite(gap):
            return SignalDecision(
                decision="ABSTAIN",
                gap=float("nan"),
                z_score=float("nan"),
                intensity=0.0,
                model_ruin=float(model_ruin),
                market_ruin=float(market_ruin),
                history_length=len(self._history),
                reasons=reasons + ("gap is not finite",),
            )
        if len(self._history) < self.config.signal_min_periods:
            return SignalDecision(
                decision="ABSTAIN",
                gap=gap,
                z_score=float("nan"),
                intensity=0.0,
                model_ruin=float(model_ruin),
                market_ruin=float(market_ruin),
                history_length=len(self._history),
                reasons=reasons + ("insufficient trailing history to standardize",),
            )

        mean, deviation = self._statistics()
        if deviation <= 0.0:
            z_score = 0.0
        else:
            z_score = (gap - mean) / deviation

        if z_score >= self.config.buy_threshold:
            decision: Decision = "BUY_CONVEXITY"
            intensity = min(
                (z_score - self.config.buy_threshold) / 1.0 + 1.0,
                self.config.max_hedge_notional_fraction
                / max(self.config.base_hedge_notional_fraction, 1e-12),
            )
        elif z_score <= self.config.sell_threshold:
            decision = "SELL_CONVEXITY"
            intensity = 0.0
        else:
            decision = "HOLD"
            intensity = 1.0

        return SignalDecision(
            decision=decision,
            gap=gap,
            z_score=float(z_score),
            intensity=float(intensity),
            model_ruin=float(model_ruin),
            market_ruin=float(market_ruin),
            history_length=len(self._history),
            reasons=reasons,
        )
