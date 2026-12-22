"""Statistical metrics for reachability experiments."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
from numpy.typing import ArrayLike


def _probability_sample(events: ArrayLike, name: str = "events") -> np.ndarray:
    sample = np.asarray(events)
    if sample.ndim != 1 or sample.size == 0:
        raise ValueError(f"{name} must be a nonempty one-dimensional sample")
    if sample.dtype != np.bool_:
        if np.any(~np.isfinite(sample)) or np.any((sample != 0) & (sample != 1)):
            raise ValueError(f"{name} must contain booleans or zeros and ones")
    return np.asarray(sample, dtype=np.bool_)


def wilson_interval(
    successes: int,
    trials: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Wilson score interval for a Bernoulli probability."""

    if isinstance(successes, bool) or isinstance(trials, bool):
        raise ValueError("successes and trials must be integers")
    if int(successes) != successes or int(trials) != trials:
        raise ValueError("successes and trials must be integers")
    successes, trials = int(successes), int(trials)
    if trials <= 0 or successes < 0 or successes > trials:
        raise ValueError("require 0 <= successes <= trials and trials > 0")
    confidence = float(confidence)
    if not np.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    probability = successes / trials
    denominator = 1.0 + z * z / trials
    centre = (probability + z * z / (2.0 * trials)) / denominator
    radius = (
        z
        * np.sqrt(
            probability * (1.0 - probability) / trials + z * z / (4.0 * trials * trials)
        )
        / denominator
    )
    return max(0.0, float(centre - radius)), min(1.0, float(centre + radius))


@dataclass(frozen=True, slots=True)
class RuinEstimate:
    probability: float
    standard_error: float
    confidence_interval: tuple[float, float]
    successes: int
    trials: int


def estimate_ruin_probability(
    ruined: ArrayLike, confidence: float = 0.95
) -> RuinEstimate:
    """Estimate ruin probability with a binomial standard error and interval."""

    sample = _probability_sample(ruined, "ruined")
    count = int(np.sum(sample))
    n = int(sample.size)
    probability = count / n
    standard_error = float(np.sqrt(probability * (1.0 - probability) / n))
    return RuinEstimate(
        probability=probability,
        standard_error=standard_error,
        confidence_interval=wilson_interval(count, n, confidence),
        successes=count,
        trials=n,
    )


def enforced_wealth_gap(
    enforced_wealth: ArrayLike, shadow_wealth: ArrayLike
) -> np.ndarray:
    """Return enforced minus shadow terminal wealth, path by path."""

    enforced = np.asarray(enforced_wealth, dtype=np.float64)
    shadow = np.asarray(shadow_wealth, dtype=np.float64)
    if enforced.ndim != 1 or shadow.ndim != 1 or enforced.shape != shadow.shape:
        raise ValueError("wealth samples must be one-dimensional and equally sized")
    if (
        enforced.size == 0
        or np.any(~np.isfinite(enforced))
        or np.any(~np.isfinite(shadow))
    ):
        raise ValueError("wealth samples must be nonempty and finite")
    result = np.asarray(enforced - shadow, dtype=np.float64)
    result.setflags(write=False)
    return result


def conditional_value_at_risk(losses: ArrayLike, alpha: float = 0.99) -> float:
    """Empirical upper-tail expected loss with fractional boundary weighting."""

    values = np.asarray(losses, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or np.any(~np.isfinite(values)):
        raise ValueError("losses must be a nonempty finite vector")
    alpha = float(alpha)
    if not np.isfinite(alpha) or not 0.0 <= alpha < 1.0:
        raise ValueError("alpha must lie in [0, 1)")
    sorted_losses = np.sort(values)[::-1]
    tail_mass = (1.0 - alpha) * values.size
    full = int(np.floor(tail_mass))
    fraction = tail_mass - full
    weighted_sum = float(np.sum(sorted_losses[:full]))
    if fraction > 0.0:
        weighted_sum += fraction * float(sorted_losses[full])
    # alpha can be so high that fewer than one observations occupy the tail;
    # fractional weighting still returns the worst loss.
    return weighted_sum / tail_mass


@dataclass(frozen=True, slots=True)
class PairedControlValue:
    """Paired passive-minus-active ruin-probability estimate."""

    absolute_risk_reduction: float
    standard_error: float
    confidence_interval: tuple[float, float]
    active_ruin_probability: float
    passive_ruin_probability: float


def paired_control_value(
    active_ruined: ArrayLike,
    passive_ruined: ArrayLike,
    confidence: float = 0.95,
) -> PairedControlValue:
    """Estimate the value of active defence with paired scenario outcomes.

    A positive value means fewer paths reached ruin under active defence.
    Pairing is essential: callers should evaluate both policies on common
    exogenous scenario paths, not merely use the same marginal distribution.
    """

    active = _probability_sample(active_ruined, "active_ruined")
    passive = _probability_sample(passive_ruined, "passive_ruined")
    if active.shape != passive.shape:
        raise ValueError("paired policy samples must have equal length")
    confidence = float(confidence)
    if not np.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    differences = passive.astype(np.float64) - active.astype(np.float64)
    estimate = float(np.mean(differences))
    if differences.size == 1:
        standard_error = 0.0
    else:
        standard_error = float(np.std(differences, ddof=1) / np.sqrt(differences.size))
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    interval = (
        max(-1.0, estimate - z * standard_error),
        min(1.0, estimate + z * standard_error),
    )
    return PairedControlValue(
        absolute_risk_reduction=estimate,
        standard_error=standard_error,
        confidence_interval=(float(interval[0]), float(interval[1])),
        active_ruin_probability=float(np.mean(active)),
        passive_ruin_probability=float(np.mean(passive)),
    )
