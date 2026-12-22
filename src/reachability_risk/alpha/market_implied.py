"""Option-implied ruin probability for the representative retail account.

The risk-neutral law of the horizon log return is a normal inverse Gaussian
(NIG) Levy process calibrated to three published quantities:

* the forward/martingale condition implied by the risk-free rate and the
  dividend yield;
* the 30-day variance implied by VIX; and
* the 30-day risk-neutral skewness implied by the CBOE SKEW index, whose
  published definition is ``SKEW = 100 - 10 * skewness``.

NIG is used rather than a Gram-Charlier expansion (which goes negative in
exactly the tail this study prices) or a two-point jump mixture (which can only
reach the published skewness by positing an implausibly large jump).  It is a
proper density with semi-heavy tails, it is infinitely divisible so the daily
path simulation is exact rather than approximate, and it is closed under the
Esscher transform so European puts have a closed form.

The family links kurtosis to skewness: NIG requires excess kurtosis of at least
``5/3`` times squared skewness.  The calibration takes the *minimum-kurtosis*
NIG consistent with the published variance and skewness, subject to one stated
numerical guard on the asymmetry ratio.  This is a modelling convention and is
recorded as such in every audit record the pipeline emits.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy import special, stats


#: Guard on ``beta / alpha``.  The NIG density degenerates as this ratio
#: approaches one, so the calibration stops just short of the boundary.
ASYMMETRY_GUARD = 0.9
#: Cap on the NIG scale invariant ``delta * gamma``.  Reached only when the
#: published skewness is near zero, where the law is numerically Gaussian.
MAX_SCALE_INVARIANT = 400.0
_MIN_ABS_SKEWNESS = 1e-3


def skewness_from_skew_index(skew_index: float) -> float:
    """Risk-neutral skewness implied by the CBOE SKEW index."""

    value = float(skew_index)
    if not math.isfinite(value):
        raise ValueError("skew_index must be finite")
    return (100.0 - value) / 10.0


@dataclass(frozen=True, slots=True)
class RiskNeutralCalibration:
    """A calibrated NIG law for the horizon log return.

    ``alpha``, ``beta``, ``delta`` and ``mu`` are the classical NIG parameters;
    ``shape_a`` and ``shape_b`` are the corresponding SciPy shape arguments
    ``alpha * delta`` and ``beta * delta``.
    """

    horizon_years: float
    total_variance: float
    target_skewness: float
    alpha: float
    beta: float
    delta: float
    mu: float
    warnings: tuple[str, ...] = ()

    @property
    def shape_a(self) -> float:
        return self.alpha * self.delta

    @property
    def shape_b(self) -> float:
        return self.beta * self.delta

    @property
    def gamma(self) -> float:
        return math.sqrt(self.alpha**2 - self.beta**2)

    def distribution(self, fraction: float = 1.0) -> stats.rv_continuous:
        """Frozen law of the increment over ``fraction`` of the horizon."""

        if not 0.0 < fraction <= 1.0:
            raise ValueError("fraction must lie in (0, 1]")
        return stats.norminvgauss(
            self.shape_a * fraction,
            self.shape_b * fraction,
            loc=self.mu * fraction,
            scale=self.delta * fraction,
        )

    def moments(self) -> tuple[float, float, float, float]:
        """Mean, variance, skewness, and excess kurtosis of the horizon law."""

        mean, variance, skewness, kurtosis = self.distribution().stats(moments="mvsk")
        return float(mean), float(variance), float(skewness), float(kurtosis)

    def forward_condition(self) -> float:
        """``log E_Q[exp(X)]``, which must equal ``(r - q) * horizon``."""

        tilted = self.alpha**2 - (self.beta + 1.0) ** 2
        if tilted <= 0.0:
            raise ValueError("the Esscher tilt leaves the NIG domain")
        return float(self.mu + self.delta * (self.gamma - math.sqrt(tilted)))


def calibrate_nig(
    *,
    total_variance: float,
    skewness: float,
    forward_drift: float,
    horizon_years: float,
    asymmetry: float = ASYMMETRY_GUARD,
) -> RiskNeutralCalibration:
    """Calibrate the minimum-kurtosis NIG matching variance and skewness.

    Writing ``zeta = beta / alpha`` and ``xi = delta * gamma``, the NIG moments
    give ``skewness = 3 * zeta / sqrt(xi)`` and
    ``excess kurtosis = 3 * (1 + 4 * zeta**2) / xi``.  Excess kurtosis falls as
    ``xi`` rises, so the minimum-kurtosis point consistent with a target
    skewness sits at the largest admissible ``|zeta|``; the guard keeps it a
    fixed distance from the degenerate boundary.
    """

    variance = float(total_variance)
    if not math.isfinite(variance) or variance <= 0.0:
        raise ValueError("total_variance must be finite and strictly positive")
    horizon = float(horizon_years)
    if not math.isfinite(horizon) or horizon <= 0.0:
        raise ValueError("horizon_years must be finite and strictly positive")
    target = float(skewness)
    if not math.isfinite(target):
        raise ValueError("skewness must be finite")
    guard = float(asymmetry)
    if not 0.0 < guard < 1.0:
        raise ValueError("asymmetry must lie in (0, 1)")

    warnings: list[str] = []
    magnitude = abs(target)
    if magnitude < _MIN_ABS_SKEWNESS:
        magnitude = _MIN_ABS_SKEWNESS
        target = math.copysign(magnitude, target if target != 0.0 else -1.0)
        warnings.append(
            "published skewness is numerically zero; a minimal asymmetry was "
            "imposed so the NIG parameters stay finite"
        )

    zeta = math.copysign(guard, target)
    scale_invariant = 9.0 * zeta**2 / magnitude**2
    if scale_invariant > MAX_SCALE_INVARIANT:
        scale_invariant = MAX_SCALE_INVARIANT
        zeta = math.copysign(magnitude * math.sqrt(scale_invariant) / 3.0, target)
        warnings.append(
            "scale invariant capped; the calibrated law is numerically Gaussian"
        )

    shape_a = scale_invariant / math.sqrt(1.0 - zeta**2)
    shape_b = zeta * shape_a
    delta = math.sqrt(variance * shape_a * (1.0 - zeta**2) ** 1.5)
    alpha = shape_a / delta
    beta = shape_b / delta

    tilted = alpha**2 - (beta + 1.0) ** 2
    if tilted <= 0.0:
        raise ValueError(
            "calibrated NIG cannot satisfy the forward condition; the published "
            "variance and skewness are jointly inadmissible"
        )
    gamma = math.sqrt(alpha**2 - beta**2)
    mu = float(forward_drift) - delta * (gamma - math.sqrt(tilted))

    return RiskNeutralCalibration(
        horizon_years=horizon,
        total_variance=variance,
        target_skewness=float(skewness),
        alpha=alpha,
        beta=beta,
        delta=delta,
        mu=mu,
        warnings=tuple(warnings),
    )


@lru_cache(maxsize=8)
def _quadrature(nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Cached Gauss-Legendre rule.

    Recomputing the rule dominates the cost of a single option price, and the
    backtest asks for one on every session of every cycle.
    """

    points, weights = np.polynomial.legendre.leggauss(nodes)
    points.setflags(write=False)
    weights.setflags(write=False)
    return points, weights


def nig_log_density(
    calibration: RiskNeutralCalibration, x: np.ndarray | float
) -> np.ndarray:
    """Log of the NIG density, written to stay in range at every parameter.

    The classical form multiplies ``exp(delta * gamma)`` by a Bessel function
    that underflows at the same rate; evaluated separately they overflow and
    underflow to a meaningless product.  Using the exponentially scaled Bessel
    ``kve`` keeps the whole exponent in one place, where it is well behaved.
    """

    values = np.asarray(x, dtype=np.float64)
    alpha, beta = calibration.alpha, calibration.beta
    delta, mu = calibration.delta, calibration.mu
    centred = values - mu
    radius = np.sqrt(delta**2 + centred**2)
    argument = alpha * radius
    scaled = special.kve(1, argument)
    with np.errstate(divide="ignore"):
        log_bessel = np.log(scaled) - argument
    return (
        np.log(alpha * delta / np.pi)
        - np.log(radius)
        + log_bessel
        + delta * calibration.gamma
        + beta * centred
    )


def _tail_reach(rate: float, calibration: RiskNeutralCalibration) -> float:
    """Integration reach for a tail that decays at ``rate`` e-folds per unit.

    The NIG tails decay like ``exp(-(alpha -+ beta) |x|)``, so the reach needed
    for a given number of e-folds is set by that rate rather than by a fixed
    number of standard deviations, which would be badly wrong in the skewed
    calibrations this study spends most of its time in.
    """

    spread = math.sqrt(calibration.total_variance)
    return float(max(60.0 / max(rate, 1e-6), 12.0 * spread))


def nig_put_price(
    calibration: RiskNeutralCalibration,
    *,
    spot: float,
    strike: float,
    risk_free_rate: float,
    nodes: int = 192,
) -> float:
    """European put price under the calibrated NIG law.

    Substituting ``x = log(K/S) -+ u`` turns each payoff integral into one whose
    integrand vanishes at ``u = 0`` and decays exponentially, so fixed
    Gauss-Legendre quadrature converges quickly:

    ``put  = K * integral (1 - e^-u) f(z - u) du``      for an out-of-the-money put,
    ``call = K * integral (e^u - 1) f(z + u) du``       and put-call parity otherwise.

    The branch matters.  Integrating the put form for a deep in-the-money strike
    -- which is exactly what a crash turns a five-percent hedge into -- has to
    reach across the whole payoff region and loses several percent of the value
    to truncation.  The call form reaches across a tail that decays roughly
    ``2 * alpha`` times faster.

    The closed form through the Esscher-tilted distribution function is
    equivalent and is used as the reference in the test suite, but each of its
    two distribution-function evaluations costs about twelve milliseconds, which
    is prohibitive when the backtest marks a position every session.
    """

    if spot <= 0.0 or strike <= 0.0:
        raise ValueError("spot and strike must be strictly positive")
    boundary = math.log(strike / spot)
    points, weights = _quadrature(int(nodes))
    discount = math.exp(-float(risk_free_rate) * calibration.horizon_years)

    if boundary <= 0.0:
        reach = _tail_reach(calibration.alpha + calibration.beta, calibration)
        half = 0.5 * reach
        offsets = half * (points + 1.0)
        density = np.exp(nig_log_density(calibration, boundary - offsets))
        integrand = (1.0 - np.exp(-offsets)) * density
        undiscounted = strike * half * float(np.dot(weights, integrand))
        return float(max(discount * undiscounted, 0.0))

    reach = _tail_reach(calibration.alpha - calibration.beta - 1.0, calibration)
    half = 0.5 * reach
    offsets = half * (points + 1.0)
    density = np.exp(nig_log_density(calibration, boundary + offsets))
    integrand = np.expm1(offsets) * density
    call = strike * half * float(np.dot(weights, integrand))
    forward = spot * math.exp(calibration.forward_condition())
    return float(max(discount * (call + strike - forward), 0.0))


def nig_put_price_reference(
    calibration: RiskNeutralCalibration,
    *,
    spot: float,
    strike: float,
    risk_free_rate: float,
) -> float:
    """Reference put price through the Esscher-tilted distribution function.

    ``E[(K - S e^X)^+] = K F(z) - S E[e^X] F_tilted(z)`` with ``z = log(K/S)``;
    the tilted law is again NIG with ``beta + 1`` in place of ``beta``.  Exact
    but slow; the test suite pins the fast quadrature against it.
    """

    if spot <= 0.0 or strike <= 0.0:
        raise ValueError("spot and strike must be strictly positive")
    boundary = math.log(strike / spot)
    base = calibration.distribution()
    tilted = stats.norminvgauss(
        calibration.shape_a,
        calibration.shape_b + calibration.delta,
        loc=calibration.mu,
        scale=calibration.delta,
    )
    expectation = math.exp(calibration.forward_condition())
    undiscounted = strike * float(base.cdf(boundary)) - spot * expectation * float(
        tilted.cdf(boundary)
    )
    discount = math.exp(-float(risk_free_rate) * calibration.horizon_years)
    return float(max(discount * undiscounted, 0.0))


@dataclass(frozen=True, slots=True)
class MarketImpliedRuin:
    """Barrier-hitting probability of the retail account under ``Q``."""

    probability: float
    standard_error: float
    monitoring_points: int
    daily_monitored_probability: float
    calibration: RiskNeutralCalibration


def simulate_market_implied_ruin(
    calibration: RiskNeutralCalibration,
    *,
    initial_cushion: float,
    maintenance_rate: float,
    financing_rate: float,
    monitoring_points: int,
    horizon_trading_days: int,
    n_paths: int,
    seed: int,
) -> MarketImpliedRuin:
    """Monte Carlo the passive cushion path under the calibrated ``Q`` law.

    The cushion ``rho`` is equity per unit of risky notional, so the maintenance
    test is exactly ``rho < maintenance_rate``.  Under the passive policy the
    recursion is ``rho' = (rho + g - 1 - financing * (1 - rho)) / g`` for a
    gross step return ``g``.  That is the same recursion the enforced-wealth
    engine applies with retention held at one, so both estimators price the
    *same* event on the *same* monitoring grid.

    Because NIG is a Levy process, the daily increment is exactly
    ``NIG(alpha, beta, delta / n, mu / n)``; the simulated terminal law is the
    calibrated horizon law with no discretization bias.
    """

    if not 0 < monitoring_points <= horizon_trading_days:
        raise ValueError("monitoring_points must lie in (0, horizon_trading_days]")
    if n_paths <= 0:
        raise ValueError("n_paths must be positive")

    days = int(horizon_trading_days)
    paths = int(n_paths)
    generator = np.random.default_rng(seed)
    increments = calibration.distribution(1.0 / days).rvs(
        size=(paths, days), random_state=generator
    )
    gross = np.exp(np.asarray(increments, dtype=np.float64))
    financing_per_day = float(financing_rate) * calibration.horizon_years / days

    cushion = np.full(paths, float(initial_cushion), dtype=np.float64)
    breached_daily = np.zeros(paths, dtype=bool)
    breached_monitored = np.zeros(paths, dtype=bool)
    barrier = float(maintenance_rate)
    step_size = days / monitoring_points
    monitor_days = {
        int(round((index + 1) * step_size)) - 1 for index in range(monitoring_points)
    }

    for day in range(days):
        step = gross[:, day]
        cushion = (cushion + step - 1.0 - financing_per_day * (1.0 - cushion)) / step
        breached_daily |= cushion < barrier
        if day in monitor_days:
            breached_monitored |= cushion < barrier

    probability = float(np.mean(breached_monitored))
    standard_error = float(
        math.sqrt(max(probability * (1.0 - probability), 0.0) / paths)
    )
    return MarketImpliedRuin(
        probability=probability,
        standard_error=standard_error,
        monitoring_points=int(monitoring_points),
        daily_monitored_probability=float(np.mean(breached_daily)),
        calibration=calibration,
    )
