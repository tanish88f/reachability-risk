"""Statistical primitives for the kill gates.

Overlapping forward windows make almost every naive standard error in this
study wrong by a factor of two or more, so heteroskedasticity- and
autocorrelation-consistent covariance is the default everywhere rather than an
optional refinement.  Out-of-sample comparisons embargo the training set by the
full length of the forecast window: without that, a model is fitted on targets
that were still unrealized at the moment it claims to have predicted them.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy import stats


@dataclass(frozen=True, slots=True)
class OLSResult:
    """Least-squares fit with HAC covariance."""

    coefficients: np.ndarray
    covariance: np.ndarray
    residuals: np.ndarray
    r_squared: float
    n_observations: int

    def standard_errors(self) -> np.ndarray:
        return np.sqrt(np.maximum(np.diag(self.covariance), 0.0))

    def t_statistics(self) -> np.ndarray:
        errors = self.standard_errors()
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(errors > 0.0, self.coefficients / errors, np.nan)


def hac_ols(y: np.ndarray, design: np.ndarray, *, lags: int) -> OLSResult:
    """Ordinary least squares with a Newey-West (Bartlett) covariance."""

    y = np.asarray(y, dtype=np.float64)
    design = np.asarray(design, dtype=np.float64)
    if design.ndim != 2 or y.ndim != 1 or design.shape[0] != y.size:
        raise ValueError("design must be a matrix aligned with y")
    if lags < 0:
        raise ValueError("lags must be nonnegative")
    n, k = design.shape
    if n <= k:
        raise ValueError("not enough observations for the requested design")

    coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
    residuals = y - design @ coefficients
    gram = design.T @ design
    bread = np.linalg.pinv(gram)
    scores = design * residuals[:, None]
    meat = scores.T @ scores
    for lag in range(1, min(lags, n - 1) + 1):
        weight = 1.0 - lag / (lags + 1.0)
        cross = scores[lag:].T @ scores[:-lag]
        meat += weight * (cross + cross.T)
    covariance = bread @ meat @ bread * n / max(n - k, 1)

    centred = y - y.mean()
    total = float(centred @ centred)
    r_squared = (
        1.0 - float(residuals @ residuals) / total if total > 0.0 else float("nan")
    )
    return OLSResult(
        coefficients=coefficients,
        covariance=covariance,
        residuals=residuals,
        r_squared=r_squared,
        n_observations=n,
    )


@dataclass(frozen=True, slots=True)
class NestedTest:
    """In-sample incremental evidence for the extra regressors."""

    restricted_r_squared: float
    full_r_squared: float
    incremental_r_squared: float
    coefficients: tuple[float, ...]
    t_statistics: tuple[float, ...]
    wald_statistic: float
    wald_p_value: float
    n_observations: int


def nested_hac_test(
    y: np.ndarray,
    restricted: np.ndarray,
    extra: np.ndarray,
    *,
    lags: int,
) -> NestedTest:
    """HAC Wald test that ``extra`` adds nothing beyond ``restricted``."""

    restricted = np.atleast_2d(np.asarray(restricted, dtype=np.float64))
    if restricted.shape[0] != y.size:
        restricted = restricted.T
    extra = np.atleast_2d(np.asarray(extra, dtype=np.float64))
    if extra.shape[0] != y.size:
        extra = extra.T

    base = hac_ols(y, restricted, lags=lags)
    full_design = np.column_stack([restricted, extra])
    full = hac_ols(y, full_design, lags=lags)

    offset = restricted.shape[1]
    selector = np.zeros((extra.shape[1], full_design.shape[1]))
    for row in range(extra.shape[1]):
        selector[row, offset + row] = 1.0
    difference = selector @ full.coefficients
    middle = selector @ full.covariance @ selector.T
    wald = float(difference @ np.linalg.pinv(middle) @ difference)
    p_value = float(stats.chi2.sf(wald, df=extra.shape[1]))
    t_stats = full.t_statistics()[offset:]
    return NestedTest(
        restricted_r_squared=base.r_squared,
        full_r_squared=full.r_squared,
        incremental_r_squared=full.r_squared - base.r_squared,
        coefficients=tuple(float(value) for value in full.coefficients[offset:]),
        t_statistics=tuple(float(value) for value in t_stats),
        wald_statistic=wald,
        wald_p_value=p_value,
        n_observations=full.n_observations,
    )


@dataclass(frozen=True, slots=True)
class OutOfSampleTest:
    """Walk-forward comparison of a nested pair of forecasting models."""

    restricted_mspe: float
    full_mspe: float
    oos_r2: float
    clark_west_statistic: float
    clark_west_p_value: float
    n_forecasts: int


def walk_forward_oos(
    y: np.ndarray,
    restricted: np.ndarray,
    extra: np.ndarray,
    *,
    embargo: int,
    min_train: int,
) -> OutOfSampleTest:
    """Expanding-window out-of-sample test with a forecast-horizon embargo.

    At each forecast date the training sample stops ``embargo`` observations
    earlier, which is exactly the number of observations whose forward window
    had not yet closed.  The Campbell-Thompson out-of-sample ``R^2`` is reported
    against the *restricted* model, not against a constant, so a positive value
    means the extra regressors added something a strong baseline did not
    already have.  Clark and West's adjustment corrects the well-known downward
    bias of the raw difference under the nested null.
    """

    y = np.asarray(y, dtype=np.float64)
    restricted = np.atleast_2d(np.asarray(restricted, dtype=np.float64))
    if restricted.shape[0] != y.size:
        restricted = restricted.T
    extra = np.atleast_2d(np.asarray(extra, dtype=np.float64))
    if extra.shape[0] != y.size:
        extra = extra.T
    full = np.column_stack([restricted, extra])

    restricted_errors: list[float] = []
    full_errors: list[float] = []
    adjustments: list[float] = []
    for index in range(min_train + embargo, y.size):
        stop = index - embargo
        if stop < min_train:
            continue
        train_y = y[:stop]
        if not np.all(np.isfinite(train_y)):
            continue
        base_design = restricted[:stop]
        full_design = full[:stop]
        if not (np.all(np.isfinite(base_design)) and np.all(np.isfinite(full_design))):
            continue
        base_beta, *_ = np.linalg.lstsq(base_design, train_y, rcond=None)
        full_beta, *_ = np.linalg.lstsq(full_design, train_y, rcond=None)
        base_prediction = float(restricted[index] @ base_beta)
        full_prediction = float(full[index] @ full_beta)
        actual = float(y[index])
        if not np.isfinite(actual) or not np.isfinite(full_prediction):
            continue
        restricted_errors.append((actual - base_prediction) ** 2)
        full_errors.append((actual - full_prediction) ** 2)
        adjustments.append((base_prediction - full_prediction) ** 2)

    if len(restricted_errors) < 10:
        return OutOfSampleTest(
            restricted_mspe=float("nan"),
            full_mspe=float("nan"),
            oos_r2=float("nan"),
            clark_west_statistic=float("nan"),
            clark_west_p_value=float("nan"),
            n_forecasts=len(restricted_errors),
        )

    restricted_array = np.asarray(restricted_errors)
    full_array = np.asarray(full_errors)
    adjustment = np.asarray(adjustments)
    restricted_mspe = float(restricted_array.mean())
    full_mspe = float(full_array.mean())
    oos_r2 = (
        1.0 - full_mspe / restricted_mspe if restricted_mspe > 0.0 else float("nan")
    )

    corrected = restricted_array - full_array + adjustment
    mean = float(corrected.mean())
    deviation = float(corrected.std(ddof=1))
    count = corrected.size
    statistic = (
        mean / (deviation / math.sqrt(count)) if deviation > 0.0 else float("nan")
    )
    p_value = (
        float(stats.norm.sf(statistic)) if np.isfinite(statistic) else float("nan")
    )
    return OutOfSampleTest(
        restricted_mspe=restricted_mspe,
        full_mspe=full_mspe,
        oos_r2=float(oos_r2),
        clark_west_statistic=float(statistic),
        clark_west_p_value=p_value,
        n_forecasts=count,
    )


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    """Proper-scoring evidence for a probability forecast."""

    brier_score: float
    climatology_brier: float
    brier_skill_score: float
    reliability: float
    resolution: float
    mean_forecast: float
    base_rate: float
    bins: tuple[tuple[float, float, int], ...]
    n_observations: int


def calibration_report(
    forecasts: np.ndarray, outcomes: np.ndarray, *, n_bins: int = 10
) -> CalibrationReport:
    """Brier decomposition and reliability bins for a probability forecast."""

    forecasts = np.asarray(forecasts, dtype=np.float64)
    outcomes = np.asarray(outcomes, dtype=np.float64)
    mask = np.isfinite(forecasts) & np.isfinite(outcomes)
    forecasts, outcomes = forecasts[mask], outcomes[mask]
    if forecasts.size == 0:
        raise ValueError("no finite observations to score")

    base_rate = float(outcomes.mean())
    brier = float(np.mean((forecasts - outcomes) ** 2))
    climatology = float(np.mean((base_rate - outcomes) ** 2))
    skill = 1.0 - brier / climatology if climatology > 0.0 else float("nan")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    edges[-1] = np.nextafter(1.0, 2.0)
    indices = np.clip(np.digitize(forecasts, edges[1:-1], right=False), 0, n_bins - 1)
    reliability = 0.0
    resolution = 0.0
    bins: list[tuple[float, float, int]] = []
    for bucket in range(n_bins):
        selected = indices == bucket
        count = int(selected.sum())
        if count == 0:
            continue
        mean_forecast = float(forecasts[selected].mean())
        observed = float(outcomes[selected].mean())
        weight = count / forecasts.size
        reliability += weight * (mean_forecast - observed) ** 2
        resolution += weight * (observed - base_rate) ** 2
        bins.append((mean_forecast, observed, count))

    return CalibrationReport(
        brier_score=brier,
        climatology_brier=climatology,
        brier_skill_score=float(skill),
        reliability=float(reliability),
        resolution=float(resolution),
        mean_forecast=float(forecasts.mean()),
        base_rate=base_rate,
        bins=tuple(bins),
        n_observations=int(forecasts.size),
    )


def deflated_sharpe_ratio(
    returns: np.ndarray, *, trials: int, periods_per_year: float
) -> tuple[float, float]:
    """Bailey and Lopez de Prado's deflated Sharpe ratio.

    Returns ``(annualized_sharpe, probability)`` where the probability is that
    the observed Sharpe exceeds the maximum expected from ``trials``
    independent strategies with no true skill, given the sample's own skew and
    kurtosis.
    """

    array = np.asarray(returns, dtype=np.float64)
    array = array[np.isfinite(array)]
    count = array.size
    if count < 8:
        return float("nan"), float("nan")
    deviation = float(array.std(ddof=1))
    if deviation <= 0.0:
        return float("nan"), float("nan")
    per_period = float(array.mean()) / deviation
    skewness = float(stats.skew(array, bias=False))
    kurtosis = float(stats.kurtosis(array, fisher=False, bias=False))

    euler = 0.5772156649015329
    trials = max(int(trials), 1)
    if trials == 1:
        threshold = 0.0
    else:
        threshold = (1.0 - euler) * stats.norm.ppf(
            1.0 - 1.0 / trials
        ) + euler * stats.norm.ppf(1.0 - 1.0 / (trials * math.e))
        threshold /= math.sqrt(count - 1)

    variance = (
        1.0 - skewness * per_period + (kurtosis - 1.0) / 4.0 * per_period**2
    ) / (count - 1)
    if variance <= 0.0:
        return float(per_period * math.sqrt(periods_per_year)), float("nan")
    probability = float(stats.norm.cdf((per_period - threshold) / math.sqrt(variance)))
    return float(per_period * math.sqrt(periods_per_year)), probability


def stationary_bootstrap_indices(
    n: int, *, mean_block: float, generator: np.random.Generator
) -> np.ndarray:
    """Politis-Romano stationary bootstrap resample indices."""

    if n <= 0:
        raise ValueError("n must be positive")
    probability = 1.0 / max(mean_block, 1.0)
    indices = np.empty(n, dtype=np.int64)
    current = int(generator.integers(0, n))
    for position in range(n):
        indices[position] = current
        if generator.random() < probability:
            current = int(generator.integers(0, n))
        else:
            current = (current + 1) % n
    return indices


def bootstrap_sharpe_difference(
    a: np.ndarray,
    b: np.ndarray,
    *,
    periods_per_year: float,
    n_resamples: int = 5000,
    mean_block: float = 6.0,
    seed: int = 20260824,
) -> tuple[float, float, float, float]:
    """Paired stationary-bootstrap interval for a Sharpe-ratio difference.

    Returns ``(difference, lower, upper, p_value)`` where the p-value is the
    one-sided bootstrap probability that ``a`` does not beat ``b``.
    """

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if a.size < 12:
        return float("nan"), float("nan"), float("nan"), float("nan")

    def sharpe(sample: np.ndarray) -> float:
        deviation = float(sample.std(ddof=1))
        if deviation <= 0.0:
            return float("nan")
        return float(sample.mean() / deviation * math.sqrt(periods_per_year))

    observed = sharpe(a) - sharpe(b)
    generator = np.random.default_rng(seed)
    draws = np.empty(n_resamples, dtype=np.float64)
    for index in range(n_resamples):
        picks = stationary_bootstrap_indices(
            a.size, mean_block=mean_block, generator=generator
        )
        draws[index] = sharpe(a[picks]) - sharpe(b[picks])
    finite = draws[np.isfinite(draws)]
    lower, upper = np.percentile(finite, [2.5, 97.5])
    centred = finite - finite.mean()
    p_value = float(np.mean(centred >= observed))
    return float(observed), float(lower), float(upper), p_value
