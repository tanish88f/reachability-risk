"""Hostile review of the alpha claim.

The purpose of this module is to fail the hypothesis if it can be failed.  Each
routine attacks one specific way the headline result could be an artifact:

* ``repackaging_report`` -- the gap is a relabelled volatility signal;
* ``orthogonalized_gap`` -- whatever survives after the volatility complex is
  projected out is worthless;
* ``lookahead_audit`` -- a panel value silently used information published
  after its own timestamp;
* ``subperiod_table`` -- the result lives in one crisis;
* ``multiplicity_report`` -- the Sharpe ratio is the maximum of many tries.

None of these can prove the alpha is real.  Any one of them can show it is not.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .config import AlphaConfig
from .data import DataBundle
from .killtest import RESTRICTED_FEATURES, prepare_features
from .statistics import (
    bootstrap_sharpe_difference,
    deflated_sharpe_ratio,
    hac_ols,
)


STRESS_WINDOWS: tuple[tuple[str, str, str], ...] = (
    ("global-financial-crisis", "2007-10-01", "2009-03-31"),
    ("volmageddon", "2018-01-01", "2018-03-31"),
    ("covid-crash", "2020-02-01", "2020-04-30"),
    ("inflation-bear", "2022-01-01", "2022-12-31"),
)


@dataclass(frozen=True, slots=True)
class RepackagingReport:
    """How much of the signal the volatility complex already explains."""

    correlations: Mapping[str, float]
    explained_r_squared: float
    hac_t_statistics: Mapping[str, float]
    residual_standard_deviation: float
    signal_standard_deviation: float

    @property
    def residual_share(self) -> float:
        if self.signal_standard_deviation <= 0.0:
            return float("nan")
        return float(self.residual_standard_deviation / self.signal_standard_deviation)


def repackaging_report(
    panel: pd.DataFrame, *, signal: str = "gap"
) -> RepackagingReport:
    """Regress the signal on the volatility complex and report what is left."""

    frame = prepare_features(panel, moneyness=0.95)
    columns = ["intercept", *RESTRICTED_FEATURES, signal]
    usable = frame[columns].replace([np.inf, -np.inf], np.nan).dropna()
    y = usable[signal].to_numpy(dtype=np.float64)
    design = usable[["intercept", *RESTRICTED_FEATURES]].to_numpy(dtype=np.float64)
    fit = hac_ols(y, design, lags=5)
    correlations = {
        name: float(np.corrcoef(usable[name].to_numpy(), y)[0, 1])
        for name in RESTRICTED_FEATURES
    }
    t_stats = fit.t_statistics()
    return RepackagingReport(
        correlations=correlations,
        explained_r_squared=float(fit.r_squared),
        hac_t_statistics={
            name: float(t_stats[index + 1])
            for index, name in enumerate(RESTRICTED_FEATURES)
        },
        residual_standard_deviation=float(fit.residuals.std(ddof=1)),
        signal_standard_deviation=float(y.std(ddof=1)),
    )


def orthogonalized_gap(
    panel: pd.DataFrame, *, signal: str = "gap", min_train: int = 156
) -> pd.Series:
    """Causally project the volatility complex out of the signal.

    The projection at each date is fitted only on rows strictly before it, so
    the residual series is itself tradeable.  A signal that survives its own
    volatility projection is not a relabelled volatility signal; one that does
    not, is.
    """

    frame = prepare_features(panel, moneyness=0.95)
    columns = ["intercept", *RESTRICTED_FEATURES, signal]
    usable = frame[columns].replace([np.inf, -np.inf], np.nan).dropna()
    design = usable[["intercept", *RESTRICTED_FEATURES]].to_numpy(dtype=np.float64)
    y = usable[signal].to_numpy(dtype=np.float64)

    residuals = np.full(y.size, np.nan)
    for index in range(min_train, y.size):
        beta, *_ = np.linalg.lstsq(design[:index], y[:index], rcond=None)
        residuals[index] = float(y[index] - design[index] @ beta)
    return pd.Series(residuals, index=usable.index, name=f"{signal}_orthogonal")


@dataclass(frozen=True, slots=True)
class LookaheadFinding:
    """One recomputed panel row compared against the full-sample panel."""

    date: pd.Timestamp
    max_absolute_difference: float
    columns_checked: int
    worst_column: str


def lookahead_audit(
    bundle: DataBundle,
    config: AlphaConfig,
    panel: pd.DataFrame,
    *,
    sample_dates: Sequence[pd.Timestamp],
) -> list[LookaheadFinding]:
    """Recompute panel rows from truncated data and compare.

    If any panel value used information published after its own timestamp, the
    value recomputed from a data set that physically ends on that timestamp must
    differ.  This is a stronger check than reading the code, because it tests
    the data pipeline and the estimators together.
    """

    from .data import DataBundle as _Bundle
    from .panel import build_signal_panel

    findings: list[LookaheadFinding] = []
    compared = [
        column
        for column in panel.columns
        if not column.startswith("forward_") and panel[column].dtype.kind in "fiu"
    ]
    for date in sample_dates:
        stamp = pd.Timestamp(date)
        truncated = _Bundle(
            frame=bundle.frame.loc[:stamp].copy(),
            manifest=bundle.manifest,
            manifest_hash=bundle.manifest_hash,
        )
        narrow = AlphaConfig(
            **{
                **{
                    name: getattr(config, name)
                    for name in config.__slots__
                    if name not in {"start_date", "end_date"}
                },
                "start_date": stamp.strftime("%Y-%m-%d"),
                "end_date": stamp.strftime("%Y-%m-%d"),
            }
        )
        rebuilt = build_signal_panel(truncated, narrow).frame
        if stamp not in rebuilt.index:
            continue
        worst_column = ""
        worst = 0.0
        for column in compared:
            if column not in rebuilt.columns:
                continue
            original = float(panel.loc[stamp, column])
            replayed = float(rebuilt.loc[stamp, column])
            if not (np.isfinite(original) and np.isfinite(replayed)):
                continue
            difference = abs(original - replayed)
            if difference > worst:
                worst, worst_column = difference, column
        findings.append(
            LookaheadFinding(
                date=stamp,
                max_absolute_difference=worst,
                columns_checked=len(compared),
                worst_column=worst_column or "none",
            )
        )
    return findings


def subperiod_table(
    cycles: pd.DataFrame,
    strategies: Sequence[str],
    *,
    windows: Sequence[tuple[str, str, str]] = STRESS_WINDOWS,
) -> pd.DataFrame:
    """Cumulative strategy returns inside each named stress window."""

    rows: list[dict[str, object]] = []
    for name, start, end in windows:
        selected = cycles.loc[pd.Timestamp(start) : pd.Timestamp(end)]
        if selected.empty:
            continue
        record: dict[str, object] = {
            "window": name,
            "start": start,
            "end": end,
            "cycles": int(len(selected)),
            "spx_total_return": float(
                np.prod(1.0 + selected["spx_total_return"].to_numpy()) - 1.0
            ),
        }
        for strategy in strategies:
            returns = selected[f"overlay_return_{strategy}"].to_numpy()
            record[strategy] = float(np.prod(1.0 + returns) - 1.0)
            record[f"{strategy}_mean_hedge"] = float(
                selected[f"hedge_notional_{strategy}"].mean()
            )
        rows.append(record)
    return pd.DataFrame(rows).set_index("window")


def yearly_table(cycles: pd.DataFrame, strategies: Sequence[str]) -> pd.DataFrame:
    """Calendar-year returns, to show whether a result lives in one year."""

    rows: list[dict[str, object]] = []
    for year, group in cycles.groupby(cycles.index.year):
        record: dict[str, object] = {
            "year": int(year),
            "spx": float(np.prod(1.0 + group["spx_total_return"].to_numpy()) - 1.0),
        }
        for strategy in strategies:
            record[strategy] = float(
                np.prod(1.0 + group[f"overlay_return_{strategy}"].to_numpy()) - 1.0
            )
        rows.append(record)
    return pd.DataFrame(rows).set_index("year")


@dataclass(frozen=True, slots=True)
class MultiplicityReport:
    """Sharpe after charging for the number of configurations examined."""

    sharpe: float
    deflated_probability: float
    trials: int
    comparisons: Mapping[str, tuple[float, float, float, float]]


def multiplicity_report(
    cycles: pd.DataFrame,
    *,
    trials: int,
    periods_per_year: float,
    focus: str = "enforced_gap",
    baselines: Sequence[str] = ("static_convexity", "passive_distance"),
) -> MultiplicityReport:
    """Deflated Sharpe plus paired bootstrap tests against each baseline."""

    returns = cycles[f"overlay_return_{focus}"].to_numpy(dtype=np.float64)
    sharpe, probability = deflated_sharpe_ratio(
        returns, trials=trials, periods_per_year=periods_per_year
    )
    comparisons: dict[str, tuple[float, float, float, float]] = {}
    for baseline in baselines:
        other = cycles[f"overlay_return_{baseline}"].to_numpy(dtype=np.float64)
        comparisons[baseline] = bootstrap_sharpe_difference(
            returns, other, periods_per_year=periods_per_year
        )
    return MultiplicityReport(
        sharpe=sharpe,
        deflated_probability=probability,
        trials=trials,
        comparisons=comparisons,
    )
