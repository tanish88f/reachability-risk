"""Kill gate K7 re-run in a multi-route domain.

The retail study closed K7 negatively where the survival state collapses to one
coordinate.  The stated prediction was that the reachability value should beat a
passive distance statistic *by a margin that grows with the number of
independently binding constraints*.  This module tests that prediction on a
hedged pension scheme, and it is set up so the prediction can fail.

Three designs are run, because they answer different questions and only one of
them is decisive.

**Within-date.** Every variable is demeaned by its own date before the
regression.  This removes yield level, yield volatility, the regime, and every
other common driver, and asks only: on the same day, does the reachability value
rank schemes better than the passive metrics do?  The schemes differ solely in
collateral buffer and in how much of an identical pool of liquid assets sits
behind a notice period, so this is the K2 question asked of real data.  It is
the decisive test.

**Per-scheme time series.** One regression per scheme.  Answers whether the
reachability value adds timing information for a fixed balance sheet.

**Pooled.** All rows together.  Reported for completeness and discounted,
because rows sharing a date share a shock and the standard errors understate
that.

The restricted baseline is deliberately strong.  It contains the scheme's own
industry-standard yield headroom, a route-aware headroom that counts only
liquidity settling next step, a headroom that counts everything and ignores
timing, their volatility-standardized versions, and the yield complex.  In
particular ``fast_liquidity_headroom_bp`` already distinguishes the two route
topologies: this is not a test against a baseline that is blind to routes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ..alpha.statistics import (
    CalibrationReport,
    NestedTest,
    OutOfSampleTest,
    calibration_report,
    nested_hac_test,
    walk_forward_oos,
)


RESTRICTED_FEATURES: tuple[str, ...] = (
    "yield_headroom_bp",
    "fast_liquidity_headroom_bp",
    "total_liquidity_headroom_bp",
    "headroom_over_vol",
    "fast_headroom_over_vol",
    "yield_vol_21",
    "gilt_20y",
    "curve_slope",
    "equity_vol_21",
)

#: Features that vary within a date.  The rest are common to every scheme on a
#: given day and vanish under demeaning, so including them would only add
#: numerically zero columns to the within-date design.
WITHIN_DATE_FEATURES: tuple[str, ...] = (
    "yield_headroom_bp",
    "fast_liquidity_headroom_bp",
    "total_liquidity_headroom_bp",
    "headroom_over_vol",
    "fast_headroom_over_vol",
)

CANDIDATES: tuple[str, ...] = (
    "ldi_robust_ruin",
    "ldi_nominal_ruin",
    "ldi_passive_ruin",
    "attrib_settlement_lag",
)

TARGETS: tuple[str, ...] = (
    "forward_waterfall_breach",
    "forward_waterfall_worst_buffer",
    "forward_passive_breach",
)


@dataclass(frozen=True, slots=True)
class LDIGateResult:
    """One target/candidate pair under one regression design."""

    design: str
    target: str
    candidate: str
    in_sample: NestedTest
    out_of_sample: OutOfSampleTest | None
    passed: bool
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class LDIKillReport:
    """Aggregate verdict of the multi-route re-run of K7."""

    gates: tuple[LDIGateResult, ...]
    calibration: Mapping[str, CalibrationReport]
    within_date_passed: bool
    time_series_passed: bool
    notes: tuple[str, ...] = ()


def _clean(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    return frame[list(columns)].replace([np.inf, -np.inf], np.nan).dropna()


def _demean_by_date(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Subtract each date's cross-sectional mean from every column."""

    subset = frame[["date", *columns]].replace([np.inf, -np.inf], np.nan).dropna()
    numeric = subset[list(columns)]
    demeaned = numeric - numeric.groupby(subset["date"].to_numpy()).transform("mean")
    demeaned["date"] = subset["date"].to_numpy()
    return demeaned


def _drop_degenerate(
    design: np.ndarray, names: Sequence[str]
) -> tuple[np.ndarray, list[str]]:
    """Remove constant or duplicated columns so the Wald test stays well posed."""

    keep: list[int] = []
    for index in range(design.shape[1]):
        column = design[:, index]
        if np.std(column) <= 1e-12:
            continue
        redundant = False
        for kept in keep:
            other = design[:, kept]
            correlation = np.corrcoef(column, other)[0, 1]
            if np.isfinite(correlation) and abs(correlation) > 1.0 - 1e-9:
                redundant = True
                break
        if not redundant:
            keep.append(index)
    return design[:, keep], [names[index] for index in keep]


def run_within_date_gate(
    panel: pd.DataFrame, *, target: str, candidate: str, lags: int
) -> LDIGateResult:
    """The decisive test: does reachability rank same-day schemes better?"""

    columns = [*WITHIN_DATE_FEATURES, candidate, target]
    demeaned = _demean_by_date(panel, columns)
    y = demeaned[target].to_numpy(dtype=np.float64)
    raw = demeaned[list(WITHIN_DATE_FEATURES)].to_numpy(dtype=np.float64)
    restricted, kept = _drop_degenerate(raw, list(WITHIN_DATE_FEATURES))
    extra = demeaned[[candidate]].to_numpy(dtype=np.float64)

    reasons: list[str] = []
    if restricted.shape[1] == 0 or np.std(extra) <= 1e-12:
        return LDIGateResult(
            design="within_date",
            target=target,
            candidate=candidate,
            in_sample=NestedTest(
                float("nan"),
                float("nan"),
                float("nan"),
                (),
                (),
                float("nan"),
                float("nan"),
                int(y.size),
            ),
            out_of_sample=None,
            passed=False,
            reasons=("the within-date design is degenerate for this candidate",),
        )

    test = nested_hac_test(y, restricted, extra, lags=lags)
    if not (test.wald_p_value < 0.05):
        reasons.append("within-date HAC Wald test does not reject at the 5% level")
    if not (test.incremental_r_squared > 0.0):
        reasons.append("within-date incremental R-squared is not positive")
    del kept
    return LDIGateResult(
        design="within_date",
        target=target,
        candidate=candidate,
        in_sample=test,
        out_of_sample=None,
        passed=not reasons,
        reasons=tuple(reasons),
    )


def run_time_series_gate(
    panel: pd.DataFrame,
    *,
    scheme: str,
    target: str,
    candidate: str,
    lags: int,
    embargo: int,
    min_train: int,
) -> LDIGateResult:
    """One scheme's own history, in and out of sample."""

    subset = panel[panel["scheme"] == scheme].sort_values("date")
    columns = ["intercept", *RESTRICTED_FEATURES, candidate, target]
    subset = subset.assign(intercept=1.0)
    usable = _clean(subset, columns)
    y = usable[target].to_numpy(dtype=np.float64)
    raw = usable[["intercept", *RESTRICTED_FEATURES]].to_numpy(dtype=np.float64)
    restricted, _ = _drop_degenerate(raw, ["intercept", *RESTRICTED_FEATURES])
    if restricted.shape[1] == 0:
        restricted = np.ones((y.size, 1))
    extra = usable[[candidate]].to_numpy(dtype=np.float64)

    test = nested_hac_test(y, restricted, extra, lags=lags)
    oos = walk_forward_oos(y, restricted, extra, embargo=embargo, min_train=min_train)

    reasons: list[str] = []
    if not (test.wald_p_value < 0.05):
        reasons.append("in-sample HAC Wald test does not reject at the 5% level")
    if not (oos.oos_r2 > 0.0):
        reasons.append(
            "out-of-sample R-squared against the restricted model is not positive"
        )
    if not (oos.clark_west_p_value < 0.05):
        reasons.append("Clark-West test does not reject the nested null")
    return LDIGateResult(
        design=f"time_series:{scheme}",
        target=target,
        candidate=candidate,
        in_sample=test,
        out_of_sample=oos,
        passed=not reasons,
        reasons=tuple(reasons),
    )


def run_ldi_kill_tests(
    panel: pd.DataFrame,
    *,
    horizon_trading_days: int,
    candidates: Sequence[str] = CANDIDATES,
) -> LDIKillReport:
    """Run the within-date and per-scheme designs and score calibration."""

    frame = panel.copy()
    overlap = max(int(round(horizon_trading_days / 5.0)), 1)
    lags = overlap + 1
    gates: list[LDIGateResult] = []

    for target in TARGETS:
        if target not in frame.columns:
            continue
        for candidate in candidates:
            gates.append(
                run_within_date_gate(
                    frame, target=target, candidate=candidate, lags=lags
                )
            )

    schemes = sorted(frame["scheme"].unique())
    for scheme in schemes:
        for target in TARGETS:
            for candidate in candidates:
                gates.append(
                    run_time_series_gate(
                        frame,
                        scheme=scheme,
                        target=target,
                        candidate=candidate,
                        lags=lags,
                        embargo=overlap,
                        min_train=156,
                    )
                )

    outcomes = frame["forward_waterfall_breach"].to_numpy(dtype=np.float64)
    calibration: dict[str, CalibrationReport] = {}
    for name in ("ldi_passive_ruin", "ldi_nominal_ruin", "ldi_robust_ruin"):
        if name in frame.columns:
            calibration[name] = calibration_report(
                frame[name].to_numpy(dtype=np.float64), outcomes
            )

    within = [gate for gate in gates if gate.design == "within_date"]
    series = [gate for gate in gates if gate.design.startswith("time_series")]
    within_passed = any(
        gate.passed
        for gate in within
        if gate.candidate in {"ldi_robust_ruin", "ldi_nominal_ruin"}
    )
    series_pass_rate = (
        sum(1 for gate in series if gate.passed) / len(series) if series else 0.0
    )
    notes: list[str] = [
        f"within-date gates passed: {sum(1 for g in within if g.passed)}/{len(within)}",
        f"per-scheme time-series gates passed: {sum(1 for g in series if g.passed)}/{len(series)}",
    ]
    for target in TARGETS:
        if target in frame.columns:
            values = frame[target].to_numpy(dtype=np.float64)
            finite = values[np.isfinite(values)]
            if finite.size and float(np.std(finite)) <= 0.0:
                notes.append(
                    f"target {target!r} has no variation in this sample, so every "
                    "gate on it is uninformative in either direction"
                )
    return LDIKillReport(
        gates=tuple(gates),
        calibration=calibration,
        within_date_passed=within_passed,
        time_series_passed=series_pass_rate > 0.5,
        notes=tuple(notes),
    )


def _partial_r_squared(test: NestedTest) -> float:
    """Share of the *residual* variance the candidate explains.

    When the restricted baseline already reaches an R-squared of 0.99 -- which
    it does for the shortfall-depth target, because collateral buffer is one of
    its own regressors -- a raw incremental R-squared of 0.0003 looks like
    nothing and is in fact a four-percent reduction in what was left to explain.
    Partial R-squared is the scale on which the two domains can be compared.
    """

    residual = 1.0 - test.restricted_r_squared
    if not np.isfinite(residual) or residual <= 1e-12:
        return float("nan")
    return float(test.incremental_r_squared / residual)


def gates_to_frame(report: LDIKillReport) -> pd.DataFrame:
    rows = []
    for gate in report.gates:
        row = {
            "design": gate.design,
            "target": gate.target,
            "candidate": gate.candidate,
            "n": gate.in_sample.n_observations,
            "restricted_r2": gate.in_sample.restricted_r_squared,
            "delta_r2": gate.in_sample.incremental_r_squared,
            "partial_r2": _partial_r_squared(gate.in_sample),
            "hac_t": gate.in_sample.t_statistics[0]
            if gate.in_sample.t_statistics
            else float("nan"),
            "wald_p": gate.in_sample.wald_p_value,
            "passed": gate.passed,
        }
        if gate.out_of_sample is not None:
            row["oos_r2"] = gate.out_of_sample.oos_r2
            row["clark_west_p"] = gate.out_of_sample.clark_west_p_value
        else:
            row["oos_r2"] = float("nan")
            row["clark_west_p"] = float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def calibration_to_frame(report: LDIKillReport) -> pd.DataFrame:
    rows = []
    for name, item in report.calibration.items():
        rows.append(
            {
                "forecast": name,
                "n": item.n_observations,
                "mean_forecast": item.mean_forecast,
                "base_rate": item.base_rate,
                "brier": item.brier_score,
                "brier_skill": item.brier_skill_score,
                "reliability": item.reliability,
                "resolution": item.resolution,
            }
        )
    return pd.DataFrame(rows)
