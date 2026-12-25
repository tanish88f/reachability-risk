"""Kill gates K7 and K8 applied to the retail alpha hypothesis.

K7 asks whether the enforced-wealth reachability value carries information a
passive distance-to-boundary statistic does not already have.  K8 asks whether
the probability it reports means anything on a probability scale.  Both are
pre-existing gates in ``registration/KILL_GATE_LEDGER.md``; this module does not invent
new ones or soften the old ones.

The restricted model is deliberately strong.  It contains the level of implied
volatility, the term-structure slope, the published risk-neutral skew, trailing
realized volatility, and the passive distance to the maintenance boundary.  A
weak baseline would let the engine pass on a technicality, and passing on a
technicality is exactly what the ledger exists to prevent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .statistics import (
    CalibrationReport,
    NestedTest,
    OutOfSampleTest,
    calibration_report,
    nested_hac_test,
    walk_forward_oos,
)


RESTRICTED_FEATURES: tuple[str, ...] = (
    "log_vix",
    "term_slope",
    "skew_index",
    "realized_vol_21",
    "passive_distance",
)

TARGETS: tuple[str, ...] = (
    "forward_min_return",
    "forward_passive_breach",
    "forward_convexity_pnl",
)


@dataclass(frozen=True, slots=True)
class GateResult:
    """One target/candidate pair evaluated in and out of sample."""

    target: str
    candidate: str
    in_sample: NestedTest
    out_of_sample: OutOfSampleTest
    passed: bool
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class KillTestReport:
    """Aggregate K7/K8 verdict."""

    gates: tuple[GateResult, ...]
    calibration: Mapping[str, CalibrationReport]
    k7_passed: bool
    k8_passed: bool
    notes: tuple[str, ...] = field(default_factory=tuple)


def prepare_features(panel: pd.DataFrame, *, moneyness: float) -> pd.DataFrame:
    """Derive the regression matrix from the raw panel.

    ``forward_convexity_pnl`` is the realized profit of one unit of the hedge
    over the forward window, net of nothing: it is deliberately gross of costs
    so the regression measures information, not execution.
    """

    frame = panel.copy()
    # The headline gap subtracts an *actively defended* model probability from a
    # *passive* market probability, so part of it is the value of defence rather
    # than a disagreement about the world.  ``gap_passive`` compares the same
    # passive event on both sides and is the like-for-like divergence.
    if "gap_passive" not in frame.columns:
        frame["gap_passive"] = frame["model_passive_ruin"] - frame["market_ruin"]
    frame["log_vix"] = np.log(frame["vix"])
    frame["term_slope"] = frame["term_slope"].fillna(1.0)
    frame["intercept"] = 1.0
    forward = frame["forward_return"].to_numpy()
    payoff = np.maximum(moneyness - (1.0 + forward), 0.0)
    frame["forward_convexity_pnl"] = payoff
    return frame


def _design(frame: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    return frame[list(columns)].to_numpy(dtype=np.float64)


def run_gate(
    frame: pd.DataFrame,
    *,
    target: str,
    candidate: str,
    lags: int,
    embargo: int,
    min_train: int,
) -> GateResult:
    """Evaluate one candidate regressor against the restricted baseline."""

    columns = ["intercept", *RESTRICTED_FEATURES, candidate, target]
    usable = frame[columns].replace([np.inf, -np.inf], np.nan).dropna()
    y = usable[target].to_numpy(dtype=np.float64)
    restricted = _design(usable, ["intercept", *RESTRICTED_FEATURES])
    extra = usable[[candidate]].to_numpy(dtype=np.float64)

    in_sample = nested_hac_test(y, restricted, extra, lags=lags)
    out_of_sample = walk_forward_oos(
        y, restricted, extra, embargo=embargo, min_train=min_train
    )

    reasons: list[str] = []
    if not (in_sample.wald_p_value < 0.05):
        reasons.append("in-sample HAC Wald test does not reject at the 5% level")
    if not (out_of_sample.oos_r2 > 0.0):
        reasons.append(
            "out-of-sample R-squared against the restricted model is not positive"
        )
    if not (out_of_sample.clark_west_p_value < 0.05):
        reasons.append(
            "Clark-West test does not reject the nested null at the 5% level"
        )
    return GateResult(
        target=target,
        candidate=candidate,
        in_sample=in_sample,
        out_of_sample=out_of_sample,
        passed=not reasons,
        reasons=tuple(reasons),
    )


def run_kill_tests(
    panel: pd.DataFrame,
    *,
    moneyness: float,
    horizon_trading_days: int,
    candidates: Sequence[str] = (
        "model_robust_ruin",
        "model_passive_ruin",
        "gap",
        "gap_passive",
        "gap_enforcement",
    ),
) -> KillTestReport:
    """Run K7 (incremental information) and K8 (calibration)."""

    frame = prepare_features(panel, moneyness=moneyness)
    # Weekly observations with a 21-trading-day forward window overlap for four
    # rows, so both the HAC bandwidth and the walk-forward embargo use that.
    overlap = max(int(round(horizon_trading_days / 5.0)), 1)
    lags = overlap + 1
    min_train = 156

    gates: list[GateResult] = []
    for target in TARGETS:
        if target not in frame.columns:
            continue
        for candidate in candidates:
            if candidate not in frame.columns:
                continue
            gates.append(
                run_gate(
                    frame,
                    target=target,
                    candidate=candidate,
                    lags=lags,
                    embargo=overlap,
                    min_train=min_train,
                )
            )

    outcomes = frame["forward_passive_breach"].to_numpy(dtype=np.float64)
    calibration: dict[str, CalibrationReport] = {}
    for name in ("model_passive_ruin", "model_robust_ruin", "market_ruin"):
        if name not in frame.columns:
            continue
        calibration[name] = calibration_report(
            frame[name].to_numpy(dtype=np.float64), outcomes
        )

    breach_gates = [gate for gate in gates if gate.target == "forward_passive_breach"]
    k7_passed = any(
        gate.passed for gate in gates if gate.candidate in {"model_robust_ruin", "gap"}
    )
    primary = calibration.get("model_passive_ruin")
    k8_passed = bool(
        primary is not None
        and primary.base_rate > 0.0
        and primary.brier_skill_score > 0.0
        and primary.reliability < primary.resolution
    )
    notes: list[str] = []
    if not breach_gates:
        notes.append("no realized breach target was available in the sample")
    if primary is not None and primary.base_rate == 0.0:
        notes.append(
            "the realized breach rate is zero in this sample, so K8 cannot be "
            "closed in either direction from these data"
        )
    return KillTestReport(
        gates=tuple(gates),
        calibration=calibration,
        k7_passed=k7_passed,
        k8_passed=k8_passed,
        notes=tuple(notes),
    )


def gates_to_frame(report: KillTestReport) -> pd.DataFrame:
    """Tabular view of the gate results for the written report."""

    rows = []
    for gate in report.gates:
        rows.append(
            {
                "target": gate.target,
                "candidate": gate.candidate,
                "n": gate.in_sample.n_observations,
                "restricted_r2": gate.in_sample.restricted_r_squared,
                "full_r2": gate.in_sample.full_r_squared,
                "delta_r2": gate.in_sample.incremental_r_squared,
                "hac_t": gate.in_sample.t_statistics[0],
                "wald_p": gate.in_sample.wald_p_value,
                "oos_r2": gate.out_of_sample.oos_r2,
                "clark_west_t": gate.out_of_sample.clark_west_statistic,
                "clark_west_p": gate.out_of_sample.clark_west_p_value,
                "n_forecasts": gate.out_of_sample.n_forecasts,
                "passed": gate.passed,
            }
        )
    return pd.DataFrame(rows)


def calibration_to_frame(report: KillTestReport) -> pd.DataFrame:
    rows = []
    for name, item in report.calibration.items():
        rows.append(
            {
                "forecast": name,
                "n": item.n_observations,
                "mean_forecast": item.mean_forecast,
                "base_rate": item.base_rate,
                "brier": item.brier_score,
                "climatology_brier": item.climatology_brier,
                "brier_skill": item.brier_skill_score,
                "reliability": item.reliability,
                "resolution": item.resolution,
            }
        )
    return pd.DataFrame(rows)
