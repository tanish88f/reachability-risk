#!/usr/bin/env python3
"""Reproduce the entire retail convexity-alpha study from raw public data.

    python analysis/retail_study.py                # download, solve, backtest, report
    python analysis/retail_study.py --offline      # reuse the cached download
    python analysis/retail_study.py --rebuild-panel

The script ingests public index history, solves the enforced-wealth reachability
problem on every weekly decision date, estimates the option-implied ruin
probability, runs the three-way strategy comparison, applies kill gates K7 and
K8, runs the adversarial battery, writes a hash-chained audit ledger, and
writes a report under ``reports/rerun/``. The report of the original run is
``registration/ALPHA_RESULTS.md``.

The exit code is 0 when the study completes, whatever the verdict.  A negative
verdict is a result, not a failure.  Exit code 2 means the study could not be
run at all.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from reachability_risk.alpha import (  # noqa: E402
    CONFIGURATIONS_TRIED,
    AlphaConfig,
    AuditLedger,
    DataFetchError,
    ExecutionConfig,
    build_audit_document,
    fetch_sources,
    ledger_trade_envelope,
    load_bundle,
    price_put,
    put_intrinsic,
    verify_ledger,
)
from reachability_risk.alpha.adversarial import (  # noqa: E402
    lookahead_audit,
    multiplicity_report,
    orthogonalized_gap,
    repackaging_report,
    subperiod_table,
    yearly_table,
)
from reachability_risk.alpha.backtest import (  # noqa: E402
    STRATEGIES,
    CausalRanker,
    CausalStandardizer,
    annualization_factor,
    hedge_fraction_from_score,
    max_drawdown,
    run_backtest,
    summarize,
    write_backtest_outputs,
)
from reachability_risk.alpha.calendar import monthly_expiries  # noqa: E402
from reachability_risk.alpha.killtest import (  # noqa: E402
    calibration_to_frame,
    gates_to_frame,
    run_kill_tests,
)
from reachability_risk.alpha.panel import load_or_build_panel  # noqa: E402
from reachability_risk.alpha.records import PASSIVE_POLICY_DESCRIPTION  # noqa: E402
from reachability_risk.alpha.report import (  # noqa: E402
    decide,
    render_report,
    risk_management_table,
    write_figures,
)


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def validate_option_pricing(
    bundle, config: AlphaConfig
) -> tuple[dict[str, float], pd.Series]:
    """Reprice the CBOE PPUT strategy and compare with the published index.

    A pricing model that cannot reproduce a real, transacted, published hedge
    has no business pricing a hypothetical one, so this runs before anything is
    concluded from the backtest.
    """

    frame = bundle.frame
    execution = ExecutionConfig.from_alpha_config(config)
    expiries = monthly_expiries(pd.DatetimeIndex(frame.index))
    expiries = expiries[
        (expiries >= pd.Timestamp(config.start_date))
        & (expiries <= pd.Timestamp(config.end_date))
    ]
    rows: list[dict[str, float]] = []
    for open_date, close_date in zip(expiries[:-1], expiries[1:]):
        row = frame.loc[open_date]
        spot = float(row["spx"])
        tenor = float((close_date - open_date).days)
        quote = price_put(
            spot=spot,
            moneyness=config.option_moneyness,
            tenor_calendar_days=tenor,
            vix=float(row["vix"]),
            skew_index=float(row["skew"]),
            risk_free_rate=float(row["risk_free"]),
            dividend_yield=float(row["dividend_yield"]),
            execution=execution,
        )
        payoff = put_intrinsic(quote.strike, float(frame.loc[close_date, "spx"]))
        total = frame["sp500tr"] if "sp500tr" in frame else frame["spx"]
        carry = 1.0 + float(row["risk_free"]) * tenor / 365.25
        rows.append(
            {
                "close_date": close_date,
                "synthetic": float(total.loc[close_date] / total.loc[open_date] - 1.0)
                - quote.buy / spot * carry
                + payoff / spot,
                "published": float(
                    frame.loc[close_date, "pput"] / frame.loc[open_date, "pput"] - 1.0
                ),
                "premium_fraction": quote.buy / spot,
            }
        )
    table = pd.DataFrame(rows).set_index("close_date").dropna()
    difference = table["synthetic"] - table["published"]
    periods = 12.0
    metrics = {
        "correlation_with_published_pput": float(
            table[["synthetic", "published"]].corr().iloc[0, 1]
        ),
        "annualized_tracking_error": float(difference.std(ddof=1) * np.sqrt(periods)),
        "annualized_mean_difference": float(difference.mean() * periods),
        "annual_premium_spend": float(table["premium_fraction"].mean() * periods),
        "cycles_compared": float(len(table)),
    }
    return metrics, (1.0 + table["published"]).cumprod()


def emit_ledger(
    bundle,
    panel: pd.DataFrame,
    config: AlphaConfig,
    result,
    path: Path,
) -> tuple[int, str]:
    """Write one canonical audit record for every emitted decision."""

    ledger = AuditLedger(path)
    passive_hash = _hash_text(PASSIVE_POLICY_DESCRIPTION)
    scenario_hash = _hash_text(
        json.dumps(
            {
                "manifest": bundle.manifest_hash,
                "config": config.specification_hash(),
                "panel_rows": int(len(panel)),
            },
            sort_keys=True,
        )
    )
    from reachability_risk.alpha.engine import EngineOutput
    from reachability_risk.alpha.signal import SignalDecision

    for open_date, row in (
        result.decisions.reset_index().set_index("open_date").iterrows()
    ):
        signal_date = pd.Timestamp(row["signal_date"])
        panel_row = panel.loc[signal_date]
        engine_output = EngineOutput(
            cushion=float(panel_row["cushion"]),
            maintenance_rate=float(panel_row["maintenance_rate"]),
            regime=int(panel_row["regime"]),
            regime_volatility=(float(panel_row["regime_vol"]),),
            maintenance_rates=(float(panel_row["maintenance_rate"]),),
            passive_ruin=float(panel_row["model_passive_ruin"]),
            nominal_ruin=float(panel_row["model_nominal_ruin"]),
            robust_ruin=float(panel_row["model_robust_ruin"]),
            recommended_retention=float(panel_row["recommended_retention"]),
            attribution={
                "margin_escalation": float(panel_row["attrib_margin_escalation"]),
                "defense_capacity": float(panel_row["attrib_defense_capacity"]),
                "active_defense": float(panel_row["attrib_active_defense"]),
                "model_ambiguity": float(panel_row["attrib_model_ambiguity"]),
            },
            warnings=(),
        )
        decision = SignalDecision(
            decision=str(row["decision"]),
            gap=float(panel_row["gap"]),
            z_score=float(row["gap_z"]) if np.isfinite(row["gap_z"]) else 0.0,
            intensity=float(row["hedge_enforced_gap"]),
            model_ruin=float(panel_row["model_robust_ruin"]),
            market_ruin=float(panel_row["market_ruin"]),
            history_length=int(len(panel.loc[:signal_date])),
        )
        cycle = result.cycles[result.cycles["open_date"] == open_date]
        premium = float(cycle["premium_fraction"].iloc[0]) if len(cycle) else 0.0
        notional = float(row["hedge_enforced_gap"])
        document = build_audit_document(
            audit_id=f"retail-convexity-{pd.Timestamp(open_date).date()}",
            as_of=pd.Timestamp(open_date).strftime("%Y-%m-%dT21:00:00+00:00"),
            config=config,
            engine_output=engine_output,
            scenario_set_hash=scenario_hash,
            passive_policy_hash=passive_hash,
            decision=decision,
            hedge_notional_fraction=notional,
            hedge_premium_fraction=notional * premium,
            hedge_worst_case_fraction=notional * premium * 1.5,
            extra_warnings=(
                "Physical transition kernel estimated from realized returns only; "
                "no option-implied information enters the engine.",
                "Market-implied comparator uses a three-moment NIG surrogate for "
                "the risk-neutral density, not a quoted option chain.",
            ),
        )
        ledger.append(
            document,
            trade=ledger_trade_envelope(
                decision=decision,
                market_ruin=float(panel_row["market_ruin"]),
                market_standard_error=float(panel_row["market_ruin_standard_error"]),
                gap_enforcement=float(panel_row["gap_enforcement"]),
                strategy_positions={
                    name: float(row[f"hedge_{name}"]) for name in STRATEGIES
                },
            ),
        )
    return verify_ledger(path)


def signal_variant_summary(
    values: pd.Series,
    config: AlphaConfig,
    result,
    *,
    label: str,
    ranked: bool = False,
) -> pd.DataFrame:
    """Backtest one alternative signal series on the realized roll calendar.

    The series is standardized causally with the same window, thresholds, and
    sizing map the primary rule uses, so a variant is never flattered by a
    different scale.
    """

    scaler: CausalStandardizer | CausalRanker = (
        CausalRanker(config.signal_window, config.signal_min_periods)
        if ranked
        else CausalStandardizer(config.signal_window, config.signal_min_periods)
    )
    scores: dict[pd.Timestamp, float] = {}
    for date, value in values.items():
        scores[pd.Timestamp(date)] = scaler.score(float(value))
        scaler.observe(float(value))

    cycles = result.cycles
    tenor_years = cycles["tenor_days"].to_numpy() / 365.25
    cash = cycles["risk_free_at_open"].to_numpy() * tenor_years
    unit_pnl = cycles["payoff_fraction"].to_numpy() - cycles[
        "premium_fraction"
    ].to_numpy() * (1.0 + cycles["risk_free_at_open"].to_numpy() * tenor_years)
    notional = np.asarray(
        [
            hedge_fraction_from_score(
                scores.get(pd.Timestamp(date), float("nan")), config
            )
            for date in cycles["signal_date"]
        ]
    )
    returns = cycles["spx_total_return"].to_numpy() + notional * unit_pnl
    periods = annualization_factor(cycles)
    excess = returns - cash
    nav = np.cumprod(1.0 + returns)
    deviation = float(np.std(excess, ddof=1))
    return pd.DataFrame(
        [
            {
                "strategy": label,
                "cagr": float(nav[-1] ** (periods / len(returns)) - 1.0),
                "sharpe": float(np.mean(excess) / deviation * np.sqrt(periods))
                if deviation > 0
                else float("nan"),
                "max_drawdown": max_drawdown(nav),
                "mean_hedge_notional": float(notional.mean()),
                "active_cycles": int(
                    np.sum(
                        np.abs(
                            notional
                            - cycles["hedge_notional_static_convexity"].to_numpy()
                        )
                        > 1e-12
                    )
                ),
                "final_nav": float(nav[-1]),
            }
        ]
    ).set_index("strategy")


def secondary_summaries(
    panel: pd.DataFrame, config: AlphaConfig, result
) -> pd.DataFrame:
    """Post-hoc variants, reported separately so they cannot flatter the verdict.

    ``gap_passive`` is the like-for-like divergence: the model's *passive* ruin
    probability minus the market's, both for the same undefended event.  The
    pre-stated headline gap instead subtracts an actively defended model
    probability from a passive market one, so a large part of it is the value of
    defence rather than a disagreement about the world.  That mismatch was
    noticed after the first results were seen, which is exactly why these rows
    are reported as diagnostics and are not allowed to change the verdict.
    """

    frame = panel.copy()
    frame["gap_passive"] = frame["model_passive_ruin"] - frame["market_ruin"]
    parts = [
        signal_variant_summary(
            orthogonalized_gap(panel, signal="gap").dropna(),
            config,
            result,
            label="orthogonalized_gap",
        ),
        signal_variant_summary(
            frame["gap_passive"], config, result, label="gap_passive_posthoc"
        ),
        signal_variant_summary(
            frame["gap_enforcement"], config, result, label="gap_enforcement_posthoc"
        ),
        signal_variant_summary(
            -frame["gap"], config, result, label="gap_sign_reversed_posthoc"
        ),
        signal_variant_summary(
            frame["gap"], config, result, label="gap_rank_posthoc", ranked=True
        ),
        signal_variant_summary(
            frame["gap_passive"],
            config,
            result,
            label="gap_passive_rank_posthoc",
            ranked=True,
        ),
    ]
    return pd.concat(parts)


def levered_summary(result, config: AlphaConfig) -> dict[str, Any]:
    """Survival statistics for the three-times levered margin account."""

    frame = result.levered_daily
    output: dict[str, Any] = {}
    if frame.empty:
        return {
            name: {strategy: float("nan") for strategy in STRATEGIES} for name in ()
        }
    equity = frame["equity"]
    breaches = frame["breaches"]
    output["forced_liquidation_events"] = {
        name: float(breaches[name].iloc[-1]) for name in STRATEGIES
    }
    output["final_equity_multiple"] = {
        name: float(equity[name].iloc[-1] / equity[name].iloc[0]) for name in STRATEGIES
    }
    output["worst_equity_drawdown"] = {
        name: max_drawdown(equity[name].to_numpy()) for name in STRATEGIES
    }
    return output


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=REPOSITORY_ROOT / "data" / "raw")
    parser.add_argument("--reports", type=Path, default=REPOSITORY_ROOT / "reports")
    parser.add_argument("--docs", type=Path, default=REPOSITORY_ROOT / "reports" / "rerun")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--refresh-data", action="store_true")
    parser.add_argument("--rebuild-panel", action="store_true")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--lookahead-samples", type=int, default=6)
    arguments = parser.parse_args(argv)
    arguments.docs.mkdir(parents=True, exist_ok=True)

    try:
        _log("ingesting public index history")
        fetch_sources(
            arguments.cache, offline=arguments.offline, refresh=arguments.refresh_data
        )
        bundle = load_bundle(arguments.cache)
    except DataFetchError as error:
        print(f"data ingestion failed: {error}", file=sys.stderr)
        return 2

    config = AlphaConfig()
    _log(
        f"data {bundle.start.date()}..{bundle.end.date()}  "
        f"manifest {bundle.manifest_hash[:16]}  config {config.specification_hash()[:16]}"
    )

    _log("validating option pricing against the published CBOE PPUT index")
    validation, published_pput = validate_option_pricing(bundle, config)
    for key, value in validation.items():
        _log(f"  {key}: {value:.4f}")

    _log("solving the enforced-wealth panel (this is the expensive step)")
    artifact = load_or_build_panel(
        bundle,
        config,
        arguments.reports / "alpha_signal_panel.csv",
        rebuild=arguments.rebuild_panel,
        progress=_log,
        workers=arguments.workers,
        checkpoint_dir=arguments.reports / "panel_checkpoints",
    )
    panel = artifact.frame
    _log(f"panel rows: {len(panel)}")

    _log("running the walk-forward strategy comparison")
    result = run_backtest(bundle, panel, config)
    summary = summarize(result, config)
    write_backtest_outputs(result, arguments.reports)
    periods = float(summary.attrs["periods_per_year"])

    _log("writing the hash-chained audit ledger")
    ledger_count, ledger_head = emit_ledger(
        bundle, panel, config, result, arguments.reports / "alpha_audit_ledger.jsonl"
    )
    _log(f"  ledger records: {ledger_count}  head: {ledger_head[:16]}")

    _log("applying kill gates K7 and K8")
    kill = run_kill_tests(
        panel,
        moneyness=config.option_moneyness,
        horizon_trading_days=config.horizon_trading_days,
    )

    _log("running the adversarial battery")
    repackaging = repackaging_report(panel, signal="gap")
    multiplicity = multiplicity_report(
        result.cycles, trials=CONFIGURATIONS_TRIED, periods_per_year=periods
    )
    subperiods = subperiod_table(result.cycles, STRATEGIES)
    yearly = yearly_table(result.cycles, STRATEGIES)
    secondary = secondary_summaries(panel, config, result)
    sample_dates = list(
        panel.index[:: max(len(panel) // max(arguments.lookahead_samples, 1), 1)]
    )[: arguments.lookahead_samples]
    lookahead = lookahead_audit(bundle, config, panel, sample_dates=sample_dates)
    worst_leak = max((item.max_absolute_difference for item in lookahead), default=0.0)
    _log(f"  look-ahead audit worst difference: {worst_leak:.3e}")

    verdict = decide(summary, kill, multiplicity, repackaging)
    _log(verdict.headline)

    figures = write_figures(
        result,
        panel,
        kill,
        arguments.docs / "figures",
        external={"CBOE PPUT (published)": published_pput},
    )
    provenance: Mapping[str, object] = {
        "data_manifest_hash": bundle.manifest_hash,
        "config_hash": config.specification_hash(),
        "panel_digest": artifact.provenance["panel_digest"],
        "panel_rows": artifact.provenance["row_count"],
        "audit_ledger_head": ledger_head,
        "audit_ledger_records": ledger_count,
        "configurations_tried": CONFIGURATIONS_TRIED,
        "lookahead_worst_difference": f"{worst_leak:.3e}",
    }
    document = render_report(
        summary=summary,
        kill=kill,
        verdict=verdict,
        repackaging=repackaging,
        multiplicity=multiplicity,
        subperiods=subperiods,
        yearly=yearly,
        orthogonal_summary=secondary,
        lookahead=lookahead,
        provenance=provenance,
        figures=figures,
        validation=validation,
        levered=levered_summary(result, config),
        risk_management=risk_management_table(result.cycles),
    )
    (arguments.docs / "ALPHA_RESULTS.md").write_text(document, encoding="utf-8")

    payload = {
        "verdict": verdict.as_dict(),
        "provenance": dict(provenance),
        "summary": json.loads(summary.to_json(orient="index")),
        "validation": validation,
        "kill_gates": json.loads(gates_to_frame(kill).to_json(orient="records")),
        "calibration": json.loads(calibration_to_frame(kill).to_json(orient="records")),
        "k7_passed": kill.k7_passed,
        "k8_passed": kill.k8_passed,
        "kill_notes": list(kill.notes),
        "repackaging": {
            "explained_r_squared": repackaging.explained_r_squared,
            "residual_share": repackaging.residual_share,
            "correlations": dict(repackaging.correlations),
        },
        "multiplicity": {
            "sharpe": multiplicity.sharpe,
            "deflated_probability": multiplicity.deflated_probability,
            "trials": multiplicity.trials,
            "comparisons": {
                name: list(values) for name, values in multiplicity.comparisons.items()
            },
        },
        "stress_windows": json.loads(subperiods.to_json(orient="index")),
        "risk_management": json.loads(
            risk_management_table(result.cycles).to_json(orient="index")
        ),
        "secondary_signals": json.loads(secondary.to_json(orient="index")),
        "levered": levered_summary(result, config),
    }
    (arguments.reports / "alpha_results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8",
    )
    _log(f"wrote {arguments.docs / 'ALPHA_RESULTS.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
