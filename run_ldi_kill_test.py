#!/usr/bin/env python3
"""Re-run kill gate K7 in a multi-route pension/LDI domain.

    python3 run_ldi_kill_test.py                # download, solve, test, report
    python3 run_ldi_kill_test.py --offline      # reuse the fingerprinted cache
    python3 run_ldi_kill_test.py --rebuild-panel

The retail study in ``docs/ALPHA_RESULTS.md`` closed K7 negatively where the
survival state collapses to a single cushion coordinate, and predicted that the
reachability value would beat a passive distance statistic by a margin that
grows with the number of independently binding constraints.  This script tests
that prediction on a hedged pension scheme whose collateral boundary, settlement
pipeline, and hedge mandate are three separate coordinates and whose defence is
route dependent.

Exit code 0 means the study completed, whatever the verdict.  Exit code 2 means
it could not be run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

REPOSITORY_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from reachability_risk.alpha import DataFetchError, fetch_sources  # noqa: E402
from reachability_risk.ldi.config import (  # noqa: E402
    LDI_CONFIGURATIONS_TRIED,
    LDIConfig,
)
from reachability_risk.ldi.data import UK_SOURCES, load_uk_bundle  # noqa: E402
from reachability_risk.ldi.decision import (  # noqa: E402
    break_even_ratio,
    cost_ratio_sensitivity,
    evaluate_decision_loss,
)
from reachability_risk.ldi.killtest import (  # noqa: E402
    CANDIDATES,
    calibration_to_frame,
    gates_to_frame,
    run_ldi_kill_tests,
)
from reachability_risk.ldi.panel import load_or_build_ldi_panel  # noqa: E402


PASSIVE_SIGNALS: tuple[str, ...] = (
    "yield_headroom_bp",
    "fast_liquidity_headroom_bp",
    "headroom_over_vol",
    "fast_headroom_over_vol",
)

#: Passive metrics measure safety, so a de-risking policy must trigger on their
#: *negation*: low headroom is the dangerous state.
NEGATED_SIGNALS: tuple[str, ...] = PASSIVE_SIGNALS


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def prepare_signals(panel: pd.DataFrame) -> pd.DataFrame:
    """Orient every candidate so that larger means more dangerous."""

    frame = panel.copy()
    for name in NEGATED_SIGNALS:
        if name in frame.columns:
            frame[f"danger_{name}"] = -frame[name]
    return frame


def decide(
    kill, losses: pd.DataFrame, retail_reference: Mapping[str, float]
) -> dict[str, object]:
    """Apply the prediction stated at the end of the retail study."""

    reachability = [
        name
        for name in losses.index
        if name.startswith("ldi_") or name.startswith("attrib_")
    ]
    passive = [name for name in losses.index if name.startswith("danger_")]
    best_reachability = (
        float(losses.loc[reachability, "loss_per_period"].min())
        if reachability
        else float("nan")
    )
    best_passive = (
        float(losses.loc[passive, "loss_per_period"].min()) if passive else float("nan")
    )
    never = float(losses.loc["never_derisk", "loss_per_period"])

    within = gates_to_frame(kill)
    within = within[within["design"] == "within_date"]
    core = within[within["candidate"].isin({"ldi_robust_ruin", "ldi_nominal_ruin"})]
    best_delta = float(core["delta_r2"].max()) if len(core) else float("nan")
    best_partial = float(core["partial_r2"].max()) if len(core) else float("nan")

    conditions = [
        (
            "within-date: reachability adds information beyond route-aware passive headroom",
            bool(kill.within_date_passed),
            f"best incremental within-date R-squared {best_delta:.5f} "
            f"(partial R-squared {best_partial:.4f})",
        ),
        (
            "decision loss: a reachability-driven policy beats the best passive-driven policy",
            bool(np.isfinite(best_reachability) and best_reachability < best_passive),
            f"{best_reachability:.4f} versus {best_passive:.4f} per decision",
        ),
        (
            "decision loss: acting on the signal beats never acting",
            bool(np.isfinite(best_reachability) and best_reachability < never),
            f"{best_reachability:.4f} versus {never:.4f} per decision",
        ),
        (
            "per-scheme out-of-sample power survives in a majority of gates",
            bool(kill.time_series_passed),
            kill.notes[1] if len(kill.notes) > 1 else "",
        ),
        (
            "margin exceeds the single-route retail benchmark",
            bool(
                np.isfinite(best_delta)
                and best_delta > retail_reference["max_incremental_r2"]
            ),
            f"{best_delta:.4f} versus {retail_reference['max_incremental_r2']:.4f} in the retail study",
        ),
    ]
    met = sum(1 for _, ok, _ in conditions if ok)
    if met >= 4:
        headline = (
            "SUPPORTED: the multi-route domain shows the incremental value the "
            "single-route domain did not."
        )
    elif met >= 2:
        headline = (
            "PARTIAL: the reachability value adds something in the multi-route "
            "domain, but not enough to close K7."
        )
    else:
        headline = (
            "NOT SUPPORTED: adding routes, settlement lags, and a mandate "
            "constraint did not produce the predicted margin. The joint-"
            "integration thesis is dead rather than narrowed."
        )
    return {
        "headline": headline,
        "conditions": [
            {"name": name, "met": ok, "detail": detail}
            for name, ok, detail in conditions
        ],
        "conditions_met": met,
        "best_reachability_loss": best_reachability,
        "best_passive_loss": best_passive,
        "never_derisk_loss": never,
        "best_within_date_delta_r2": best_delta,
        "best_within_date_partial_r2": best_partial,
    }


def write_figures(
    panel: pd.DataFrame, losses: pd.DataFrame, directory: Path
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    crisis = panel[panel["date"].between("2022-01-01", "2023-03-31")]
    thin = crisis[crisis["buffer"] == 0.05]
    if len(thin):
        figure, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
        for topology, group in thin.groupby("topology"):
            axes[0].plot(
                group["date"], group["ldi_robust_ruin"], linewidth=1.4, label=topology
            )
            axes[1].plot(
                group["date"],
                group["attrib_settlement_lag"],
                linewidth=1.4,
                label=topology,
            )
        breaches = thin[thin["forward_waterfall_breach"] > 0.5]
        axes[0].scatter(
            breaches["date"],
            breaches["ldi_robust_ruin"],
            s=14,
            color="black",
            zorder=5,
            label="realized breach",
        )
        axes[0].set_ylabel("robust ruin probability")
        axes[0].set_title(
            "Two schemes, identical liquid assets and identical headroom, "
            "different settlement lags"
        )
        axes[0].legend(fontsize=8)
        axes[0].grid(alpha=0.25)
        axes[1].set_ylabel("ruin attributable to the lag")
        axes[1].legend(fontsize=8)
        axes[1].grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(directory / "ldi_crisis.png", dpi=140)
        plt.close(figure)
        written.append("ldi_crisis.png")

    figure, axis = plt.subplots(figsize=(9, 4.8))
    ordered = losses.sort_values("loss_per_period")
    colors = [
        "tab:red"
        if name.startswith("ldi_") or name.startswith("attrib_")
        else ("tab:grey" if name.endswith("derisk") else "tab:blue")
        for name in ordered.index
    ]
    axis.barh(range(len(ordered)), ordered["loss_per_period"], color=colors)
    axis.set_yticks(range(len(ordered)))
    axis.set_yticklabels(ordered.index, fontsize=8)
    axis.invert_yaxis()
    axis.set_xlabel("realized loss per decision (lower is better)")
    axis.set_title("Decision loss: reachability (red) vs passive headroom (blue)")
    axis.grid(alpha=0.25, axis="x")
    figure.tight_layout()
    figure.savefig(directory / "ldi_decision_loss.png", dpi=140)
    plt.close(figure)
    written.append("ldi_decision_loss.png")

    pair = panel[panel["buffer"] == 0.05]
    if len(pair):
        figure, axis = plt.subplots(figsize=(7.5, 5.5))
        for topology, group in pair.groupby("topology"):
            axis.scatter(
                group["ldi_robust_ruin"],
                group["forward_waterfall_worst_buffer"],
                s=6,
                alpha=0.35,
                label=topology,
            )
        axis.axhline(0.0, color="black", linewidth=0.9, linestyle=":")
        axis.set_xlabel("robust ruin probability")
        axis.set_ylabel("realized worst buffer over the next two weeks")
        axis.set_title("Forecast against outcome, thin-buffer schemes")
        axis.legend(fontsize=8)
        axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(directory / "ldi_scatter.png", dpi=140)
        plt.close(figure)
        written.append("ldi_scatter.png")
    return written


def _markdown(frame: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    formatted = frame.copy()
    for column in formatted.columns:
        if formatted[column].dtype.kind == "f":
            formatted[column] = formatted[column].map(
                lambda v: "n/a" if not np.isfinite(v) else floatfmt.format(v)
            )
        else:
            formatted[column] = formatted[column].astype(str)
    header = (
        "| "
        + " | ".join([str(formatted.index.name or "")] + list(formatted.columns))
        + " |"
    )
    divider = "|" + "|".join(["---"] * (len(formatted.columns) + 1)) + "|"
    lines = [header, divider]
    for index, row in formatted.iterrows():
        lines.append("| " + " | ".join([str(index)] + list(row.to_numpy())) + " |")
    return "\n".join(lines)


def render(
    *,
    verdict: Mapping[str, object],
    gates: pd.DataFrame,
    calibration: pd.DataFrame,
    losses: pd.DataFrame,
    sensitivity: pd.DataFrame,
    break_even: Mapping[str, float],
    best_passive: str,
    provenance: Mapping[str, object],
    figures: Sequence[str],
    counterexample: pd.DataFrame,
    notes: Sequence[str],
) -> str:
    lines: list[str] = []
    add = lines.append
    add("# Kill Gate K7, Re-run in a Multi-Route Pension Domain")
    add("")
    add(f"**Verdict — {verdict['headline']}**")
    add("")
    add(
        "Generated by `run_ldi_kill_test.py`. This is the falsifiable follow-up "
        "named after the retail study, which "
        "predicted that the reachability value would beat a passive distance "
        "statistic by a margin that grows with the number of independently "
        "binding constraints, and that if the margin were still zero here the "
        "joint-integration thesis of `NOVELTY_BOUNDARY.md` would be dead rather "
        "than narrowed."
    )
    add("")
    add("## 1. Prediction and outcome")
    add("")
    add("| Condition | Met | Evidence |")
    add("|---|---|---|")
    for item in verdict["conditions"]:  # type: ignore[index]
        add(f"| {item['name']} | {'yes' if item['met'] else 'NO'} | {item['detail']} |")
    add("")
    add("## 2. The counterexample, instantiated")
    add("")
    add(
        "At any fixed collateral buffer the two route topologies hold the same "
        "total liquid assets and the same posted collateral. Every passive "
        "headroom statistic that ignores settlement timing assigns them the same "
        "number, and their *passive* ruin probabilities are identical to machine "
        "precision because the passive policy draws on no routes at all. Their "
        "*controlled* ruin probabilities differ."
    )
    add("")
    add(_markdown(counterexample))
    add("")
    add("## 3. Within-date test — the decisive one")
    add("")
    add(
        "Every variable is demeaned by its own date, which removes yield level, "
        "yield volatility, the regime, and every other common driver. What "
        "remains is the question the theorem is about: on the same day, does the "
        "reachability value rank schemes better than the passive metrics do? The "
        "restricted baseline includes `fast_liquidity_headroom_bp`, which already "
        "distinguishes the two topologies, so this is not a test against a "
        "route-blind adversary."
    )
    add("")
    within = gates[gates["design"] == "within_date"].drop(columns=["design"])
    add(_markdown(within.set_index("target")))
    add("")
    add("## 4. Per-scheme time-series test")
    add("")
    series = gates[gates["design"].str.startswith("time_series")]
    summary = series.groupby("candidate").agg(
        gates=("passed", "size"),
        passed=("passed", "sum"),
        median_delta_r2=("delta_r2", "median"),
        median_oos_r2=("oos_r2", "median"),
        min_wald_p=("wald_p", "min"),
    )
    add(_markdown(summary))
    add("")
    add("## 5. Decision loss")
    add("")
    add(
        "Each signal drives the same policy: de-risk when the signal exceeds its "
        "own trailing ninetieth percentile. The threshold is fixed in advance and "
        "shared, the trailing window is closed on the left, and de-risking is "
        "assumed to prevent the breach. A forced hedge close-out is priced at "
        "twenty-five times the cost of one unnecessary de-risking."
    )
    add("")
    add(_markdown(losses))
    add("")
    add(
        "`danger_yield_headroom_bp` and `danger_fast_liquidity_headroom_bp` never "
        "trigger, and their loss is therefore identical to never acting. That is "
        "not a defect: both are constant through time for a given scheme, so a "
        "trailing-percentile rule can never fire on them. It is the cleanest "
        "statement of the split this study found. Those two metrics are purely "
        "*cross-sectional* -- they rank balance sheets and say nothing about "
        "when -- which is exactly why they compete in the within-date test of "
        "section 3 and cannot compete here."
    )
    add("")
    add("### 5.1 Break-even breach cost")
    add("")
    add(
        "The ranking above is not a property of the signals alone. The "
        "reachability values catch more breaches than "
        f"`{best_passive}` does, and pay for it with more false alarms. Which "
        "matters more depends entirely on how much worse a forced hedge "
        "close-out is than a week of pre-emptive de-risking. The break-even "
        "multiple is where the two policies cost the same:"
    )
    add("")
    add("| Candidate | Break-even breach cost | Beats the passive baseline when |")
    add("|---|---|---|")
    for name, ratio in break_even.items():
        if not np.isfinite(ratio):
            verdict_text = "never — it catches no more breaches"
            shown = "n/a"
        elif ratio <= 0.0:
            verdict_text = "always — it catches more with fewer triggers"
            shown = "0"
        else:
            verdict_text = f"a close-out costs more than {ratio:.0f} de-riskings"
            shown = f"{ratio:.1f}x"
        add(f"| {name} | {shown} | {verdict_text} |")
    add("")
    add(
        "The headline table above prices a close-out at 25 times a de-risking. "
        "A reader who believes a forced unwind of a liability hedge into a "
        "dislocated gilt market is worse than that should read the break-even "
        "column, not the headline."
    )
    add("")
    add("### 5.2 Loss across breach costs")
    add("")
    add(_markdown(sensitivity))
    add("")
    add("## 6. Calibration of the multi-route probabilities")
    add("")
    add(_markdown(calibration.set_index("forecast")))
    add("")
    for note in notes:
        add(f"- {note}")
    if notes:
        add("")
    add("## 7. Figures")
    add("")
    for name in figures:
        add(f"![{name}](figures/{name})")
        add("")
    add("## 8. Provenance")
    add("")
    add("| Key | Value |")
    add("|---|---|")
    for key, value in provenance.items():
        add(f"| {key} | `{value}` |")
    add("")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=REPOSITORY_ROOT / "data" / "uk")
    parser.add_argument("--reports", type=Path, default=REPOSITORY_ROOT / "reports")
    parser.add_argument("--docs", type=Path, default=REPOSITORY_ROOT / "docs")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--refresh-data", action="store_true")
    parser.add_argument("--rebuild-panel", action="store_true")
    parser.add_argument("--workers", type=int, default=None)
    arguments = parser.parse_args(argv)

    try:
        _log("ingesting Bank of England and FTSE history")
        fetch_sources(
            arguments.cache,
            UK_SOURCES,
            offline=arguments.offline,
            refresh=arguments.refresh_data,
        )
        bundle = load_uk_bundle(arguments.cache)
    except DataFetchError as error:
        print(f"data ingestion failed: {error}", file=sys.stderr)
        return 2

    config = LDIConfig()
    _log(
        f"data {bundle.start.date()}..{bundle.end.date()}  "
        f"manifest {bundle.manifest_hash[:16]}  config {config.specification_hash()[:16]}"
    )

    _log("solving the multi-route reachability panel")
    artifact = load_or_build_ldi_panel(
        bundle,
        config,
        arguments.reports / "ldi_panel.csv",
        rebuild=arguments.rebuild_panel,
        progress=_log,
        workers=arguments.workers,
        checkpoint_dir=arguments.reports / "ldi_checkpoints",
    )
    panel = artifact.frame
    _log(f"panel rows: {len(panel)} across {panel['date'].nunique()} dates")

    _log("running the within-date and per-scheme kill gates")
    kill = run_ldi_kill_tests(panel, horizon_trading_days=config.horizon_trading_days)
    for note in kill.notes:
        _log(f"  {note}")

    _log("scoring decision loss")
    prepared = prepare_signals(panel)
    signals = [*CANDIDATES, *(f"danger_{name}" for name in NEGATED_SIGNALS)]
    losses = evaluate_decision_loss(prepared, signals=signals)
    sensitivity = cost_ratio_sensitivity(prepared, signals=signals)
    passive_names = [name for name in losses.index if name.startswith("danger_")]
    best_passive_name = (
        losses.loc[passive_names, "loss_per_period"].idxmin() if passive_names else ""
    )
    break_even = {
        name: break_even_ratio(losses, candidate=name, baseline=best_passive_name)
        for name in CANDIDATES
        if name in losses.index
    }
    for name, ratio in break_even.items():
        _log(f"  break-even breach cost for {name}: {ratio:.1f}x")

    counterexample = (
        panel[panel["buffer"] == 0.05]
        .groupby("topology")[
            [
                "yield_headroom_bp",
                "total_liquidity_headroom_bp",
                "ldi_passive_ruin",
                "ldi_nominal_ruin",
                "ldi_robust_ruin",
                "attrib_settlement_lag",
                "forward_waterfall_breach",
                "forward_waterfall_worst_buffer",
            ]
        ]
        .mean()
    )

    retail_reference = {"max_incremental_r2": 0.0182}
    verdict = decide(kill, losses, retail_reference)
    _log(verdict["headline"])

    figures = write_figures(panel, losses, arguments.docs / "figures")
    provenance = {
        "data_manifest_hash": bundle.manifest_hash,
        "config_hash": config.specification_hash(),
        "panel_digest": artifact.provenance["panel_digest"],
        "panel_rows": artifact.provenance["row_count"],
        "panel_dates": artifact.provenance["date_count"],
        "configurations_tried": LDI_CONFIGURATIONS_TRIED,
        "retail_benchmark_incremental_r2": retail_reference["max_incremental_r2"],
    }
    gates = gates_to_frame(kill)
    document = render(
        verdict=verdict,
        gates=gates,
        calibration=calibration_to_frame(kill),
        losses=losses,
        sensitivity=sensitivity,
        break_even=break_even,
        best_passive=best_passive_name,
        provenance=provenance,
        figures=figures,
        counterexample=counterexample,
        notes=kill.notes,
    )
    (arguments.docs / "LDI_RESULTS.md").write_text(document, encoding="utf-8")
    gates.to_csv(arguments.reports / "ldi_gates.csv", index=False)
    losses.to_csv(arguments.reports / "ldi_decision_loss.csv")

    payload = {
        "verdict": verdict,
        "provenance": dict(provenance),
        "within_date_passed": kill.within_date_passed,
        "time_series_passed": kill.time_series_passed,
        "notes": list(kill.notes),
        "counterexample": json.loads(counterexample.to_json(orient="index")),
        "calibration": json.loads(calibration_to_frame(kill).to_json(orient="records")),
        "decision_loss": json.loads(losses.to_json(orient="index")),
        "cost_ratio_sensitivity": json.loads(sensitivity.to_json(orient="index")),
        "break_even_breach_cost": {k: float(v) for k, v in break_even.items()},
        "best_passive_signal": best_passive_name,
    }
    (arguments.reports / "ldi_results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8",
    )
    _log(f"wrote {arguments.docs / 'LDI_RESULTS.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
