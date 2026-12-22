"""Generation of ``ALPHA_RESULTS.md`` and its figures.

The report is generated, never hand-edited, so every number in it is traceable
to the run that produced it.  The verdict section is computed from the gate
outcomes rather than written by hand, which is the only way to stop a narrative
from drifting away from its evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .adversarial import MultiplicityReport, RepackagingReport
from .backtest import STRATEGIES, BacktestResult, annualization_factor, max_drawdown
from .killtest import KillTestReport, calibration_to_frame, gates_to_frame


FIGURE_DIRECTORY = "figures"


@dataclass(frozen=True, slots=True)
class Verdict:
    """Computed conclusion of the study."""

    alpha_supported: bool
    headline: str
    conditions: tuple[tuple[str, bool, str], ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "alpha_supported": self.alpha_supported,
            "headline": self.headline,
            "conditions": [
                {"name": name, "met": met, "detail": detail}
                for name, met, detail in self.conditions
            ],
        }


def decide(
    summary: pd.DataFrame,
    kill: KillTestReport,
    multiplicity: MultiplicityReport,
    repackaging: RepackagingReport,
    *,
    sharpe_target: float = 1.5,
) -> Verdict:
    """Apply the pre-registered success criteria without discretion."""

    dynamic = summary.loc["enforced_gap"]
    static = summary.loc["static_convexity"]
    passive = summary.loc["passive_distance"]

    beats_static = bool(dynamic["sharpe"] > static["sharpe"])
    beats_passive = bool(dynamic["sharpe"] > passive["sharpe"])
    clears_target = bool(dynamic["sharpe"] > sharpe_target)
    survives_regression = bool(kill.k7_passed)
    survives_multiplicity = bool(multiplicity.deflated_probability > 0.95)
    beats_static_significantly = bool(
        multiplicity.comparisons["static_convexity"][3] < 0.05
    )
    not_repackaged = bool(repackaging.explained_r_squared < 0.90)

    conditions = (
        (
            "dynamic Sharpe exceeds the static convexity hedge",
            beats_static,
            f"{dynamic['sharpe']:.3f} vs {static['sharpe']:.3f}",
        ),
        (
            "dynamic Sharpe exceeds the passive distance heuristic",
            beats_passive,
            f"{dynamic['sharpe']:.3f} vs {passive['sharpe']:.3f}",
        ),
        (
            f"dynamic Sharpe exceeds {sharpe_target} out of sample",
            clears_target,
            f"{dynamic['sharpe']:.3f}",
        ),
        (
            "K7 regression kill test survived",
            survives_regression,
            "model ruin adds out-of-sample power beyond the volatility complex"
            if survives_regression
            else "no candidate cleared the in-sample, out-of-sample, and Clark-West bars",
        ),
        (
            "Sharpe survives the multiplicity charge",
            survives_multiplicity,
            f"deflated Sharpe probability {multiplicity.deflated_probability:.3f} "
            f"over {multiplicity.trials} configurations",
        ),
        (
            "advantage over the static hedge is not a bootstrap accident",
            beats_static_significantly,
            f"paired bootstrap p = {multiplicity.comparisons['static_convexity'][3]:.3f}",
        ),
        (
            "signal is not a relabelled volatility signal",
            not_repackaged,
            f"volatility complex explains R^2 = {repackaging.explained_r_squared:.3f} of the gap",
        ),
    )
    supported = all(met for _, met, _ in conditions)
    headline = (
        "PROBABLE BUT NOT GUARANTEED: every pre-registered condition held."
        if supported
        else "NOT SUPPORTED: the alpha hypothesis fails at least one pre-registered condition."
    )
    return Verdict(alpha_supported=supported, headline=headline, conditions=conditions)


def risk_management_table(cycles: pd.DataFrame) -> pd.DataFrame:
    """What each rule buys and what it costs, whether or not alpha survives.

    A convexity overlay is not primarily a return engine, so judging it only by
    Sharpe hides the thing it is actually for.  This table reports the price of
    protection in the units a risk manager cares about: drawdown removed per
    unit of compound return given up, and what happened in the worst tail.
    """

    benchmark = cycles["spx_total_return"].to_numpy()
    periods = annualization_factor(cycles)
    base_nav = np.cumprod(1.0 + benchmark)
    base_cagr = float(base_nav[-1] ** (periods / len(benchmark)) - 1.0)
    base_drawdown = max_drawdown(base_nav)

    rows: list[dict[str, object]] = []
    for name in STRATEGIES:
        returns = cycles[f"overlay_return_{name}"].to_numpy()
        nav = np.cumprod(1.0 + returns)
        cagr = float(nav[-1] ** (periods / len(returns)) - 1.0)
        drawdown = max_drawdown(nav)
        given_up = base_cagr - cagr
        removed = drawdown - base_drawdown
        rows.append(
            {
                "strategy": name,
                "cagr_given_up_vs_spx": given_up,
                "drawdown_removed_vs_spx": removed,
                "drawdown_removed_per_point_given_up": float(removed / given_up)
                if abs(given_up) > 1e-9
                else float("nan"),
                "worst_cycle": float(returns.min()),
                "worst_cycle_spx": float(benchmark.min()),
                "fifth_percentile_cycle": float(np.percentile(returns, 5.0)),
                "fifth_percentile_spx": float(np.percentile(benchmark, 5.0)),
                "downside_deviation": float(
                    np.sqrt(np.mean(np.minimum(returns, 0.0) ** 2)) * np.sqrt(periods)
                ),
            }
        )
    return pd.DataFrame(rows).set_index("strategy")


def _frame_to_markdown(frame: pd.DataFrame, *, floatfmt: str = "{:.4f}") -> str:
    formatted = frame.copy()
    for column in formatted.columns:
        if formatted[column].dtype.kind == "f":
            formatted[column] = formatted[column].map(
                lambda value: (
                    "n/a" if not np.isfinite(value) else floatfmt.format(value)
                )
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


def write_figures(
    result: BacktestResult,
    panel: pd.DataFrame,
    kill: KillTestReport,
    directory: Path,
    *,
    external: Mapping[str, pd.Series] | None = None,
) -> list[str]:
    """Render the study's figures; returns the written file names."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    cycles = result.cycles

    figure, axis = plt.subplots(figsize=(10, 5.5))
    growth = np.cumprod(1.0 + cycles["spx_total_return"].to_numpy())
    axis.plot(cycles.index, growth, label="S&P 500 total return", linewidth=1.6)
    for name in STRATEGIES:
        series = np.cumprod(1.0 + cycles[f"overlay_return_{name}"].to_numpy())
        axis.plot(cycles.index, series, label=name.replace("_", " "), linewidth=1.4)
    if external:
        for label, series in external.items():
            aligned = series.reindex(cycles.index).ffill()
            normalized = aligned / aligned.iloc[0]
            axis.plot(
                cycles.index, normalized, label=label, linestyle="--", linewidth=1.2
            )
    axis.set_yscale("log")
    axis.set_ylabel("growth of one unit (log scale)")
    axis.set_title("Overlay book: cumulative growth, monthly roll, net of costs")
    axis.legend(fontsize=8)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(directory / "growth.png", dpi=140)
    plt.close(figure)
    written.append("growth.png")

    figure, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    axes[0].plot(
        panel.index,
        panel["model_robust_ruin"],
        label="model robust ruin",
        linewidth=1.0,
    )
    axes[0].plot(
        panel.index, panel["market_ruin"], label="market implied ruin", linewidth=1.0
    )
    axes[0].set_ylabel("probability")
    axes[0].set_title("Enforced ruin probability: model versus option-implied")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)
    axes[1].fill_between(panel.index, panel["gap"], 0.0, alpha=0.55, label="gap")
    axes[1].plot(
        panel.index,
        panel["gap_enforcement"],
        color="black",
        linewidth=0.8,
        label="enforcement-only gap",
    )
    axes[1].axhline(0.0, color="grey", linewidth=0.8)
    axes[1].set_ylabel("model minus market")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(directory / "gap.png", dpi=140)
    plt.close(figure)
    written.append("gap.png")

    if kill.calibration:
        figure, axes = plt.subplots(
            1, 2, figsize=(11, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]}
        )
        axis = axes[0]
        axis.plot(
            [0, 1], [0, 1], color="grey", linestyle=":", label="perfect calibration"
        )
        for name, item in kill.calibration.items():
            if not item.bins:
                continue
            forecast = [entry[0] for entry in item.bins]
            observed = [entry[1] for entry in item.bins]
            counts = np.asarray([entry[2] for entry in item.bins], dtype=float)
            line = axis.plot(forecast, observed, linewidth=1.2, label=name)[0]
            # Marker area tracks the number of observations in the bin, because
            # forced liquidation is rare and the high-probability bins are thin
            # enough that an unweighted plot overstates what they establish.
            axis.scatter(
                forecast,
                observed,
                s=18.0 + 220.0 * counts / counts.max(),
                color=line.get_color(),
                alpha=0.65,
                edgecolors="none",
            )
        axis.set_xlabel("forecast probability")
        axis.set_ylabel("realized frequency")
        axis.set_title("K8 reliability (marker area = bin count)")
        axis.legend(fontsize=8)
        axis.grid(alpha=0.25)

        counts_axis = axes[1]
        for name, item in kill.calibration.items():
            if not item.bins:
                continue
            counts_axis.plot(
                [entry[0] for entry in item.bins],
                [entry[2] for entry in item.bins],
                marker="o",
                linewidth=1.2,
                label=name,
            )
        counts_axis.set_yscale("log")
        counts_axis.set_xlabel("forecast probability")
        counts_axis.set_ylabel("observations in bin (log scale)")
        counts_axis.set_title("Where the forecasts actually live")
        counts_axis.legend(fontsize=8)
        counts_axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(directory / "calibration.png", dpi=140)
        plt.close(figure)
        written.append("calibration.png")

    figure, axis = plt.subplots(figsize=(10, 4.5))
    for name in STRATEGIES:
        series = np.cumprod(1.0 + cycles[f"overlay_return_{name}"].to_numpy())
        peak = np.maximum.accumulate(series)
        axis.plot(
            cycles.index,
            series / peak - 1.0,
            linewidth=1.2,
            label=name.replace("_", " "),
        )
    benchmark = np.cumprod(1.0 + cycles["spx_total_return"].to_numpy())
    axis.plot(
        cycles.index,
        benchmark / np.maximum.accumulate(benchmark) - 1.0,
        color="black",
        linewidth=1.0,
        label="S&P 500 total return",
    )
    axis.set_ylabel("drawdown")
    axis.set_title("Drawdown of the overlay book")
    axis.legend(fontsize=8)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(directory / "drawdown.png", dpi=140)
    plt.close(figure)
    written.append("drawdown.png")
    return written


def render_report(
    *,
    summary: pd.DataFrame,
    kill: KillTestReport,
    verdict: Verdict,
    repackaging: RepackagingReport,
    multiplicity: MultiplicityReport,
    subperiods: pd.DataFrame,
    yearly: pd.DataFrame,
    orthogonal_summary: pd.DataFrame | None,
    lookahead: Sequence[object],
    provenance: Mapping[str, object],
    figures: Sequence[str],
    validation: Mapping[str, float],
    levered: Mapping[str, object],
    risk_management: pd.DataFrame,
) -> str:
    """Assemble the full ``ALPHA_RESULTS.md`` document."""

    lines: list[str] = []
    add = lines.append

    add("# Alpha Results: Enforced-Wealth Convexity for a Constrained Retail Account")
    add("")
    add(f"**Verdict — {verdict.headline}**")
    add("")
    add(
        "The gate outcomes recorded here are carried into "
        "`docs/KILL_GATE_LEDGER.md` as K7, K8, and K11, and their interpretation "
        "is in `paper/main.pdf`."
    )
    add("")
    add("This document is generated by `run_alpha_backtest.py`. Every number below")
    add("comes from the run whose provenance hashes appear in the last section.")
    add("")

    add("## 1. Pre-registered success criteria")
    add("")
    add("| Condition | Met | Evidence |")
    add("|---|---|---|")
    for name, met, detail in verdict.conditions:
        add(f"| {name} | {'yes' if met else 'NO'} | {detail} |")
    add("")

    add("## 2. Headline performance (overlay book, net of costs)")
    add("")
    add(_frame_to_markdown(summary))
    add("")
    add(
        "`spx_buy_and_hold` is the S&P 500 total-return index. The three overlay "
        "rules differ only in how much of the same option they own; option prices, "
        "the cost model, the roll calendar, and the base position are identical."
    )
    add("")

    add("## 3. Option-pricing validation")
    add("")
    add(
        "The pricing layer is checked against the CBOE PPUT index, a published, "
        "tradeable strategy that buys the same 5% out-of-the-money monthly put."
    )
    add("")
    add("| Check | Value |")
    add("|---|---|")
    for key, value in validation.items():
        add(f"| {key.replace('_', ' ')} | {value:.4f} |")
    add("")

    add("## 4. Kill gate K7 — does model ruin add anything?")
    add("")
    add(
        "The restricted model already contains log VIX, the VIX term slope, the "
        "CBOE SKEW index, trailing realized volatility, and the passive distance "
        "to the maintenance boundary. A candidate passes only if it clears all "
        "three bars: an in-sample HAC Wald rejection, a positive out-of-sample "
        "R-squared against that restricted model, and a Clark-West rejection."
    )
    add("")
    add(_frame_to_markdown(gates_to_frame(kill).set_index("target")))
    add("")

    add("## 5. Kill gate K8 — is the probability calibratable?")
    add("")
    add(_frame_to_markdown(calibration_to_frame(kill).set_index("forecast")))
    add("")
    for note in kill.notes:
        add(f"- {note}")
    if kill.notes:
        add("")

    add("## 6. Adversarial review")
    add("")
    add("### 6.1 Is the signal a repackaged volatility signal?")
    add("")
    add(
        f"Regressing the gap on the volatility complex explains "
        f"R-squared = {repackaging.explained_r_squared:.4f}; the residual retains "
        f"{repackaging.residual_share:.1%} of the gap's standard deviation."
    )
    add("")
    add("| Feature | Correlation with gap | HAC t |")
    add("|---|---|---|")
    for name, correlation in repackaging.correlations.items():
        add(
            f"| {name} | {correlation:+.4f} | "
            f"{repackaging.hac_t_statistics[name]:+.2f} |"
        )
    add("")
    if orthogonal_summary is not None:
        add("### 6.1a Secondary and post-hoc signal variants")
        add("")
        add(
            "`orthogonalized_gap` trades the residual of the gap after the "
            "volatility complex is projected out using only prior data. "
            "`gap_passive_posthoc` is the like-for-like divergence — the model's "
            "*passive* ruin probability minus the market's, both for the same "
            "undefended event — which the pre-registered headline gap does not "
            "compute, because it subtracts an actively defended model probability "
            "from a passive market one. `gap_sign_reversed_posthoc` exists to "
            "distinguish a signal with no information from one with information "
            "pointed the wrong way."
        )
        add("")
        add(
            "**These rows are diagnostics.** They were specified after the first "
            "results were seen and are excluded from the verdict in section 1."
        )
        add("")
        add(_frame_to_markdown(orthogonal_summary))
        add("")

    add("### 6.2 Look-ahead audit")
    add("")
    add(
        "Selected panel rows were recomputed from a data set physically truncated "
        "at their own timestamp. Any use of later information would change the value."
    )
    add("")
    add("| Date | Max absolute difference | Columns checked | Worst column |")
    add("|---|---|---|---|")
    for finding in lookahead:
        add(
            f"| {finding.date.date()} | {finding.max_absolute_difference:.3e} | "
            f"{finding.columns_checked} | {finding.worst_column} |"
        )
    add("")

    add("### 6.2a Survivorship and restatement")
    add("")
    add(
        "Every input is a published index level: the S&P 500 and its total-return "
        "series, VIX, VIX3M, the CBOE SKEW index, PPUT, and the three-month "
        "Treasury bill. None is a cross-section of securities, so there is no "
        "surviving-constituent filter to get wrong, and none of these series is "
        "restated after publication, so a value read today is the value that was "
        "printed on the day. The index constituents themselves change over time, "
        "but that is a property of the traded instrument a retail account would "
        "actually hold, not a bias introduced by this study."
    )
    add("")
    add(
        "The one place survivorship could still enter is the option chain, and it "
        "does not: no chain is used. Option prices are computed from the same "
        "contemporaneous VIX and SKEW prints, and the resulting hedge is "
        "validated against the PPUT index, which is itself a live, published, "
        "continuously calculated strategy rather than a reconstruction."
    )
    add("")

    add("### 6.3 Data snooping")
    add("")
    add(
        f"The study evaluated {multiplicity.trials} configurations. The deflated "
        f"Sharpe ratio gives probability {multiplicity.deflated_probability:.4f} "
        "that the observed Sharpe exceeds the best a skill-free search of that "
        "size would be expected to produce."
    )
    add("")
    add("| Comparison | Sharpe difference | 95% bootstrap interval | one-sided p |")
    add("|---|---|---|---|")
    for name, (difference, lower, upper, p_value) in multiplicity.comparisons.items():
        add(
            f"| vs {name} | {difference:+.3f} | [{lower:+.3f}, {upper:+.3f}] | {p_value:.3f} |"
        )
    add("")

    add("### 6.4 Stress windows")
    add("")
    add(_frame_to_markdown(subperiods))
    add("")
    add("### 6.5 Year by year")
    add("")
    add(_frame_to_markdown(yearly))
    add("")

    add("## 7. Risk-management value, independent of the alpha verdict")
    add("")
    add(
        "A convexity overlay is bought for what it removes, not only for what it "
        "returns. This table prices the protection in those units. Negative "
        "`drawdown_removed_vs_spx` means the rule made the worst drawdown "
        "shallower; `drawdown_removed_per_point_given_up` is how much drawdown "
        "each point of compound return purchased."
    )
    add("")
    add(_frame_to_markdown(risk_management))
    add("")

    add("## 8. Levered book — the account the engine actually models")
    add("")
    add("| Quantity | " + " | ".join(STRATEGIES) + " |")
    add("|---|" + "|".join(["---"] * len(STRATEGIES)) + "|")
    for key, values in levered.items():
        rendered = " | ".join(
            f"{values[name]:.4f}"
            if isinstance(values[name], float)
            else str(values[name])
            for name in STRATEGIES
        )
        add(f"| {key.replace('_', ' ')} | {rendered} |")
    add("")

    add("## 9. Figures")
    add("")
    for name in figures:
        add(f"![{name}]({FIGURE_DIRECTORY}/{name})")
        add("")

    add("## 10. Provenance")
    add("")
    add("| Key | Value |")
    add("|---|---|")
    for key, value in provenance.items():
        add(f"| {key} | `{value}` |")
    add("")
    return "\n".join(lines) + "\n"
