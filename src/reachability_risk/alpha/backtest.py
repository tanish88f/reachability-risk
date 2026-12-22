"""Walk-forward backtest of the three convexity strategies.

Two books are simulated on the same signals:

* an **overlay book** that holds the S&P 500 total-return index and buys listed
  index puts.  This is the book a retail trader can actually run, and it is
  directly comparable to the published CBOE PPUT index.
* a **levered book** that holds three times its equity in index exposure on
  broker margin.  This is the book whose survival the engine actually models,
  so it is where a forced-liquidation claim can be tested at all.

Three rules are compared on identical signals, identical option prices, and an
identical cost model, so nothing but the sizing rule differs:

1. ``static_convexity`` -- always own the hedge;
2. ``passive_distance`` -- size by how many horizon standard deviations of
   cushion separate the account from its maintenance boundary, with no dynamic
   program and no option-implied input.  This is the kill-gate K7 adversary and
   it is deliberately given the same volatility-responsive maintenance rate and
   the same standardization the engine gets;
3. ``enforced_gap`` -- size by the standardized model-minus-market ruin gap.

Every decision uses the last signal published *strictly before* the roll, so no
rule can act on information from the bar it trades.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Deque, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .calendar import monthly_expiries
from .config import TRADING_DAYS_PER_YEAR, AlphaConfig
from .data import DataBundle
from .execution import ExecutionConfig, price_put, put_intrinsic
from .signal import SignalDecision, SignalGenerator


@dataclass(slots=True)
class CausalStandardizer:
    """Trailing mean/standard-deviation standardizer with no forward leakage."""

    window: int
    min_periods: int
    _history: Deque[float] = field(default_factory=deque)

    def __post_init__(self) -> None:
        self._history = deque(maxlen=int(self.window))

    def score(self, value: float) -> float:
        if len(self._history) < self.min_periods or not np.isfinite(value):
            return float("nan")
        array = np.fromiter(self._history, dtype=np.float64)
        deviation = float(array.std(ddof=1))
        if deviation <= 0.0:
            return 0.0
        return float((value - float(array.mean())) / deviation)

    def observe(self, value: float) -> None:
        if np.isfinite(value):
            self._history.append(float(value))


def hedge_fraction_from_score(score: float, config: AlphaConfig) -> float:
    """Shared sizing map, so every rule is judged on the same scale."""

    base = config.base_hedge_notional_fraction
    if not np.isfinite(score):
        return base
    if score >= config.buy_threshold:
        return float(
            min(
                base * (1.0 + (score - config.buy_threshold)),
                config.max_hedge_notional_fraction,
            )
        )
    if score <= config.sell_threshold:
        return 0.0
    return float(base)


@dataclass(slots=True)
class CausalRanker:
    """Trailing percentile standardizer, robust to a changing scale.

    The ruin-probability gap is near-degenerate in calm markets and enormous in
    a crisis, so a trailing z-score of it reports readings past thirty standard
    deviations and the thresholds stop meaning anything.  Ranking the current
    value inside its own trailing window and mapping the percentile through the
    normal quantile keeps the output on the same scale as a z-score without
    inheriting that pathology.

    This is a *post-hoc* alternative to the pre-registered standardizer.  It is
    reported as a diagnostic and does not feed the headline verdict.
    """

    window: int
    min_periods: int
    _history: Deque[float] = field(default_factory=deque)

    def __post_init__(self) -> None:
        self._history = deque(maxlen=int(self.window))

    def score(self, value: float) -> float:
        if len(self._history) < self.min_periods or not np.isfinite(value):
            return float("nan")
        array = np.fromiter(self._history, dtype=np.float64)
        below = float(np.mean(array < value))
        equal = float(np.mean(array == value))
        percentile = min(max(below + 0.5 * equal, 1e-6), 1.0 - 1e-6)
        return float(stats.norm.ppf(percentile))

    def observe(self, value: float) -> None:
        if np.isfinite(value):
            self._history.append(float(value))


STRATEGIES: tuple[str, ...] = (
    "static_convexity",
    "passive_distance",
    "enforced_gap",
)


@dataclass(frozen=True, slots=True)
class BacktestResult:
    """Cycle-level and daily output of one full walk-forward run."""

    cycles: pd.DataFrame
    levered_daily: pd.DataFrame
    decisions: pd.DataFrame

    def strategy_returns(self) -> pd.DataFrame:
        columns = [f"overlay_return_{name}" for name in STRATEGIES]
        frame = self.cycles[columns].copy()
        frame.columns = list(STRATEGIES)
        frame["spx"] = self.cycles["spx_total_return"]
        return frame


def _mark_put(
    *,
    row: pd.Series,
    strike: float,
    expiry: pd.Timestamp,
    date: pd.Timestamp,
    execution: ExecutionConfig,
) -> float:
    """Mark-to-market value of one index put, in index points."""

    spot = float(row["spx"])
    remaining = (expiry - date).days
    if remaining <= 0:
        return put_intrinsic(strike, spot)
    quote = price_put(
        spot=spot,
        moneyness=strike / spot,
        tenor_calendar_days=float(remaining),
        vix=float(row["vix"]),
        skew_index=float(row["skew_index_daily"]),
        risk_free_rate=float(row["risk_free"]),
        dividend_yield=float(row["dividend_yield"]),
        execution=execution,
    )
    return quote.mid


def run_backtest(
    bundle: DataBundle,
    panel: pd.DataFrame,
    config: AlphaConfig,
    *,
    on_decision: Callable[[pd.Timestamp, Mapping[str, object]], None] | None = None,
) -> BacktestResult:
    """Run the walk-forward comparison over the configured sample."""

    frame = bundle.frame
    execution = ExecutionConfig.from_alpha_config(config)
    sessions = pd.DatetimeIndex(frame.index)
    start = pd.Timestamp(config.start_date)
    end = pd.Timestamp(config.end_date)
    expiries = monthly_expiries(sessions)
    expiries = expiries[(expiries >= start) & (expiries <= end)]
    if len(expiries) < 3:
        raise ValueError("the configured sample contains too few expiries")

    panel = panel.sort_index()
    gap_scaler = CausalStandardizer(config.signal_window, config.signal_min_periods)
    distance_scaler = CausalStandardizer(
        config.signal_window, config.signal_min_periods
    )
    generator = SignalGenerator(config)

    # Walk the weekly panel forward once, recording the standardized scores that
    # were available at each date.  Observation happens strictly after scoring.
    scores: dict[pd.Timestamp, dict[str, object]] = {}
    for date, row in panel.iterrows():
        gap = float(row["gap"])
        distance = -float(row["passive_distance"])
        decision: SignalDecision = generator.evaluate(
            model_ruin=float(row["model_robust_ruin"]),
            market_ruin=float(row["market_ruin"]),
        )
        scores[date] = {
            "gap_score": gap_scaler.score(gap),
            "distance_score": distance_scaler.score(distance),
            "decision": decision,
        }
        gap_scaler.observe(gap)
        distance_scaler.observe(distance)
        generator.observe(gap)

    panel_dates = pd.DatetimeIndex(panel.index)
    total_return = frame["sp500tr"] if "sp500tr" in frame else frame["spx"]

    levered_rows: list[dict[str, object]] = []
    cycle_rows: list[dict[str, object]] = []
    decision_rows: list[dict[str, object]] = []

    overlay_nav = {name: 1.0 for name in STRATEGIES}
    levered_nav = {name: 1.0 for name in STRATEGIES}
    levered_breaches = {name: 0 for name in STRATEGIES}

    daily = frame.loc[expiries[0] : expiries[-1]].copy()
    daily["skew_index_daily"] = daily["skew"]
    prices = daily["spx"].to_numpy(dtype=np.float64)
    price_return = pd.Series(
        np.concatenate(([0.0], prices[1:] / prices[:-1] - 1.0)), index=daily.index
    )
    realized_vol = (
        np.log(frame["spx"]).diff().rolling(21).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    ).reindex(daily.index)

    for cycle_index, (open_date, close_date) in enumerate(
        zip(expiries[:-1], expiries[1:])
    ):
        prior = panel_dates[panel_dates < open_date]
        if not len(prior):
            continue
        signal_date = prior[-1]
        info = scores[signal_date]
        panel_row = panel.loc[signal_date]

        tenor_days = float((close_date - open_date).days)
        open_row = frame.loc[open_date]
        spot = float(open_row["spx"])
        quote = price_put(
            spot=spot,
            moneyness=config.option_moneyness,
            tenor_calendar_days=tenor_days,
            vix=float(open_row["vix"]),
            skew_index=float(open_row["skew"]),
            risk_free_rate=float(open_row["risk_free"]),
            dividend_yield=float(open_row["dividend_yield"]),
            execution=execution,
        )
        settle_spot = float(frame.loc[close_date, "spx"])
        payoff = put_intrinsic(quote.strike, settle_spot)
        premium_fraction = quote.buy / spot
        payoff_fraction = payoff / spot
        cash_rate = float(open_row["risk_free"])
        carry = 1.0 + cash_rate * tenor_days / 365.25
        market_return = float(
            total_return.loc[close_date] / total_return.loc[open_date] - 1.0
        )

        sizing = {
            "static_convexity": config.base_hedge_notional_fraction,
            "passive_distance": hedge_fraction_from_score(
                float(info["distance_score"]), config
            ),
            "enforced_gap": hedge_fraction_from_score(float(info["gap_score"]), config),
        }

        cycle: dict[str, object] = {
            "open_date": open_date,
            "close_date": close_date,
            "tenor_days": tenor_days,
            "spot": spot,
            "strike": quote.strike,
            "settle_spot": settle_spot,
            "premium_fraction": premium_fraction,
            "payoff_fraction": payoff_fraction,
            "spx_total_return": market_return,
            "spx_price_return": settle_spot / spot - 1.0,
            "signal_date": signal_date,
            "gap_score": float(info["gap_score"]),
            "distance_score": float(info["distance_score"]),
            "risk_free_at_open": cash_rate,
            "vix_at_open": float(open_row["vix"]),
            "skew_at_open": float(open_row["skew"]),
            "model_robust_ruin": float(panel_row["model_robust_ruin"]),
            "market_ruin": float(panel_row["market_ruin"]),
            "gap": float(panel_row["gap"]),
        }
        for name in STRATEGIES:
            notional = sizing[name]
            overlay_pnl = notional * (payoff_fraction - premium_fraction * carry)
            overlay_return = market_return + overlay_pnl
            overlay_nav[name] *= 1.0 + overlay_return
            cycle[f"hedge_notional_{name}"] = notional
            cycle[f"overlay_pnl_{name}"] = overlay_pnl
            cycle[f"overlay_return_{name}"] = overlay_return
            cycle[f"overlay_nav_{name}"] = overlay_nav[name]
        cycle_rows.append(cycle)

        decision_record = {
            "signal_date": signal_date,
            "open_date": open_date,
            "decision": info["decision"].decision,
            "gap_z": float(info["gap_score"]),
            "distance_z": float(info["distance_score"]),
            **{f"hedge_{name}": sizing[name] for name in STRATEGIES},
        }
        decision_rows.append(decision_record)
        if on_decision is not None:
            on_decision(
                open_date,
                {
                    "signal_date": signal_date,
                    "panel_row": panel_row,
                    "decision": info["decision"],
                    "sizing": sizing,
                    "quote": quote,
                    "premium_fraction": premium_fraction,
                    "cycle_index": cycle_index,
                },
            )

        window = daily.loc[open_date:close_date]
        # The strike and the expiry are the same for all three rules, so the put
        # is marked once per session rather than once per session per strategy.
        marks = {
            date: _mark_put(
                row=daily.loc[date],
                strike=quote.strike,
                expiry=close_date,
                date=date,
                execution=execution,
            )
            for date in window.index[1:]
        }
        for name in STRATEGIES:
            notional = sizing[name]
            units = notional * levered_nav[name] / spot
            equity = levered_nav[name] - quote.buy * units
            # The account targets constant leverage and rebalances at each roll,
            # so a forced liquidation inside a cycle does not permanently
            # de-risk it.  That is the behaviour of a retail trader who keeps a
            # leverage target, and it is the conservative assumption here.
            exposure = config.portfolio.target_leverage * levered_nav[name]
            wiped = False
            for date in window.index[1:]:
                step = float(price_return.loc[date])
                exposure *= 1.0 + step
                equity += exposure / (1.0 + step) * step
                debt = max(exposure - equity, 0.0)
                equity -= (
                    (cash_rate + config.portfolio.financing_spread)
                    * debt
                    / TRADING_DAYS_PER_YEAR
                )
                mark = units * marks[date]
                volatility = float(realized_vol.loc[date])
                if not np.isfinite(volatility) or volatility <= 0.0:
                    volatility = config.portfolio.maintenance_reference_vol
                maintenance = config.portfolio.maintenance_rate(volatility)
                account_equity = equity + mark
                if account_equity <= 0.0:
                    # Equity gone through zero: the position is closed at any
                    # price and the account stops trading for the cycle.
                    wiped = True
                    exposure = 0.0
                    equity = min(equity, 0.0)
                elif exposure > 0.0 and account_equity < maintenance * exposure:
                    levered_breaches[name] += 1
                    target = min(account_equity / maintenance, exposure)
                    sold = exposure - target
                    equity -= sold * (config.portfolio.delever_cost_rate + 0.0020)
                    exposure = target
                levered_rows.append(
                    {
                        "date": date,
                        "strategy": name,
                        "equity": equity + mark,
                        "exposure": exposure,
                        "maintenance": maintenance,
                        "put_mark": mark,
                        "breaches": levered_breaches[name],
                    }
                )
                if wiped:
                    break
            equity += units * payoff
            levered_nav[name] = max(equity, 1e-9)

    cycles = pd.DataFrame(cycle_rows).set_index("close_date").sort_index()
    levered = pd.DataFrame(levered_rows)
    if not levered.empty:
        levered = levered.pivot_table(
            index="date", columns="strategy", values=["equity", "exposure", "breaches"]
        )
    decisions = pd.DataFrame(decision_rows).set_index("signal_date").sort_index()
    return BacktestResult(cycles=cycles, levered_daily=levered, decisions=decisions)


def annualization_factor(cycles: pd.DataFrame) -> float:
    """Cycles per year implied by the realized roll calendar."""

    span_days = (cycles.index[-1] - cycles.index[0]).days
    if span_days <= 0:
        return 12.0
    return float(len(cycles) * 365.25 / span_days)


def max_drawdown(navs: Sequence[float]) -> float:
    array = np.asarray(navs, dtype=np.float64)
    if array.size == 0:
        return 0.0
    peak = np.maximum.accumulate(array)
    return float(np.min(array / peak) - 1.0)


def newey_west_alpha(
    strategy: np.ndarray, benchmark: np.ndarray, *, lags: int = 3
) -> tuple[float, float, float]:
    """OLS alpha/beta of a strategy on a benchmark with HAC standard errors."""

    design = np.column_stack([np.ones_like(benchmark), benchmark])
    coefficients, *_ = np.linalg.lstsq(design, strategy, rcond=None)
    residual = strategy - design @ coefficients
    n, k = design.shape
    bread = np.linalg.inv(design.T @ design)
    meat = (design * residual[:, None]).T @ (design * residual[:, None])
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)
        left = (design[lag:] * residual[lag:, None]).T @ (
            design[:-lag] * residual[:-lag, None]
        )
        meat += weight * (left + left.T)
    covariance = bread @ meat @ bread * n / max(n - k, 1)
    standard_error = float(np.sqrt(max(covariance[0, 0], 0.0)))
    alpha = float(coefficients[0])
    # Regressing a series on itself leaves residuals at rounding scale, which
    # produces an enormous and entirely meaningless t statistic.  Treat a fit
    # with no material residual as undefined rather than as infinitely
    # significant.
    scale = float(np.std(strategy, ddof=1))
    degenerate = float(np.std(residual, ddof=1)) <= 1e-9 * max(scale, 1e-12)
    if degenerate or standard_error <= 0.0:
        return alpha, float(coefficients[1]), float("nan")
    return alpha, float(coefficients[1]), alpha / standard_error


def summarize(result: BacktestResult, config: AlphaConfig) -> pd.DataFrame:
    """Sharpe, drawdown, alpha, turnover, and hit rate for every strategy.

    Sharpe is computed on returns in excess of the realized Treasury-bill rate
    over each cycle, so a strategy is never credited for holding cash during a
    high-rate decade.  Alpha is the intercept of a cycle-frequency regression on
    the S&P 500 total return with Newey-West standard errors, which is the
    minimum correction for the serial dependence a monthly option roll induces.
    """

    cycles = result.cycles
    periods = annualization_factor(cycles)
    benchmark = cycles["spx_total_return"].to_numpy()
    tenor_years = cycles["tenor_days"].to_numpy() / 365.25
    cash_return = cycles["risk_free_at_open"].to_numpy() * tenor_years
    unit_pnl = (
        cycles["payoff_fraction"].to_numpy() - cycles["premium_fraction"].to_numpy()
    )
    baseline_notional = cycles["hedge_notional_static_convexity"].to_numpy()

    records: list[dict[str, object]] = []
    for name in ("spx_buy_and_hold", *STRATEGIES):
        is_benchmark = name == "spx_buy_and_hold"
        if is_benchmark:
            returns = benchmark
            notional = np.zeros_like(benchmark)
        else:
            returns = cycles[f"overlay_return_{name}"].to_numpy()
            notional = cycles[f"hedge_notional_{name}"].to_numpy()
        excess = returns - cash_return
        nav = np.cumprod(1.0 + returns)
        deviation = float(np.std(excess, ddof=1))
        sharpe = (
            float(np.mean(excess) / deviation * np.sqrt(periods))
            if deviation > 0.0
            else float("nan")
        )
        alpha, beta, t_statistic = newey_west_alpha(excess, benchmark - cash_return)
        # The hit rate scores deviations from always owning the hedge, so it is
        # undefined for the unhedged benchmark and for the static rule, neither
        # of which ever deviates by choice.
        tilt = np.zeros_like(notional) if is_benchmark else notional - baseline_notional
        active = np.abs(tilt) > 1e-12
        hit_rate = (
            float(np.mean((np.sign(tilt[active]) * unit_pnl[active]) > 0.0))
            if bool(active.any())
            else float("nan")
        )
        records.append(
            {
                "strategy": name,
                "cagr": float(nav[-1] ** (periods / len(returns)) - 1.0),
                "volatility": float(np.std(returns, ddof=1) * np.sqrt(periods)),
                "sharpe": sharpe,
                "max_drawdown": max_drawdown(nav),
                "alpha_annual": float(alpha * periods),
                "alpha_t_stat": float(t_statistic),
                "beta_vs_spx": float(beta),
                "turnover_annual": float(
                    np.mean(notional * cycles["premium_fraction"].to_numpy()) * periods
                ),
                "active_cycles": int(active.sum()),
                "hit_rate": hit_rate,
                "final_nav": float(nav[-1]),
            }
        )
    summary = pd.DataFrame(records).set_index("strategy")
    summary.attrs["periods_per_year"] = periods
    summary.attrs["config_hash"] = config.specification_hash()
    return summary


def write_backtest_outputs(result: BacktestResult, directory: Path) -> None:
    """Persist the cycle table and decision log for external inspection."""

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    result.cycles.to_csv(directory / "alpha_cycles.csv")
    result.decisions.to_csv(directory / "alpha_decisions.csv")
    if not result.levered_daily.empty:
        result.levered_daily.to_csv(directory / "alpha_levered_daily.csv")
