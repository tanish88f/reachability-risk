"""Construction of the causal signal panel.

One row per signal date.  Every column is computable from information published
on or before that date; the only forward-looking columns are explicitly named
``forward_*`` and exist solely as regression targets, never as inputs.

The panel is the expensive artifact of the study, so it is cached with a
provenance digest covering both the data manifest and the pre-registered
configuration.  A cached panel is reused only when both match.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from .calendar import monthly_expiries, weekly_sessions
from .config import TRADING_DAYS_PER_YEAR, AlphaConfig, config_hash
from .data import DataBundle
from .engine import (
    EnforcedWealthEngine,
    EngineOutput,
    cushion_from_leverage,
    estimate_regime_model,
)
from .market_implied import (
    calibrate_nig,
    simulate_market_implied_ruin,
    skewness_from_skew_index,
)


PANEL_SCHEMA_VERSION = "alpha-panel/1.0.0"


def _atomic_write_text(path: Path, text: str) -> None:
    """Write via a temporary file and rename.

    Two resumed sweeps can be alive at once -- a long build that the shell
    terminated may still be running when the next attempt starts -- and a plain
    write lets their output interleave into an unparseable file.  A rename is
    atomic, so the worst case becomes one process's complete output overwriting
    another's rather than a corrupted mixture of both.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


@dataclass(frozen=True, slots=True)
class PanelArtifact:
    """A signal panel together with the provenance that produced it."""

    frame: pd.DataFrame
    provenance: dict[str, object]

    def save(self, path: Path) -> None:
        path = Path(path)
        _atomic_write_text(path, self.frame.to_csv(index=True))
        _atomic_write_text(
            path.with_suffix(".provenance.json"),
            json.dumps(self.provenance, indent=2, sort_keys=True) + "\n",
        )

    @classmethod
    def load(cls, path: Path) -> "PanelArtifact":
        path = Path(path)
        frame = pd.read_csv(path, index_col=0, parse_dates=True)
        provenance = json.loads(
            path.with_suffix(".provenance.json").read_text(encoding="utf-8")
        )
        return cls(frame=frame, provenance=provenance)


def _passive_distance(
    cushion: float, maintenance: float, annual_volatility: float, horizon_years: float
) -> float:
    """Cushion headroom expressed in horizon standard deviations.

    This is the strongest purely passive boundary statistic available without
    any dynamic program: it uses the same account, the same volatility-scaled
    maintenance requirement, and the same horizon as the engine, and differs
    only by not optimizing a defence.  Kill gate K7 is a comparison against
    exactly this number.
    """

    scale = annual_volatility * np.sqrt(horizon_years)
    if not scale > 0.0:
        return float("inf")
    return float((cushion - maintenance) / scale)


_WORKER: dict[str, Any] = {}


def _initialize_worker(
    payload: dict[str, Any],
) -> None:  # pragma: no cover - subprocess entry point
    """Rebuild the read-only worker state once per process."""

    config: AlphaConfig = payload["config"]
    _WORKER.clear()
    _WORKER.update(payload)
    _WORKER["engine"] = EnforcedWealthEngine(config)


def _compute_row(index: int) -> dict[str, object] | None:
    """Solve one decision date.  Reads only worker-global, read-only state."""

    config: AlphaConfig = _WORKER["config"]
    engine: EnforcedWealthEngine = _WORKER["engine"]
    log_price: np.ndarray = _WORKER["log_price"]
    returns: np.ndarray = _WORKER["returns"]
    columns: dict[str, np.ndarray] = _WORKER["columns"]
    dates: pd.DatetimeIndex = _WORKER["dates"]
    expiries: set = _WORKER["expiries"]

    horizon = int(config.horizon_trading_days)
    horizon_years = horizon / TRADING_DAYS_PER_YEAR
    initial_cushion = cushion_from_leverage(config.portfolio.target_leverage)

    window = returns[max(0, index - config.estimation_window + 1) : index + 1]
    history = window[np.isfinite(window)]
    if history.size < config.min_history // 2:
        return None

    vix = float(columns["vix"][index])
    skew_index = float(columns["skew"][index])
    if not (np.isfinite(vix) and vix > 0.0 and np.isfinite(skew_index)):
        return None
    risk_free = float(columns["risk_free"][index])
    if not np.isfinite(risk_free):
        risk_free = 0.0
    dividend = float(columns["dividend_yield"][index])
    if not np.isfinite(dividend):
        dividend = 0.0

    model = estimate_regime_model(
        history,
        n_regimes=config.n_regimes,
        n_nodes=config.shock_nodes,
        step_days=engine.step_days[0],
    )
    physical: EngineOutput = engine.solve(
        cushion=initial_cushion,
        model=model,
        risk_free_rate=risk_free,
        with_attribution=True,
    )

    implied_annual_vol = vix / 100.0
    physical_annual_vol = model.annualized_volatility(model.current_regime)
    scale = (
        implied_annual_vol / physical_annual_vol if physical_annual_vol > 0.0 else 1.0
    )
    matched: EngineOutput = engine.solve(
        cushion=initial_cushion,
        model=model,
        risk_free_rate=risk_free,
        volatility_scale=scale,
        with_attribution=False,
    )

    calibration = calibrate_nig(
        total_variance=implied_annual_vol**2 * horizon_years,
        skewness=skewness_from_skew_index(skew_index),
        forward_drift=(risk_free - dividend) * horizon_years,
        horizon_years=horizon_years,
    )
    market = simulate_market_implied_ruin(
        calibration,
        initial_cushion=initial_cushion,
        maintenance_rate=physical.maintenance_rate,
        financing_rate=risk_free + config.portfolio.financing_spread,
        monitoring_points=config.decision_steps,
        horizon_trading_days=horizon,
        n_paths=config.market_paths,
        seed=config.market_seed + index,
    )

    forward_slice = log_price[index : index + horizon + 1]
    if forward_slice.size == horizon + 1:
        relative = np.exp(forward_slice - forward_slice[0])
        forward_min = float(relative.min() - 1.0)
        forward_return = float(relative[-1] - 1.0)
    else:
        forward_min = float("nan")
        forward_return = float("nan")

    vix3m = float(columns["vix3m"][index]) if "vix3m" in columns else float("nan")
    term_slope = (
        float(vix3m / vix) if np.isfinite(vix3m) and vix > 0.0 else float("nan")
    )
    breach_threshold = (physical.maintenance_rate - initial_cushion) / (
        1.0 - physical.maintenance_rate
    )

    return {
        "date": dates[index],
        "spx": float(columns["spx"][index]),
        "vix": vix,
        "vix3m": vix3m,
        "term_slope": term_slope,
        "skew_index": skew_index,
        "risk_free": risk_free,
        "dividend_yield": dividend,
        "realized_vol_21": float(columns["realized_vol_21"][index]),
        "realized_vol_63": float(columns["realized_vol_63"][index]),
        "regime": int(model.current_regime),
        "regime_vol": physical_annual_vol,
        "maintenance_rate": physical.maintenance_rate,
        "cushion": initial_cushion,
        "passive_distance": _passive_distance(
            initial_cushion,
            physical.maintenance_rate,
            physical_annual_vol,
            horizon_years,
        ),
        "implied_distance": _passive_distance(
            initial_cushion,
            physical.maintenance_rate,
            implied_annual_vol,
            horizon_years,
        ),
        "model_passive_ruin": physical.passive_ruin,
        "model_nominal_ruin": physical.nominal_ruin,
        "model_robust_ruin": physical.robust_ruin,
        "model_matched_robust_ruin": matched.robust_ruin,
        "model_matched_passive_ruin": matched.passive_ruin,
        "recommended_retention": physical.recommended_retention,
        "attrib_margin_escalation": physical.attribution.get(
            "margin_escalation", float("nan")
        ),
        "attrib_defense_capacity": physical.attribution.get(
            "defense_capacity", float("nan")
        ),
        "attrib_active_defense": physical.attribution.get(
            "active_defense", float("nan")
        ),
        "attrib_model_ambiguity": physical.attribution.get(
            "model_ambiguity", float("nan")
        ),
        "market_ruin": market.probability,
        "market_ruin_standard_error": market.standard_error,
        "market_ruin_daily_monitored": market.daily_monitored_probability,
        "gap": physical.robust_ruin - market.probability,
        "gap_passive": physical.passive_ruin - market.probability,
        "gap_enforcement": matched.robust_ruin - market.probability,
        "gap_variance_premium": physical.passive_ruin - matched.passive_ruin,
        "is_expiry": bool(dates[index] in expiries),
        "forward_min_return": forward_min,
        "forward_return": forward_return,
        "forward_passive_breach": float(forward_min <= breach_threshold)
        if np.isfinite(forward_min)
        else float("nan"),
        "calibration_warnings": len(calibration.warnings),
    }


def _sweep(
    targets: list[int],
    payload: dict[str, Any],
    *,
    n_workers: int,
    progress: Callable[[str], None] | None,
    checkpoint_dir: Path | None,
    signature: str,
    dates: pd.DatetimeIndex,
) -> list[dict[str, object]]:
    """Run the date sweep, optionally checkpointing one calendar year at a time.

    The full sweep is a twenty-minute computation.  Losing it to a terminated
    shell and starting again is not a reproducibility story anyone can use, so
    completed years are written out and reloaded on the next attempt.  A
    checkpoint is keyed by the joint hash of the configuration and the data
    manifest and is ignored if either changed.
    """

    def run(indices: list[int], label: str) -> list[dict[str, object]]:
        collected: list[dict[str, object]] = []
        total = len(indices)
        if n_workers <= 1 or total < 8:
            _initialize_worker(payload)
            for counter, index in enumerate(indices):
                row = _compute_row(index)
                if row is not None:
                    collected.append(row)
                if progress is not None and counter % 50 == 0:
                    progress(f"panel {label} {counter + 1}/{total}")
        else:
            with ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=_initialize_worker,
                initargs=(payload,),
            ) as pool:
                for counter, row in enumerate(
                    pool.map(_compute_row, indices, chunksize=4)
                ):
                    if row is not None:
                        collected.append(row)
                    if progress is not None and counter % 50 == 0:
                        progress(f"panel {label} {counter + 1}/{total}")
        return collected

    if checkpoint_dir is None:
        return run(targets, "all")

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[int, list[int]] = {}
    for index in targets:
        grouped.setdefault(int(dates[index].year), []).append(index)

    rows: list[dict[str, object]] = []
    for year in sorted(grouped):
        path = checkpoint_dir / f"panel-{year}.csv"
        marker = checkpoint_dir / f"panel-{year}.signature"
        if path.exists() and marker.exists():
            if marker.read_text(encoding="utf-8").strip() == signature:
                cached = pd.read_csv(path, parse_dates=["date"])
                rows.extend(cached.to_dict("records"))
                if progress is not None:
                    progress(
                        f"panel {year} reused from checkpoint ({len(cached)} rows)"
                    )
                continue
        produced = run(grouped[year], str(year))
        _atomic_write_text(path, pd.DataFrame(produced).to_csv(index=False))
        _atomic_write_text(marker, signature + "\n")
        rows.extend(produced)
        if progress is not None:
            progress(f"panel {year} complete ({len(produced)} rows)")
    return rows


def build_signal_panel(
    bundle: DataBundle,
    config: AlphaConfig,
    *,
    progress: Callable[[str], None] | None = None,
    workers: int | None = None,
    checkpoint_dir: Path | None = None,
) -> PanelArtifact:
    """Compute the full causal panel of model and market ruin probabilities.

    Dates are independent by construction -- each one reads a trailing window
    and writes one row -- so the sweep is distributed across processes.  The
    result is bitwise identical to the serial sweep because every random draw is
    seeded from the date's own index rather than from a shared stream.
    """

    frame = bundle.frame
    log_price = np.log(frame["spx"].to_numpy(dtype=np.float64))
    returns = np.diff(log_price, prepend=np.nan)
    sessions = pd.DatetimeIndex(frame.index)
    start = pd.Timestamp(config.start_date)
    end = pd.Timestamp(config.end_date)
    signal_dates = weekly_sessions(sessions)
    signal_dates = signal_dates[(signal_dates >= start) & (signal_dates <= end)]

    series = pd.Series(returns, index=sessions)
    columns = {
        "spx": frame["spx"].to_numpy(dtype=np.float64),
        "vix": frame["vix"].to_numpy(dtype=np.float64),
        "skew": frame["skew"].to_numpy(dtype=np.float64),
        "risk_free": frame["risk_free"].to_numpy(dtype=np.float64),
        "dividend_yield": frame["dividend_yield"].to_numpy(dtype=np.float64),
        "realized_vol_21": (
            series.rolling(21).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
        ).to_numpy(dtype=np.float64),
        "realized_vol_63": (
            series.rolling(63).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
        ).to_numpy(dtype=np.float64),
    }
    if "vix3m" in frame.columns:
        columns["vix3m"] = frame["vix3m"].to_numpy(dtype=np.float64)

    position = {date: index for index, date in enumerate(sessions)}
    targets = [
        position[date] for date in signal_dates if position[date] >= config.min_history
    ]
    payload = {
        "config": config,
        "log_price": log_price,
        "returns": returns,
        "columns": columns,
        "dates": sessions,
        "expiries": set(monthly_expiries(sessions)),
    }

    signature = config_hash(
        {
            "config": config.specification_hash(),
            "manifest": bundle.manifest_hash,
            "schema": PANEL_SCHEMA_VERSION,
        }
    )
    n_workers = workers if workers is not None else max((os.cpu_count() or 2) - 1, 1)
    rows = _sweep(
        targets,
        payload,
        n_workers=n_workers,
        progress=progress,
        checkpoint_dir=Path(checkpoint_dir) if checkpoint_dir is not None else None,
        signature=signature,
        dates=sessions,
    )

    panel = pd.DataFrame(rows).set_index("date").sort_index()
    provenance = {
        "panel_schema_version": PANEL_SCHEMA_VERSION,
        "data_manifest_hash": bundle.manifest_hash,
        "data_manifest": dict(bundle.manifest),
        "config_hash": config.specification_hash(),
        "config": config.as_dict(),
        "row_count": int(len(panel)),
        "panel_digest": config_hash(
            {"values": panel.round(10).to_json(orient="split", date_format="iso")}
        ),
    }
    return PanelArtifact(frame=panel, provenance=provenance)


def load_or_build_panel(
    bundle: DataBundle,
    config: AlphaConfig,
    path: Path,
    *,
    rebuild: bool = False,
    progress: Callable[[str], None] | None = None,
    workers: int | None = None,
    checkpoint_dir: Path | None = None,
) -> PanelArtifact:
    """Reuse a cached panel when its provenance matches, otherwise rebuild."""

    path = Path(path)
    if not rebuild and path.exists() and path.with_suffix(".provenance.json").exists():
        artifact = PanelArtifact.load(path)
        matches = (
            artifact.provenance.get("data_manifest_hash") == bundle.manifest_hash
            and artifact.provenance.get("config_hash") == config.specification_hash()
        )
        if matches:
            return artifact
    artifact = build_signal_panel(
        bundle,
        config,
        progress=progress,
        workers=workers,
        checkpoint_dir=checkpoint_dir,
    )
    artifact.save(path)
    return artifact
