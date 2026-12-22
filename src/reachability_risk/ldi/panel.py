"""Causal panel for the pension/LDI multi-route kill test.

One row per decision date per scheme.  Every feature is computable from
information published on or before its own date; the only forward-looking
columns are named ``forward_*`` and exist solely as regression targets.

Four schemes are evaluated at every date: two route topologies at two collateral
buffers.  The two topologies hold identical total liquid assets behind different
settlement lags, so every passive headroom statistic that ignores timing assigns
them the same number.  Whether the reachability value's ability to tell them
apart is worth anything out of sample is the question this panel exists to
answer.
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

from ..alpha.calendar import weekly_sessions
from ..alpha.config import config_hash
from ..alpha.data import DataBundle
from .config import LDIConfig
from .data import yield_shock_series
from .engine import LDIReachabilityEngine, estimate_yield_regime_model
from .fund import BUFFER_LEVELS, LDIFundSpec, _routes, profile_summary, scheme_profiles
from .waterfall import passive_outcome, run_waterfall


LDI_PANEL_SCHEMA_VERSION = "ldi-panel/1.0.0"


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


TOPOLOGIES: tuple[tuple[str, bool], ...] = (("gilt_rich", True), ("pooled_rich", False))
BUFFERS: tuple[float, ...] = BUFFER_LEVELS


@dataclass(frozen=True, slots=True)
class LDIPanelArtifact:
    """A solved panel together with the provenance that produced it."""

    frame: pd.DataFrame
    provenance: dict[str, object]

    def save(self, path: Path) -> None:
        path = Path(path)
        _atomic_write_text(path, self.frame.to_csv(index=False))
        _atomic_write_text(
            path.with_suffix(".provenance.json"),
            json.dumps(self.provenance, indent=2, sort_keys=True) + "\n",
        )

    @classmethod
    def load(cls, path: Path) -> "LDIPanelArtifact":
        path = Path(path)
        frame = pd.read_csv(path, parse_dates=["date"])
        provenance = json.loads(
            path.with_suffix(".provenance.json").read_text(encoding="utf-8")
        )
        return cls(frame=frame, provenance=provenance)


_WORKER: dict[str, Any] = {}


def _initialize_worker(
    payload: dict[str, Any],
) -> None:  # pragma: no cover - subprocess entry point
    config: LDIConfig = payload["config"]
    _WORKER.clear()
    _WORKER.update(payload)
    _WORKER["engines"] = {
        name: LDIReachabilityEngine(
            config, LDIFundSpec(name=name, routes=_routes(gilt_rich))
        )
        for name, gilt_rich in TOPOLOGIES
    }
    _WORKER["schemes"] = {spec.name: spec for spec in scheme_profiles()}


def _step_changes(changes: np.ndarray, start: int, step_days: tuple[int, ...]):
    """Cumulative yield change over each forward decision step, in bp."""

    steps: list[float] = []
    cursor = start
    for days in step_days:
        window = changes[cursor + 1 : cursor + 1 + days]
        if window.size < days:
            return None
        steps.append(float(np.nansum(window)))
        cursor += days
    return np.asarray(steps, dtype=np.float64)


def _compute_rows(index: int) -> list[dict[str, object]]:
    """Solve and score every scheme at one decision date."""

    config: LDIConfig = _WORKER["config"]
    engines: dict[str, LDIReachabilityEngine] = _WORKER["engines"]
    schemes: dict[str, LDIFundSpec] = _WORKER["schemes"]
    changes: np.ndarray = _WORKER["changes"]
    columns: dict[str, np.ndarray] = _WORKER["columns"]
    dates: pd.DatetimeIndex = _WORKER["dates"]

    reference = next(iter(engines.values()))
    step_days = reference.step_days
    history = changes[max(0, index - config.estimation_window + 1) : index + 1]
    history = history[np.isfinite(history)]
    if history.size < config.min_history // 2:
        return []

    try:
        model = estimate_yield_regime_model(
            history,
            n_regimes=config.n_regimes,
            n_nodes=config.shock_nodes,
            step_days=step_days[0],
        )
    except ValueError:
        return []

    forward = _step_changes(changes, index, step_days)
    stressed = model.current_regime == model.n_regimes - 1

    solved: dict[str, dict[float, Any]] = {}
    for name, engine in engines.items():
        outputs = engine.solve(
            model=model,
            initial_buffers=BUFFERS,
            ambiguity_budget=config.ambiguity_budget,
        )
        solved[name] = {round(item.buffer, 6): item for item in outputs}

    horizon_root = float(np.sqrt(config.horizon_trading_days))
    realized_vol = float(columns["yield_vol_21"][index])
    rows: list[dict[str, object]] = []
    for spec in schemes.values():
        topology = "gilt_rich" if spec.name.startswith("gilt_rich") else "pooled_rich"
        output = solved[topology][round(spec.initial_buffer, 6)]
        descriptors = profile_summary(spec)
        sensitivity = spec.pv01(1.0)
        fast = descriptors["fast_liquidity_stressed" if stressed else "fast_liquidity"]
        total = descriptors[
            "total_liquidity_stressed" if stressed else "total_liquidity"
        ]
        headroom = spec.yield_headroom_bp(spec.initial_buffer)
        fast_headroom = (spec.initial_buffer + fast) / sensitivity
        total_headroom = (spec.initial_buffer + total) / sensitivity
        scale = realized_vol * horizon_root if realized_vol > 0.0 else float("nan")

        row: dict[str, object] = {
            "date": dates[index],
            "scheme": spec.name,
            "topology": topology,
            "buffer": spec.initial_buffer,
            "gilt_20y": float(columns["gilt_20y"][index]),
            "curve_slope": float(columns["curve_slope"][index]),
            "yield_vol_21": realized_vol,
            "yield_vol_63": float(columns["yield_vol_63"][index]),
            "equity_vol_21": float(columns["equity_vol_21"][index]),
            "regime": int(model.current_regime),
            "regime_vol_low_bp": model.annualized_volatility_bp(0),
            "regime_vol_high_bp": model.annualized_volatility_bp(model.n_regimes - 1),
            "yield_headroom_bp": headroom,
            "fast_liquidity_headroom_bp": fast_headroom,
            "total_liquidity_headroom_bp": total_headroom,
            "headroom_over_vol": headroom / scale,
            "fast_headroom_over_vol": fast_headroom / scale,
            "total_headroom_over_vol": total_headroom / scale,
            "ldi_passive_ruin": output.passive_ruin,
            "ldi_nominal_ruin": output.nominal_ruin,
            "ldi_robust_ruin": output.robust_ruin,
            "attrib_settlement_lag": output.attribution.get(
                "settlement_lag", float("nan")
            ),
            "attrib_active_defense": output.attribution.get(
                "active_defense", float("nan")
            ),
            "attrib_model_ambiguity": output.attribution.get(
                "model_ambiguity", float("nan")
            ),
            "recommended_action": output.recommended_action,
        }

        if forward is None:
            row.update(
                {
                    "forward_waterfall_breach": float("nan"),
                    "forward_waterfall_worst_buffer": float("nan"),
                    "forward_passive_breach": float("nan"),
                    "forward_passive_worst_buffer": float("nan"),
                    "forward_max_yield_rise_bp": float("nan"),
                }
            )
        else:
            waterfall = run_waterfall(spec, forward, stressed=stressed)
            passive = passive_outcome(spec, forward)
            row.update(
                {
                    "forward_waterfall_breach": float(waterfall.breached),
                    "forward_waterfall_worst_buffer": waterfall.worst_buffer,
                    "forward_passive_breach": float(passive.breached),
                    "forward_passive_worst_buffer": passive.worst_buffer,
                    "forward_max_yield_rise_bp": float(np.max(np.cumsum(forward))),
                }
            )
        rows.append(row)
    return rows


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
    """Run the sweep, checkpointing one calendar year at a time."""

    def run(indices: list[int], label: str) -> list[dict[str, object]]:
        collected: list[dict[str, object]] = []
        total = len(indices)
        if n_workers <= 1 or total < 4:
            _initialize_worker(payload)
            for counter, index in enumerate(indices):
                collected.extend(_compute_rows(index))
                if progress is not None and counter % 20 == 0:
                    progress(f"ldi panel {label} {counter + 1}/{total}")
        else:
            with ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=_initialize_worker,
                initargs=(payload,),
            ) as pool:
                for counter, rows in enumerate(
                    pool.map(_compute_rows, indices, chunksize=2)
                ):
                    collected.extend(rows)
                    if progress is not None and counter % 20 == 0:
                        progress(f"ldi panel {label} {counter + 1}/{total}")
        return collected

    if checkpoint_dir is None:
        return run(targets, "all")

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[int, list[int]] = {}
    for index in targets:
        grouped.setdefault(int(dates[index].year), []).append(index)

    rows: list[dict[str, object]] = []
    for year in sorted(grouped):
        path = checkpoint_dir / f"ldi-panel-{year}.csv"
        marker = checkpoint_dir / f"ldi-panel-{year}.signature"
        if (
            path.exists()
            and marker.exists()
            and marker.read_text(encoding="utf-8").strip() == signature
        ):
            cached = pd.read_csv(path, parse_dates=["date"])
            rows.extend(cached.to_dict("records"))
            if progress is not None:
                progress(f"ldi panel {year} reused ({len(cached)} rows)")
            continue
        produced = run(grouped[year], str(year))
        _atomic_write_text(path, pd.DataFrame(produced).to_csv(index=False))
        _atomic_write_text(marker, signature + "\n")
        rows.extend(produced)
        if progress is not None:
            progress(f"ldi panel {year} complete ({len(produced)} rows)")
    return rows


def build_ldi_panel(
    bundle: DataBundle,
    config: LDIConfig,
    *,
    progress: Callable[[str], None] | None = None,
    workers: int | None = None,
    checkpoint_dir: Path | None = None,
) -> LDIPanelArtifact:
    """Solve the multi-route reachability panel over the configured sample."""

    frame = bundle.frame
    sessions = pd.DatetimeIndex(frame.index)
    changes = yield_shock_series(frame).to_numpy(dtype=np.float64)
    equity_returns = np.log(frame["ftse"].to_numpy(dtype=np.float64))
    equity_series = pd.Series(np.diff(equity_returns, prepend=np.nan), index=sessions)
    change_series = pd.Series(changes, index=sessions)

    columns = {
        "gilt_20y": frame["gilt_20y"].to_numpy(dtype=np.float64),
        "curve_slope": frame["curve_slope"].to_numpy(dtype=np.float64),
        "yield_vol_21": change_series.rolling(21).std().to_numpy(dtype=np.float64),
        "yield_vol_63": change_series.rolling(63).std().to_numpy(dtype=np.float64),
        "equity_vol_21": (equity_series.rolling(21).std() * np.sqrt(252.0)).to_numpy(
            dtype=np.float64
        ),
    }

    start = pd.Timestamp(config.start_date)
    end = pd.Timestamp(config.end_date)
    signal_dates = weekly_sessions(sessions)
    signal_dates = signal_dates[(signal_dates >= start) & (signal_dates <= end)]
    position = {date: index for index, date in enumerate(sessions)}
    targets = [
        position[date] for date in signal_dates if position[date] >= config.min_history
    ]

    payload = {
        "config": config,
        "changes": changes,
        "columns": columns,
        "dates": sessions,
    }
    signature = config_hash(
        {
            "config": config.specification_hash(),
            "manifest": bundle.manifest_hash,
            "schema": LDI_PANEL_SCHEMA_VERSION,
            "topologies": [name for name, _ in TOPOLOGIES],
            "buffers": list(BUFFERS),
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

    panel = pd.DataFrame(rows).sort_values(["date", "scheme"]).reset_index(drop=True)
    provenance = {
        "panel_schema_version": LDI_PANEL_SCHEMA_VERSION,
        "data_manifest_hash": bundle.manifest_hash,
        "data_manifest": dict(bundle.manifest),
        "config_hash": config.specification_hash(),
        "config": config.as_dict(),
        "row_count": int(len(panel)),
        "date_count": int(panel["date"].nunique()) if len(panel) else 0,
        "panel_digest": config_hash(
            {"values": panel.round(10).to_json(orient="split", date_format="iso")}
        ),
    }
    return LDIPanelArtifact(frame=panel, provenance=provenance)


def load_or_build_ldi_panel(
    bundle: DataBundle,
    config: LDIConfig,
    path: Path,
    *,
    rebuild: bool = False,
    progress: Callable[[str], None] | None = None,
    workers: int | None = None,
    checkpoint_dir: Path | None = None,
) -> LDIPanelArtifact:
    """Reuse a cached panel when its provenance matches, otherwise rebuild."""

    path = Path(path)
    if not rebuild and path.exists() and path.with_suffix(".provenance.json").exists():
        artifact = LDIPanelArtifact.load(path)
        if (
            artifact.provenance.get("data_manifest_hash") == bundle.manifest_hash
            and artifact.provenance.get("config_hash") == config.specification_hash()
        ):
            return artifact
    artifact = build_ldi_panel(
        bundle,
        config,
        progress=progress,
        workers=workers,
        checkpoint_dir=checkpoint_dir,
    )
    artifact.save(path)
    return artifact
