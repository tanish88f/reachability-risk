"""Scoring every bank-quarter against the run-survival model.

The model is solved once.  Every institution is then a lookup into the same
value surface, so the panel costs a second of compute and carries no fitted
parameter anywhere.  That is deliberate: with 226 real failures in the sample,
any parameter estimated on the panel would put the whole cross-sectional claim
in doubt, and there are none to doubt.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..alpha.config import config_hash
from .data import BankBundle, attach_outcomes
from .model import CALM, RUN, BankPosition, BankRunEngine, RunModelSpec


BANK_PANEL_SCHEMA_VERSION = "bank-panel/1.0.0"

#: Purely balance-sheet scalars a supervisor already computes.  The reachability
#: score has to beat the best of these, not the weakest.
BASELINE_FEATURES: tuple[str, ...] = (
    "equity_ratio",
    "leverage_ratio",
    "uninsured_share",
    "htm_share_of_securities",
    "htm_ratio",
    "afs_ratio",
    "immediate_ratio",
    "securities_ratio",
    "loans_ratio",
    "brokered_share",
    "nonperforming_ratio",
    "log_assets",
)


@dataclass(frozen=True, slots=True)
class BankPanelArtifact:
    frame: pd.DataFrame
    provenance: dict[str, object]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f"{path.name}.tmp")
        temporary.write_text(self.frame.to_csv(index=False), encoding="utf-8")
        temporary.replace(path)
        path.with_suffix(".provenance.json").write_text(
            json.dumps(self.provenance, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def build_bank_panel(
    bundle: BankBundle,
    *,
    spec: RunModelSpec | None = None,
    minimum_assets_thousands: float = 300_000.0,
    horizon_quarters: int = 4,
) -> BankPanelArtifact:
    """Score every bank-quarter and attach its realized outcome."""

    engine = BankRunEngine(spec)
    engine.value_tables()

    frame = attach_outcomes(
        bundle.frame, bundle.failures, horizon_quarters=horizon_quarters
    )
    frame = frame[frame["ASSET"] >= minimum_assets_thousands].copy()
    frame["deposits_ratio"] = frame["DEP"] / frame["ASSET"]
    frame["log_assets"] = np.log(frame["ASSET"])

    positions: list[BankPosition | None] = []
    for row in frame.itertuples():
        positions.append(
            BankPosition.from_ratios(
                immediate_ratio=float(row.immediate_ratio or 0.0),
                afs_ratio=float(row.afs_ratio or 0.0),
                htm_ratio=float(row.htm_ratio or 0.0),
                fhlb_ratio=float(row.fhlb_ratio or 0.0),
                uninsured_share=float(row.uninsured_share)
                if np.isfinite(row.uninsured_share)
                else 0.0,
                deposits_ratio=float(row.deposits_ratio)
                if np.isfinite(row.deposits_ratio)
                else 0.0,
            )
        )
    keep = np.asarray([position is not None for position in positions])
    frame = frame.loc[keep].copy()
    kept = [position for position in positions if position is not None]

    frame["run_buffer"] = [position.buffer for position in kept]
    frame["run_fast_capacity"] = [position.fast_capacity for position in kept]
    frame["run_slow_capacity"] = [position.slow_capacity for position in kept]

    # Distinct positions repeat heavily across four thousand banks, so the
    # lookup is memoised on the rounded state rather than repeated per row.
    cache: dict[tuple[int, float, float, float], dict[str, float]] = {}
    columns = {f"bank_{name}_ruin": [] for name in ("passive", "nominal", "robust")}
    calm_column: list[float] = []
    for position in kept:
        key = (
            RUN,
            round(position.buffer, 4),
            round(position.fast_capacity, 4),
            round(position.slow_capacity, 4),
        )
        scores = cache.get(key)
        if scores is None:
            scores = dict(engine.score(position, regime=RUN))
            scores["calm_robust"] = engine.score(position, regime=CALM)["robust"]
            cache[key] = scores
        for name in ("passive", "nominal", "robust"):
            columns[f"bank_{name}_ruin"].append(scores[name])
        calm_column.append(scores["calm_robust"])
    for name, values in columns.items():
        frame[name] = values
    frame["bank_calm_robust_ruin"] = calm_column

    # The value of being able to act at all, which is what a scalar cannot see.
    frame["defense_value"] = frame["bank_passive_ruin"] - frame["bank_robust_ruin"]

    provenance = {
        "panel_schema_version": BANK_PANEL_SCHEMA_VERSION,
        "data_manifest_hash": bundle.manifest_hash,
        "model_spec": {
            name: getattr(engine.spec, name) for name in engine.spec.__slots__
        },
        "row_count": int(len(frame)),
        "bank_count": int(frame["CERT"].nunique()),
        "quarter_count": int(frame["report_date"].nunique()),
        "failure_rows": int(np.nansum(frame["failed_within_horizon"].to_numpy())),
        "distinct_failures": int(
            frame.loc[frame["failed_within_horizon"] == 1.0, "CERT"].nunique()
        ),
        "fitted_parameters": 0,
        "distinct_states_solved": len(cache),
    }
    provenance["panel_digest"] = config_hash(
        {
            "values": frame[
                ["CERT", "REPDTE", "bank_robust_ruin", "failed_within_horizon"]
            ]
            .round(10)
            .to_json(orient="split")
        }
    )
    return BankPanelArtifact(frame=frame, provenance=provenance)
