"""Ingestion of the UK data used by the pension/LDI multi-route kill test.

The series are Bank of England Interactive Database nominal par yields, SONIA,
Bank Rate, and the FTSE 100.  They are published levels, never restated, and
they cover the September 2022 liability-driven-investment episode that this test
exists to look at.

Ingestion reuses the fingerprinted cache and manifest machinery of
:mod:`reachability_risk.alpha.data`; only the source list and the alignment
calendar differ.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from ..alpha.data import _PARSERS, DataBundle, DataFetchError, DataSource


def _boe_url(code: str) -> str:
    return (
        "https://www.bankofengland.co.uk/boeapps/iadb/fromshowcolumns.asp"
        "?csv.x=yes&Datefrom=01/Jan/1998&Dateto=31/Dec/2025"
        f"&SeriesCodes={code}&CSVF=TN&UsingCodes=Y&VPD=Y&VFD=N"
    )


UK_SOURCES: tuple[DataSource, ...] = (
    DataSource("gilt_5y", _boe_url("IUDSNPY"), "boe", "gilt_5y"),
    DataSource("gilt_10y", _boe_url("IUDMNPY"), "boe", "gilt_10y"),
    DataSource("gilt_20y", _boe_url("IUDLNPY"), "boe", "gilt_20y"),
    DataSource("sonia", _boe_url("IUDSOIA"), "boe", "sonia"),
    DataSource("bank_rate", _boe_url("IUDBEDR"), "boe", "bank_rate"),
    DataSource(
        "ftse",
        (
            "https://query1.finance.yahoo.com/v8/finance/chart/%5EFTSE"
            "?period1=915148800&period2=1798761600&interval=1d"
        ),
        "yahoo",
        "ftse",
    ),
)


def load_uk_bundle(
    cache_dir: Path,
    sources: Iterable[DataSource] = UK_SOURCES,
) -> DataBundle:
    """Load the cached UK series onto the long-gilt observation calendar.

    Alignment is on the twenty-year par-yield calendar because that series
    drives every margin call in the model.  Auxiliary series are forward filled
    by at most five sessions and never back filled, so no value can precede its
    own publication.
    """

    cache_dir = Path(cache_dir)
    manifest_path = cache_dir / "manifest.json"
    if not manifest_path.exists():
        raise DataFetchError(f"no manifest at {manifest_path}; run fetch_sources first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    columns: dict[str, pd.Series] = {}
    for source in sources:
        path = cache_dir / source.filename
        if not path.exists():
            if source.required:
                raise DataFetchError(
                    f"required series {source.name!r} missing at {path}"
                )
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        recorded = manifest.get(source.name)
        if recorded is not None and recorded != digest:
            raise DataFetchError(
                f"cached {source.name!r} does not match the manifest digest; "
                "re-run ingestion instead of editing the cache"
            )
        columns[source.column] = _PARSERS[source.kind](path, source.column)

    if "gilt_20y" not in columns:
        raise DataFetchError("the twenty-year gilt par-yield series is mandatory")
    calendar = columns["gilt_20y"].index
    frame = pd.DataFrame(index=calendar)
    for name, series in columns.items():
        aligned = series.reindex(calendar.union(series.index)).ffill(limit=5)
        frame[name] = aligned.reindex(calendar)
    frame.index.name = "date"

    frame["curve_slope"] = frame["gilt_20y"] - frame["gilt_5y"]
    frame["real_rate_proxy"] = frame["gilt_20y"] - frame["bank_rate"]
    frame = frame.dropna(subset=["gilt_20y"])

    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    manifest_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return DataBundle(frame=frame, manifest=dict(manifest), manifest_hash=manifest_hash)


def yield_shock_series(frame: pd.DataFrame) -> pd.Series:
    """Daily change in the twenty-year par yield, in basis points.

    Basis points rather than log changes: a margin call is linear in the yield
    move, not in its logarithm, and at the yield levels of 2020-2021 a
    proportional model would badly understate the 2022 episode.
    """

    return (frame["gilt_20y"].diff() * 100.0).rename("yield_change_bp")


def realized_yield_volatility(frame: pd.DataFrame, window: int = 21) -> pd.Series:
    """Trailing annualized standard deviation of daily yield changes, in bp."""

    changes = yield_shock_series(frame)
    return (changes.rolling(window).std() * np.sqrt(252.0)).rename("yield_vol_bp")
