"""Reproducible ingestion of the public market data used by the alpha study.

Every byte the study consumes is downloaded once, written to a content cache,
and fingerprinted in a manifest.  A backtest can then be re-run offline and any
reviewer can confirm that the inputs are unchanged.  No vendor-licensed or
survivorship-filtered data is used: the whole study runs on index level series
that were published contemporaneously and are never restated.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping
import urllib.error
import urllib.request

import numpy as np
import pandas as pd


_USER_AGENT = "reachability-risk-alpha/0.1 (research; contact: repository owner)"
_CBOE_ROOT = "https://cdn.cboe.com/api/global/us_indices/daily_prices"


class DataFetchError(RuntimeError):
    """Raised when a required series is neither cached nor retrievable."""


@dataclass(frozen=True, slots=True)
class DataSource:
    """One immutable remote series."""

    name: str
    url: str
    kind: str
    column: str
    required: bool = True

    @property
    def filename(self) -> str:
        suffix = "json" if self.kind == "yahoo" else "csv"
        return f"{self.name}.{suffix}"


MARKET_SOURCES: tuple[DataSource, ...] = (
    DataSource("spx", f"{_CBOE_ROOT}/SPX_History.csv", "cboe", "spx"),
    DataSource("vix", f"{_CBOE_ROOT}/VIX_History.csv", "cboe", "vix"),
    DataSource("vix9d", f"{_CBOE_ROOT}/VIX9D_History.csv", "cboe", "vix9d", False),
    DataSource("vix3m", f"{_CBOE_ROOT}/VIX3M_History.csv", "cboe", "vix3m", False),
    DataSource("vvix", f"{_CBOE_ROOT}/VVIX_History.csv", "cboe", "vvix", False),
    DataSource("skew", f"{_CBOE_ROOT}/SKEW_History.csv", "cboe", "skew"),
    DataSource("pput", f"{_CBOE_ROOT}/PPUT_History.csv", "cboe", "pput"),
    DataSource("vxth", f"{_CBOE_ROOT}/VXTH_History.csv", "cboe", "vxth", False),
    DataSource("bxm", f"{_CBOE_ROOT}/BXM_History.csv", "cboe", "bxm", False),
    DataSource(
        "dtb3",
        "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3",
        "fred",
        "dtb3",
    ),
    DataSource(
        "sp500tr",
        (
            "https://query1.finance.yahoo.com/v8/finance/chart/%5ESP500TR"
            "?period1=631152000&period2=1798761600&interval=1d"
        ),
        "yahoo",
        "sp500tr",
        False,
    ),
)


def _download(url: str, *, timeout: float = 60.0) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return bytes(response.read())
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise DataFetchError(f"could not download {url}: {exc}") from exc


def fetch_sources(
    cache_dir: Path,
    sources: Iterable[DataSource] = MARKET_SOURCES,
    *,
    offline: bool = False,
    refresh: bool = False,
) -> dict[str, str]:
    """Populate ``cache_dir`` and return a ``{name: sha256}`` manifest.

    ``offline`` forbids network access entirely; ``refresh`` forces a re-download
    even when a cached copy exists.  Optional sources that are missing in
    offline mode are skipped with no error, so a partially warmed cache still
    reproduces the parts of the study it can support.
    """

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, str] = {}
    for source in sources:
        path = cache_dir / source.filename
        if refresh or not path.exists():
            if offline:
                if source.required:
                    raise DataFetchError(
                        f"required series {source.name!r} is absent from the cache "
                        f"at {path} and offline mode forbids downloading it"
                    )
                continue
            payload = _download(source.url)
            if not payload:
                raise DataFetchError(f"empty payload for {source.name!r}")
            path.write_bytes(payload)
        manifest[source.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (cache_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def _parse_cboe(path: Path, column: str) -> pd.Series:
    frame = pd.read_csv(path)
    frame.columns = [str(name).strip().upper() for name in frame.columns]
    date = pd.to_datetime(frame["DATE"], format="%m/%d/%Y", errors="coerce")
    value_column = "CLOSE" if "CLOSE" in frame.columns else frame.columns[-1]
    values = pd.to_numeric(frame[value_column], errors="coerce")
    series = pd.Series(values.to_numpy(), index=pd.DatetimeIndex(date), name=column)
    series = series[~series.index.isna()]
    series = series[np.isfinite(series.to_numpy())]
    return series[~series.index.duplicated(keep="last")].sort_index()


def _parse_boe(path: Path, column: str) -> pd.Series:
    """Parse a Bank of England Interactive Database CSV export."""

    frame = pd.read_csv(path)
    date = pd.to_datetime(frame.iloc[:, 0], format="%d %b %Y", errors="coerce")
    values = pd.to_numeric(frame.iloc[:, 1], errors="coerce")
    series = pd.Series(values.to_numpy(), index=pd.DatetimeIndex(date), name=column)
    series = series[~series.index.isna()].dropna()
    return series[~series.index.duplicated(keep="last")].sort_index()


def _parse_fred(path: Path, column: str) -> pd.Series:
    frame = pd.read_csv(path)
    date = pd.to_datetime(frame.iloc[:, 0], errors="coerce")
    values = pd.to_numeric(frame.iloc[:, 1], errors="coerce")
    series = pd.Series(values.to_numpy(), index=pd.DatetimeIndex(date), name=column)
    series = series[~series.index.isna()].dropna()
    return series[~series.index.duplicated(keep="last")].sort_index()


def _parse_yahoo(path: Path, column: str) -> pd.Series:
    document = json.loads(path.read_text(encoding="utf-8"))
    result = document["chart"]["result"][0]
    stamps = result["timestamp"]
    closes = result["indicators"]["quote"][0]["close"]
    index = pd.to_datetime(pd.Series(stamps, dtype="int64"), unit="s", utc=True)
    index = index.dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
    series = pd.Series(
        pd.to_numeric(pd.Series(closes), errors="coerce").to_numpy(),
        index=pd.DatetimeIndex(index),
        name=column,
    )
    series = series.dropna()
    return series[~series.index.duplicated(keep="last")].sort_index()


_PARSERS = {
    "cboe": _parse_cboe,
    "fred": _parse_fred,
    "yahoo": _parse_yahoo,
    "boe": _parse_boe,
}


@dataclass(frozen=True, slots=True)
class DataBundle:
    """Aligned daily market state plus its provenance fingerprint."""

    frame: pd.DataFrame
    manifest: Mapping[str, str]
    manifest_hash: str

    @property
    def start(self) -> pd.Timestamp:
        return pd.Timestamp(self.frame.index[0])

    @property
    def end(self) -> pd.Timestamp:
        return pd.Timestamp(self.frame.index[-1])


def load_bundle(
    cache_dir: Path,
    sources: Iterable[DataSource] = MARKET_SOURCES,
) -> DataBundle:
    """Load the cached series into one aligned daily frame.

    Alignment is on the SPX trading calendar.  Auxiliary series are forward
    filled by at most five sessions so that a vendor holiday does not delete a
    decision date, and every column keeps a NaN wherever no observation had yet
    been published.  Nothing is back filled, so no future value can leak
    backwards.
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

    if "spx" not in columns:
        raise DataFetchError("the SPX series is mandatory")
    calendar = columns["spx"].index
    frame = pd.DataFrame(index=calendar)
    for name, series in columns.items():
        aligned = series.reindex(calendar.union(series.index)).ffill(limit=5)
        frame[name] = aligned.reindex(calendar)
    frame.index.name = "date"

    frame["risk_free"] = (frame["dtb3"] / 100.0).ffill(limit=10)
    if "sp500tr" in frame.columns:
        frame["dividend_yield"] = _implied_dividend_yield(
            frame["spx"], frame["sp500tr"]
        )
    else:
        frame["dividend_yield"] = 0.0

    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    manifest_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return DataBundle(frame=frame, manifest=dict(manifest), manifest_hash=manifest_hash)


def _implied_dividend_yield(
    price: pd.Series, total_return: pd.Series, window: int = 252
) -> pd.Series:
    """Trailing dividend yield implied by price versus total-return indices.

    The estimate at date ``t`` uses only returns realized on or before ``t``.
    """

    price_return = np.log(price).diff()
    gross_return = np.log(total_return).diff()
    wedge = (gross_return - price_return).rolling(window, min_periods=63).mean() * 252.0
    return wedge.clip(lower=0.0, upper=0.10).ffill(limit=10).fillna(0.0)
