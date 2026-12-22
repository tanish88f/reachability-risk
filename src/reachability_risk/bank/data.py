"""Ingestion of FDIC call-report and failure data.

The FDIC's BankFind API is public, requires no key, and publishes both the
quarterly financial condition of every insured institution and the complete list
of failures.  That combination is unusual: a large cross-section with a
disclosed settlement-lag structure *and* real, dated outcomes.

The settlement-lag structure is the point.  A bank's liquidity does not sit in
one pool:

* ``CHBAL`` and ``FREPO`` are immediate;
* available-for-sale securities can be sold at their carrying mark, or pledged;
* held-to-maturity securities can be *pledged* without consequence but cannot be
  *sold* without crystallising their unrealised loss and, under US GAAP,
  tainting the remainder of the portfolio;
* loans are not liquid inside a run.

Two banks with identical securities-to-assets ratios and identical capital can
therefore have very different survival prospects, depending on where the
securities sit.  That is the same structure as the pension study's repo-versus-
notice-period split, and unlike that study's stress construction, this one is
disclosed quarterly by four thousand institutions.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Iterable, Sequence
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from ..alpha.data import DataFetchError


_ROOT = "https://banks.data.fdic.gov/api"
_USER_AGENT = "reachability-risk-bank/0.1 (research; contact: repository owner)"
_PAGE = 10_000

#: Call-report fields the fragility model and its baselines need.  Every one was
#: confirmed present on a live query before being relied on.
FINANCIAL_FIELDS: tuple[str, ...] = (
    "CERT",
    "REPDTE",
    "ASSET",
    "EQ",
    "DEP",
    "DEPINS",
    "DEPUNA",
    "CHBAL",
    "SC",
    "SCAF",
    "SCHA",
    "FREPO",
    "OTHBFHLB",
    "BRO",
    "LNLSNET",
    "LNRE",
    "LNATRES",
    "NCLNLS",
    "NPERFV",
    "P3ASSET",
    "P9ASSET",
    "RBC1AAJ",
    "RBCT1J",
    "NETINC",
    "ROA",
    "EEFFR",
)

FAILURE_FIELDS: tuple[str, ...] = (
    "CERT",
    "NAME",
    "FAILDATE",
    "FAILYR",
    "QBFASSET",
    "QBFDEP",
    "RESTYPE",
)


def _request(path: str, params: dict[str, Any], *, timeout: float = 90.0) -> dict:
    query = urllib.parse.urlencode(params, quote_via=urllib.parse.quote)
    url = f"{_ROOT}/{path}?{query}"
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise DataFetchError(f"FDIC request failed for {path}: {exc}") from exc


def _paged(path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    """Read every page of a filtered query."""

    collected: list[dict[str, Any]] = []
    offset = 0
    while True:
        payload = _request(path, {**params, "limit": _PAGE, "offset": offset})
        rows = [item["data"] for item in payload.get("data", [])]
        collected.extend(rows)
        total = int(payload.get("meta", {}).get("total", len(collected)))
        offset += len(rows)
        if not rows or offset >= total:
            return collected
        time.sleep(0.2)


def quarter_ends(start_year: int, end_year: int) -> list[str]:
    """Call-report dates, as ``YYYYMMDD`` strings."""

    dates: list[str] = []
    for year in range(start_year, end_year + 1):
        for month, day in ((3, 31), (6, 30), (9, 30), (12, 31)):
            dates.append(f"{year}{month:02d}{day:02d}")
    return dates


def fetch_bank_data(
    cache_dir: Path,
    *,
    start_year: int = 2005,
    end_year: int = 2024,
    minimum_assets_thousands: int = 300_000,
    offline: bool = False,
    refresh: bool = False,
) -> dict[str, str]:
    """Download financials year by year plus the failure list; return a manifest.

    One file per calendar year keeps each request inside the API's page limit and
    makes the download resumable, which matters because the full sweep is two
    hundred thousand rows.
    """

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, str] = {}

    failures_path = cache_dir / "failures.json"
    if refresh or not failures_path.exists():
        if offline:
            raise DataFetchError(f"failure list absent from cache at {failures_path}")
        rows = _paged(
            "failures",
            {
                "filters": f"FAILDATE:[{start_year}-01-01 TO {end_year}-12-31]",
                "fields": ",".join(FAILURE_FIELDS),
                "format": "json",
            },
        )
        if not rows:
            raise DataFetchError("the FDIC failure list came back empty")
        failures_path.write_text(json.dumps(rows, sort_keys=True), encoding="utf-8")
    manifest["failures"] = hashlib.sha256(failures_path.read_bytes()).hexdigest()

    for year in range(start_year, end_year + 1):
        path = cache_dir / f"financials-{year}.json"
        if refresh or not path.exists():
            if offline:
                raise DataFetchError(f"financials for {year} absent from cache")
            rows = _paged(
                "financials",
                {
                    "filters": (
                        f"REPDTE:[{year}0101 TO {year}1231] "
                        f"AND ASSET:[{minimum_assets_thousands} TO *]"
                    ),
                    "fields": ",".join(FINANCIAL_FIELDS),
                    "format": "json",
                },
            )
            path.write_text(json.dumps(rows, sort_keys=True), encoding="utf-8")
        manifest[f"financials-{year}"] = hashlib.sha256(path.read_bytes()).hexdigest()

    (cache_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


@dataclass(frozen=True, slots=True)
class BankBundle:
    """Quarterly call reports joined to dated failure outcomes."""

    frame: pd.DataFrame
    failures: pd.DataFrame
    manifest: dict[str, str]
    manifest_hash: str

    @property
    def quarters(self) -> list[pd.Timestamp]:
        return sorted(pd.DatetimeIndex(self.frame["report_date"].unique()))


def load_bank_bundle(
    cache_dir: Path, *, years: Iterable[int] | None = None
) -> BankBundle:
    """Assemble the cached files into one derived panel.

    Every derived ratio is a contemporaneous function of the same call report, so
    no value can precede its own publication.  Call reports are filed with a lag
    of roughly thirty days, which the panel accounts for separately when it
    aligns outcomes.
    """

    cache_dir = Path(cache_dir)
    manifest_path = cache_dir / "manifest.json"
    if not manifest_path.exists():
        raise DataFetchError(f"no manifest at {manifest_path}; run fetch first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    frames: list[pd.DataFrame] = []
    for key in sorted(manifest):
        if not key.startswith("financials-"):
            continue
        year = int(key.split("-")[1])
        if years is not None and year not in set(years):
            continue
        path = cache_dir / f"{key}.json"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != manifest[key]:
            raise DataFetchError(f"cached {key!r} does not match its manifest digest")
        frames.append(pd.DataFrame(json.loads(path.read_text(encoding="utf-8"))))
    if not frames:
        raise DataFetchError("no financial data found in the cache")

    frame = pd.concat(frames, ignore_index=True)
    frame["report_date"] = pd.to_datetime(frame["REPDTE"], format="%Y%m%d")
    numeric = [name for name in FINANCIAL_FIELDS if name not in {"CERT", "REPDTE"}]
    for column in numeric:
        frame[column] = pd.to_numeric(frame.get(column), errors="coerce")
    frame = frame[frame["ASSET"] > 0].copy()

    failures = pd.DataFrame(
        json.loads((cache_dir / "failures.json").read_text(encoding="utf-8"))
    )
    failures["fail_date"] = pd.to_datetime(failures["FAILDATE"], format="mixed")
    failures = failures[failures["RESTYPE"].astype(str).str.upper() == "FAILURE"]
    failures = failures[["CERT", "NAME", "fail_date", "QBFASSET"]].dropna(
        subset=["CERT", "fail_date"]
    )

    frame = _derive(frame)
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    return BankBundle(
        frame=frame,
        failures=failures.reset_index(drop=True),
        manifest=dict(manifest),
        manifest_hash=hashlib.sha256(payload.encode("utf-8")).hexdigest(),
    )


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return (numerator / denominator.where(denominator > 0.0)).replace(
        [np.inf, -np.inf], np.nan
    )


def _derive(frame: pd.DataFrame) -> pd.DataFrame:
    """Balance-sheet ratios, split by how fast each asset can raise cash."""

    assets = frame["ASSET"]
    # ``DEPUNA`` -- the bank's own estimate of uninsured deposits -- is filed as
    # zero rather than null by the many institutions that do not estimate it, so
    # a null-only fallback would silently read those as fully insured.  Total
    # deposits less insured deposits is available for every row and reproduces
    # the reported figure closely where both exist: across the 66,210 rows that
    # report both, the ratio has a median of 0.999 and a tenth percentile of
    # 0.964.  It is therefore the primary measure, with the reported estimate
    # kept alongside it as a cross-check.
    reported = frame["DEPUNA"].where(frame["DEPUNA"] > 0.0)
    derived = (frame["DEP"] - frame["DEPINS"]).clip(lower=0.0)
    uninsured = derived.where(derived > 0.0, reported)
    frame = frame.assign(
        uninsured_deposits=uninsured,
        uninsured_reported=reported,
        uninsured_share=_safe_ratio(uninsured, frame["DEP"]),
        equity_ratio=_safe_ratio(frame["EQ"], assets),
        # Immediate: settles today, no price risk, no accounting consequence.
        immediate_ratio=_safe_ratio(
            frame["CHBAL"].fillna(0.0) + frame["FREPO"].fillna(0.0), assets
        ),
        # Fast: available-for-sale securities, already carried at fair value, so
        # selling them realises nothing that is not already in equity.
        afs_ratio=_safe_ratio(frame["SCAF"], assets),
        # Slow and costly: held-to-maturity securities can be pledged freely but
        # selling any of them crystallises the unrealised loss and taints the
        # rest of the portfolio under US GAAP.
        htm_ratio=_safe_ratio(frame["SCHA"], assets),
        securities_ratio=_safe_ratio(frame["SC"], assets),
        loans_ratio=_safe_ratio(frame["LNLSNET"], assets),
        fhlb_ratio=_safe_ratio(frame["OTHBFHLB"], assets),
        brokered_share=_safe_ratio(frame["BRO"], frame["DEP"]),
        nonperforming_ratio=_safe_ratio(
            frame["P9ASSET"].fillna(0.0) + frame["NCLNLS"].fillna(0.0), assets
        ),
        leverage_ratio=frame["RBC1AAJ"] / 100.0,
    )
    # The share of securities parked behind the slow route.  This is the
    # disclosed settlement-lag coordinate, and the whole study turns on it.
    frame["htm_share_of_securities"] = _safe_ratio(frame["SCHA"], frame["SC"])
    return frame


def attach_outcomes(
    frame: pd.DataFrame,
    failures: pd.DataFrame,
    *,
    horizon_quarters: int = 4,
    filing_lag_days: int = 35,
) -> pd.DataFrame:
    """Mark whether each bank failed within the horizon after its filing date.

    The window opens at the report date plus a filing lag, because a supervisor
    cannot act on a call report before it exists.  A failure that happened before
    the report was filed is not something the report could have predicted, and is
    excluded rather than counted as a hit.
    """

    lookup: dict[int, pd.Timestamp] = {
        int(row.CERT): pd.Timestamp(row.fail_date)
        for row in failures.itertuples()
        if pd.notna(row.CERT)
    }
    report = pd.DatetimeIndex(frame["report_date"])
    opens = report + pd.Timedelta(days=filing_lag_days)
    closes = (
        report
        + pd.DateOffset(months=3 * horizon_quarters)
        + pd.Timedelta(days=filing_lag_days)
    )
    fail_dates = pd.Series(
        [lookup.get(int(cert)) for cert in frame["CERT"]], index=frame.index
    )
    fail_dates = pd.to_datetime(fail_dates)

    within = (fail_dates >= opens) & (fail_dates <= closes)
    already = fail_dates < opens
    return frame.assign(
        fail_date=fail_dates,
        failed_within_horizon=np.where(already, np.nan, within.astype(float)),
        quarters_to_failure=(fail_dates - report).dt.days / 91.3125,
    )


def summarize_coverage(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows, banks, and realized failures per quarter."""

    grouped = frame.groupby("report_date")
    return pd.DataFrame(
        {
            "banks": grouped["CERT"].nunique(),
            "failures_in_horizon": grouped["failed_within_horizon"].sum(min_count=1),
            "median_uninsured_share": grouped["uninsured_share"].median(),
            "median_htm_share": grouped["htm_share_of_securities"].median(),
        }
    )


def known_certificates(names: Sequence[str] = ()) -> dict[str, int]:
    """Certificate numbers for the institutions worth naming in a report."""

    catalogue = {
        "SILICON VALLEY BANK": 24735,
        "SIGNATURE BANK": 57053,
        "FIRST REPUBLIC BANK": 59017,
        "WASHINGTON MUTUAL BANK": 32633,
        "INDYMAC BANK": 29730,
    }
    if not names:
        return dict(catalogue)
    return {name: catalogue[name] for name in names if name in catalogue}
