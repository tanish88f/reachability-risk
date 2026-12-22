"""Cross-sectional discrimination test for the bank fragility score.

The claim under test is the one the two earlier studies narrowed the engine to:
that enforced-survival reachability is a **cross-sectional** instrument, better
at saying *which* institution is fragile than at saying *when*.  The test is
therefore ranking, not timing, and the headline statistic is the area under the
ROC curve for separating banks that failed within the horizon from those that
did not.

Two things make this a hard test rather than a flattering one.

The baselines include ``uninsured_share`` and ``htm_share_of_securities``, which
are the two scalars the reachability score is built out of.  Beating capital
ratios would prove nothing; the score has to beat its own ingredients, which it
can only do by capturing their interaction.

And the sample is split by era in advance.  The 2008-2011 failure wave was
driven by credit losses on commercial real estate; the 2023 wave was a run on
duration-impaired balance sheets.  This is a liquidity model, so it should
discriminate in the second and much less in the first.  A model that did equally
well in both would be finding something other than what it claims to model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ..alpha.statistics import NestedTest, nested_hac_test


#: Sign each metric carries *a priori*, fixed before any AUC was computed.
#: ``+1`` means larger is more dangerous.  Orienting by whichever direction fits
#: the data would hand every baseline a free parameter and make the comparison
#: meaningless, so the signs are declared instead.
DANGER_SIGN: Mapping[str, int] = {
    "bank_robust_ruin": +1,
    "bank_nominal_ruin": +1,
    "bank_passive_ruin": +1,
    "bank_calm_robust_ruin": +1,
    "defense_value": +1,
    "equity_ratio": -1,
    "leverage_ratio": -1,
    "immediate_ratio": -1,
    "afs_ratio": -1,
    "uninsured_share": +1,
    "htm_share_of_securities": +1,
    "htm_ratio": +1,
    "securities_ratio": +1,
    "loans_ratio": +1,
    "brokered_share": +1,
    "nonperforming_ratio": +1,
    "log_assets": +1,
}


ERAS: tuple[tuple[str, str, str], ...] = (
    ("credit-wave", "2006-01-01", "2013-12-31"),
    ("quiet", "2014-01-01", "2018-12-31"),
    ("liquidity-wave", "2019-01-01", "2024-12-31"),
)


def roc_auc(scores: np.ndarray, outcomes: np.ndarray) -> float:
    """Mann-Whitney area under the ROC curve, with ties at half credit."""

    scores = np.asarray(scores, dtype=np.float64)
    outcomes = np.asarray(outcomes, dtype=np.float64)
    mask = np.isfinite(scores) & np.isfinite(outcomes)
    scores, outcomes = scores[mask], outcomes[mask]
    positive = outcomes > 0.5
    n_positive = int(positive.sum())
    n_negative = int((~positive).sum())
    if n_positive == 0 or n_negative == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(scores.size, dtype=np.float64)
    sorted_scores = scores[order]
    index = 0
    while index < sorted_scores.size:
        stop = index
        while (
            stop + 1 < sorted_scores.size
            and sorted_scores[stop + 1] == sorted_scores[index]
        ):
            stop += 1
        average = 0.5 * (index + stop) + 1.0
        ranks[order[index : stop + 1]] = average
        index = stop + 1
    rank_sum = float(ranks[positive].sum())
    return float(
        (rank_sum - n_positive * (n_positive + 1) / 2.0) / (n_positive * n_negative)
    )


def _within_quarter_ranks(frame: pd.DataFrame, column: str) -> np.ndarray:
    """Percentile rank of a metric inside its own quarter.

    Pooling raw levels across twenty years would let a metric win on drift
    rather than on ranking.  Converting to a within-quarter percentile removes
    every common time effect and leaves only the cross-sectional question.
    """

    return (
        frame.groupby("report_date")[column]
        .rank(pct=True, method="average")
        .to_numpy(dtype=np.float64)
    )


@dataclass(frozen=True, slots=True)
class DiscriminationResult:
    era: str
    metric: str
    auc: float
    n: int
    failures: int


def discrimination_table(
    panel: pd.DataFrame,
    *,
    metrics: Sequence[str],
    eras: Sequence[tuple[str, str, str]] = ERAS,
    outcome: str = "failed_within_horizon",
) -> pd.DataFrame:
    """Within-quarter-ranked AUC for every metric, pooled and by era."""

    frame = panel.dropna(subset=[outcome]).copy()
    ranked = {
        name: DANGER_SIGN.get(name, 1) * _within_quarter_ranks(frame, name)
        for name in metrics
    }
    outcomes = frame[outcome].to_numpy(dtype=np.float64)
    dates = pd.DatetimeIndex(frame["report_date"])

    rows: list[DiscriminationResult] = []
    selections: list[tuple[str, np.ndarray]] = [
        ("pooled", np.ones(len(frame), dtype=bool))
    ]
    for label, start, end in eras:
        selections.append(
            (label, (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end)))
        )

    for label, mask in selections:
        failures = int(outcomes[mask].sum())
        for name in metrics:
            rows.append(
                DiscriminationResult(
                    era=label,
                    metric=name,
                    auc=roc_auc(ranked[name][mask], outcomes[mask]),
                    n=int(mask.sum()),
                    failures=failures,
                )
            )
    table = pd.DataFrame([asdict(row) for row in rows])
    return table.pivot(index="metric", columns="era", values="auc")


def bootstrap_auc_difference(
    panel: pd.DataFrame,
    *,
    candidate: str,
    baseline: str,
    outcome: str = "failed_within_horizon",
    n_resamples: int = 400,
    seed: int = 20260824,
) -> tuple[float, float, float, float]:
    """Cluster bootstrap on the AUC gap, resampling *banks* not rows.

    Rows for one bank across forty quarters are anything but independent, so the
    resample is by institution.  Returns ``(difference, lower, upper, p_value)``
    with a one-sided p-value against the candidate.
    """

    frame = panel.dropna(subset=[outcome]).copy()
    frame["_candidate"] = DANGER_SIGN.get(candidate, 1) * _within_quarter_ranks(
        frame, candidate
    )
    frame["_baseline"] = DANGER_SIGN.get(baseline, 1) * _within_quarter_ranks(
        frame, baseline
    )
    outcomes = frame[outcome].to_numpy(dtype=np.float64)
    observed = roc_auc(frame["_candidate"].to_numpy(), outcomes) - roc_auc(
        frame["_baseline"].to_numpy(), outcomes
    )

    certificates = frame["CERT"].to_numpy()
    unique = np.unique(certificates)
    positions: dict[int, np.ndarray] = {
        int(cert): np.flatnonzero(certificates == cert) for cert in unique
    }
    generator = np.random.default_rng(seed)
    draws = np.empty(n_resamples, dtype=np.float64)
    candidate_values = frame["_candidate"].to_numpy()
    baseline_values = frame["_baseline"].to_numpy()
    for index in range(n_resamples):
        picks = generator.choice(unique, size=unique.size, replace=True)
        rows = np.concatenate([positions[int(cert)] for cert in picks])
        draws[index] = roc_auc(candidate_values[rows], outcomes[rows]) - roc_auc(
            baseline_values[rows], outcomes[rows]
        )
    finite = draws[np.isfinite(draws)]
    if finite.size < 20:
        return observed, float("nan"), float("nan"), float("nan")
    lower, upper = np.percentile(finite, [2.5, 97.5])
    centred = finite - finite.mean()
    return observed, float(lower), float(upper), float(np.mean(centred >= observed))


def nested_within_quarter(
    panel: pd.DataFrame,
    *,
    baseline_features: Sequence[str],
    candidate: str,
    outcome: str = "failed_within_horizon",
    lags: int = 4,
) -> NestedTest:
    """Does the score add to the baselines once every quarter is demeaned?"""

    columns = [*baseline_features, candidate, outcome]
    frame = panel[["report_date", *columns]].replace([np.inf, -np.inf], np.nan).dropna()
    numeric = frame[columns]
    demeaned = numeric - numeric.groupby(frame["report_date"].to_numpy()).transform(
        "mean"
    )
    y = demeaned[outcome].to_numpy(dtype=np.float64)
    restricted = demeaned[list(baseline_features)].to_numpy(dtype=np.float64)
    keep = [
        index
        for index in range(restricted.shape[1])
        if np.std(restricted[:, index]) > 1e-12
    ]
    restricted = restricted[:, keep]
    extra = demeaned[[candidate]].to_numpy(dtype=np.float64)
    return nested_hac_test(y, restricted, extra, lags=lags)


def named_case_table(
    panel: pd.DataFrame, certificates: Mapping[str, int], *, metrics: Sequence[str]
) -> pd.DataFrame:
    """Where the famous failures ranked, in the quarter before they failed."""

    rows: list[dict[str, object]] = []
    for name, cert in certificates.items():
        history = panel[panel["CERT"] == cert]
        if history.empty:
            continue
        last = history.sort_values("report_date").iloc[-1]
        quarter = panel[panel["report_date"] == last["report_date"]]
        record: dict[str, object] = {
            "institution": name,
            "report_date": str(pd.Timestamp(last["report_date"]).date()),
            "peers": int(len(quarter)),
        }
        for metric in metrics:
            record[metric] = float((quarter[metric] < last[metric]).mean())
        rows.append(record)
    return pd.DataFrame(rows).set_index("institution")
