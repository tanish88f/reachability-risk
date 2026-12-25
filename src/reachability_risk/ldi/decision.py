"""Decision-loss comparison for the pension/LDI kill test.

``registration/EMPIRICAL_PROTOCOL.md`` asks for decision value, not only for a better
regression.  The decision here is the one a scheme actually faces: whether to
pre-emptively de-risk this week, paying a known drag, to avoid a forced
close-out of the liability hedge whose cost is far larger.

Every candidate signal -- reachability values and passive headroom statistics
alike -- is turned into a policy the same way: de-risk when the signal sits above
its own trailing percentile.  The percentile is fixed in advance and shared, so
no signal is flattered by a threshold tuned to it, and the trailing window is
closed on the left so no policy acts on its own future.

The comparison is generous to every signal in the same way: de-risking is assumed
to prevent the breach outright.  That assumption cannot favour one signal over
another, and it keeps the loss function free of a second set of modelling
choices.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import Deque, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class DecisionLoss:
    """Realized loss of one signal-driven de-risking policy."""

    signal: str
    trigger_rate: float
    breaches_prevented: int
    breaches_suffered: int
    unnecessary_derisks: int
    total_loss: float
    loss_per_period: float
    n_decisions: int


def _trailing_percentile_flags(
    values: np.ndarray, *, percentile: float, window: int, min_periods: int
) -> np.ndarray:
    """True where a value exceeds its own trailing percentile.

    The current observation is scored against history and only then added to it,
    so a policy can never trigger on information it did not have.
    """

    history: Deque[float] = deque(maxlen=window)
    flags = np.zeros(values.size, dtype=bool)
    for index, value in enumerate(values):
        if len(history) >= min_periods and np.isfinite(value):
            flags[index] = value > float(np.percentile(np.asarray(history), percentile))
        if np.isfinite(value):
            history.append(float(value))
    return flags


def evaluate_decision_loss(
    panel: pd.DataFrame,
    *,
    signals: Sequence[str],
    breach_column: str = "forward_waterfall_breach",
    derisk_cost: float = 1.0,
    breach_cost: float = 25.0,
    percentile: float = 90.0,
    window: int = 260,
    min_periods: int = 104,
) -> pd.DataFrame:
    """Score every signal, and a never-act and always-act reference, by loss.

    ``breach_cost`` is expressed as a multiple of the cost of one unnecessary
    de-risking.  A forced close-out of a liability hedge in a stressed gilt
    market costs a scheme far more than a week of carry, and the ratio is what
    determines whether any signal is worth acting on at all.  It is reported so
    a reader can substitute their own.
    """

    frame = panel.sort_values(["scheme", "date"]).reset_index(drop=True)
    records: list[DecisionLoss] = []

    def score(flags_by_row: np.ndarray, name: str) -> DecisionLoss:
        breaches = frame[breach_column].to_numpy(dtype=np.float64)
        valid = np.isfinite(breaches)
        flags = flags_by_row & valid
        breached = (breaches > 0.5) & valid
        prevented = int(np.sum(flags & breached))
        suffered = int(np.sum(~flags & breached))
        unnecessary = int(np.sum(flags & ~breached))
        loss = derisk_cost * float(np.sum(flags)) + breach_cost * float(suffered)
        count = int(np.sum(valid))
        return DecisionLoss(
            signal=name,
            trigger_rate=float(np.sum(flags) / max(count, 1)),
            breaches_prevented=prevented,
            breaches_suffered=suffered,
            unnecessary_derisks=unnecessary,
            total_loss=loss,
            loss_per_period=loss / max(count, 1),
            n_decisions=count,
        )

    for name in signals:
        if name not in frame.columns:
            continue
        flags = np.zeros(len(frame), dtype=bool)
        for _, group in frame.groupby("scheme", sort=False):
            positions = group.index.to_numpy()
            flags[positions] = _trailing_percentile_flags(
                group[name].to_numpy(dtype=np.float64),
                percentile=percentile,
                window=window,
                min_periods=min_periods,
            )
        records.append(score(flags, name))

    records.append(score(np.zeros(len(frame), dtype=bool), "never_derisk"))
    records.append(score(np.ones(len(frame), dtype=bool), "always_derisk"))
    return (
        pd.DataFrame([asdict(record) for record in records])
        .set_index("signal")
        .sort_values("loss_per_period")
    )


def cost_ratio_sensitivity(
    panel: pd.DataFrame,
    *,
    signals: Sequence[str],
    ratios: Sequence[float] = (10.0, 25.0, 50.0, 100.0, 200.0),
    **kwargs,
) -> pd.DataFrame:
    """Loss per decision for every signal across a range of breach costs.

    The ranking of two signals with different false-alarm rates is not a
    property of the signals alone; it depends on how much worse a breach is than
    an unnecessary de-risking.  Reporting one ratio and calling it the answer
    would hide that, so the whole curve is reported.
    """

    frames = []
    for ratio in ratios:
        losses = evaluate_decision_loss(
            panel, signals=signals, derisk_cost=1.0, breach_cost=ratio, **kwargs
        )
        frames.append(losses["loss_per_period"].rename(f"cost_ratio_{int(ratio)}"))
    return pd.concat(frames, axis=1)


def break_even_ratio(losses: pd.DataFrame, *, candidate: str, baseline: str) -> float:
    """Breach cost at which ``candidate`` starts to beat ``baseline``.

    Writing ``t`` for the number of de-risking triggers and ``s`` for the
    breaches suffered, the two policies cost the same when

    ``ratio = (t_candidate - t_baseline) / (s_baseline - s_candidate)``.

    Below that ratio the extra false alarms outweigh the extra breaches caught;
    above it they do not.  Returns infinity when the candidate catches no more
    breaches, and zero when it catches more with fewer triggers.
    """

    if candidate not in losses.index or baseline not in losses.index:
        return float("nan")
    left, right = losses.loc[candidate], losses.loc[baseline]
    extra_triggers = float(
        left["trigger_rate"] * left["n_decisions"]
        - right["trigger_rate"] * right["n_decisions"]
    )
    extra_breaches_avoided = float(
        right["breaches_suffered"] - left["breaches_suffered"]
    )
    if extra_breaches_avoided <= 0.0:
        return float("inf")
    if extra_triggers <= 0.0:
        return 0.0
    return float(extra_triggers / extra_breaches_avoided)
