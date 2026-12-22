"""Trading-calendar helpers for the roll and signal schedules."""

from __future__ import annotations

import pandas as pd


def monthly_expiries(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Third-Friday expiries mapped onto the supplied trading calendar.

    The expiry is always the nominal third Friday, or the last session *before*
    it when that day is not a session -- Good Friday is the recurring case.  It
    is never the following Friday: counting the sessions that happen to be
    Fridays would silently move an April expiry a week later in exactly the
    years when Good Friday falls on the sixteenth.
    """

    dates: list[pd.Timestamp] = []
    frame = index.to_series()
    for _, group in frame.groupby([index.year, index.month]):
        sessions = pd.DatetimeIndex(group.index)
        nominal = _nominal_third_friday(sessions[0])
        eligible = sessions[sessions <= nominal]
        if len(eligible):
            dates.append(eligible[-1])
    return pd.DatetimeIndex(sorted(set(dates)))


def _nominal_third_friday(any_day_in_month: pd.Timestamp) -> pd.Timestamp:
    first = pd.Timestamp(
        year=any_day_in_month.year, month=any_day_in_month.month, day=1
    )
    offset = (4 - first.weekday()) % 7
    return first + pd.Timedelta(days=offset + 14)


def weekly_sessions(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last session of each calendar week."""

    frame = index.to_series()
    iso = index.isocalendar()
    keys = list(zip(iso["year"].to_numpy(), iso["week"].to_numpy()))
    last: dict[tuple[int, int], pd.Timestamp] = {}
    for key, day in zip(keys, frame.index):
        last[key] = day
    return pd.DatetimeIndex(sorted(last.values()))
