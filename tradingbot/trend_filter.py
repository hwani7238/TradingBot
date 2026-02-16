from __future__ import annotations

import pandas as pd
from typing import Callable, Optional


def parse_intervals(csv_value: str) -> list[str]:
    if not csv_value:
        return []
    out: list[str] = []
    seen = set()
    for raw in csv_value.split(","):
        item = raw.strip()
        if not item or item in seen:
            continue
        out.append(item)
        seen.add(item)
    return out


def interval_to_minutes(interval: str) -> Optional[int]:
    if not interval:
        return None
    unit = interval[-1].lower()
    try:
        value = int(interval[:-1])
    except ValueError:
        return None
    if value <= 0:
        return None
    if unit == "m":
        return value
    if unit == "h":
        return value * 60
    if unit == "d":
        return value * 1440
    return None


def resample_ohlcv(df: pd.DataFrame, target_interval: str) -> Optional[pd.DataFrame]:
    minutes = interval_to_minutes(target_interval)
    if minutes is None:
        return None
    if df.empty:
        return None
    base = df.copy()
    if "open_time" not in base.columns:
        return None
    base["open_time"] = pd.to_datetime(base["open_time"], utc=True)
    base = base.set_index("open_time").sort_index()
    agg = (
        base.resample(f"{minutes}min", label="left", closed="left")
        .agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            }
        )
        .dropna()
        .reset_index()
    )
    if agg.empty:
        return None
    return agg


def aggregate_mtf_bias(
    intervals: list[str],
    trend_loader: Callable[[str], Optional[int]],
    required: int,
) -> tuple[int, int, int]:
    if not intervals:
        return 0, 0, 0

    votes = []
    for interval in intervals:
        trend = trend_loader(interval)
        if trend is None:
            continue
        votes.append(1 if int(trend) == 1 else -1)

    if not votes:
        return 0, 0, 0

    score = sum(votes)
    needed = max(1, min(required, len(votes)))
    if score >= needed:
        return 1, score, len(votes)
    if score <= -needed:
        return -1, score, len(votes)
    return 0, score, len(votes)
