from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import List

import pandas as pd
import requests


BASE_URL = "https://fapi.binance.com/fapi/v1/klines"


def _to_ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def fetch_klines(symbol: str, interval: str, start_ms: int, end_ms: int, limit: int = 1500) -> List[list]:
    rows: List[list] = []
    cursor = start_ms

    while cursor < end_ms:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": cursor,
            "endTime": end_ms,
            "limit": limit,
        }
        resp = requests.get(BASE_URL, params=params, timeout=15)
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        rows.extend(batch)
        last_open_time = int(batch[-1][0])
        cursor = last_open_time + 1
        if len(batch) < limit:
            break
    return rows


def load_ohlcv(symbol: str, interval: str, lookback_days: int) -> pd.DataFrame:
    end = datetime.now(tz=timezone.utc)
    start = end - timedelta(days=lookback_days)
    rows = fetch_klines(symbol, interval, _to_ms(start), _to_ms(end))
    if not rows:
        raise RuntimeError("No kline data fetched from Binance.")

    cols = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_time",
        "quote_asset_volume",
        "num_trades",
        "taker_buy_base",
        "taker_buy_quote",
        "ignore",
    ]
    df = pd.DataFrame(rows, columns=cols)
    numeric_cols = ["open", "high", "low", "close", "volume"]
    df[numeric_cols] = df[numeric_cols].astype(float)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    return df[["open_time", "open", "high", "low", "close", "volume"]].sort_values("open_time").reset_index(drop=True)
