from __future__ import annotations

import numpy as np
import pandas as pd


def triple_barrier_labels(
    df: pd.DataFrame,
    horizon: int,
    up_atr_mult: float,
    down_atr_mult: float,
) -> pd.Series:
    labels = np.zeros(len(df), dtype=int)
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    atr = df["atr"].values

    for i in range(len(df) - horizon):
        if np.isnan(atr[i]) or atr[i] <= 0:
            continue
        up = close[i] + up_atr_mult * atr[i]
        dn = close[i] - down_atr_mult * atr[i]
        end = min(i + horizon, len(df) - 1)

        hit = 0
        for j in range(i + 1, end + 1):
            if high[j] >= up:
                hit = 1
                break
            if low[j] <= dn:
                hit = -1
                break

        if hit == 0:
            ret = (close[end] - close[i]) / close[i]
            if ret > 0:
                hit = 1
            elif ret < 0:
                hit = -1
        labels[i] = hit

    return pd.Series(labels, index=df.index, name="label")
