from __future__ import annotations

import numpy as np
import pandas as pd


def _rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    avg_gain = up.ewm(alpha=1 / window, adjust=False).mean()
    avg_loss = down.ewm(alpha=1 / window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift(1)).abs()
    low_close = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / window, adjust=False).mean()


def add_features(df: pd.DataFrame, atr_window: int = 14) -> pd.DataFrame:
    out = df.copy()
    out["ret_1"] = np.log(out["close"] / out["close"].shift(1))
    out["ret_5"] = np.log(out["close"] / out["close"].shift(5))
    out["vol_20"] = out["ret_1"].rolling(20).std()
    vol_ma20 = out["volume"].rolling(20).mean()
    vol_std20 = out["volume"].rolling(20).std()
    out["volume_z20"] = (out["volume"] - vol_ma20) / vol_std20.replace(0, np.nan)
    out["rel_volume_20"] = out["volume"] / vol_ma20.replace(0, np.nan)
    out["dollar_volume"] = out["close"] * out["volume"]
    dv_ratio = out["dollar_volume"] / out["dollar_volume"].shift(1).replace(0, np.nan)
    out["dv_log_1"] = np.log(dv_ratio.replace([np.inf, -np.inf], np.nan))
    out["dv_log_1"] = out["dv_log_1"].fillna(0.0)
    out["vol_ema_fast"] = out["volume"].ewm(span=12, adjust=False).mean()
    out["vol_ema_slow"] = out["volume"].ewm(span=26, adjust=False).mean()
    out["vol_trend"] = (out["vol_ema_fast"] - out["vol_ema_slow"]) / out["vol_ema_slow"].replace(0, np.nan)
    out["ema_fast"] = out["close"].ewm(span=12, adjust=False).mean()
    out["ema_slow"] = out["close"].ewm(span=26, adjust=False).mean()
    out["ema_diff"] = (out["ema_fast"] - out["ema_slow"]) / out["close"]
    # MA7 is used by live reversal/switch logic.
    out["ma7"] = out["close"].rolling(7).mean()
    out["ma7_dist"] = (out["close"] - out["ma7"]) / out["close"]
    out["rsi_14"] = _rsi(out["close"], 14) / 100.0
    out["atr"] = _atr(out, atr_window)
    out["atr_pct"] = out["atr"] / out["close"]
    out["regime_trend"] = (out["ema_fast"] > out["ema_slow"]).astype(int)
    return out


FEATURE_COLUMNS = [
    "ret_1",
    "ret_5",
    "vol_20",
    "volume_z20",
    "rel_volume_20",
    "dv_log_1",
    "vol_trend",
    "ema_diff",
    "rsi_14",
    "atr_pct",
    "regime_trend",
]
