from __future__ import annotations

from dataclasses import asdict
from typing import Dict

import numpy as np
import pandas as pd

from tradingbot.backtest import run_backtest
from tradingbot.config import PipelineConfig
from tradingbot.data import load_ohlcv
from tradingbot.features import FEATURE_COLUMNS, add_features
from tradingbot.labels import triple_barrier_labels
from tradingbot.model import evaluate, predict_proba, train_classifier


def _split_train_test_by_days(df: pd.DataFrame, train_days: int, test_days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    latest = df["open_time"].max()
    test_start = latest - pd.Timedelta(days=test_days)
    train_start = test_start - pd.Timedelta(days=train_days)
    train_df = df[(df["open_time"] >= train_start) & (df["open_time"] < test_start)].copy()
    test_df = df[df["open_time"] >= test_start].copy()
    if train_df.empty or test_df.empty:
        raise RuntimeError("Train/test split is empty. Increase lookback period.")
    return train_df, test_df


def run_pipeline(cfg: PipelineConfig) -> Dict[str, object]:
    raw = load_ohlcv(symbol=cfg.symbol, interval=cfg.interval, lookback_days=cfg.lookback_days)
    feat = add_features(raw, atr_window=cfg.atr_window)
    feat["label"] = triple_barrier_labels(
        feat,
        horizon=cfg.barrier_horizon,
        up_atr_mult=cfg.label_up_atr_mult,
        down_atr_mult=cfg.label_down_atr_mult,
    )
    feat = feat.dropna(subset=FEATURE_COLUMNS + ["label", "atr"]).reset_index(drop=True)

    train_df, test_df = _split_train_test_by_days(feat, cfg.train_days, cfg.test_days)
    x_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["label"].astype(int)
    x_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["label"].astype(int)

    trained = train_classifier(x_train, y_train)
    test_pred = trained.model.predict(x_test)
    cls_report = evaluate(y_test, test_pred)

    x_all = feat[FEATURE_COLUMNS]
    classes, proba_all = predict_proba(trained, x_all)

    bt = run_backtest(
        df=feat,
        classes=classes,
        proba=proba_all,
        cfg=cfg,
    )

    out = {
        "config": asdict(cfg),
        "rows": int(len(feat)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "label_distribution": y_train.value_counts().to_dict(),
        "classification_report": cls_report,
        "backtest_summary": bt.summary,
        "trades_preview": bt.trades.head(10).to_dict(orient="records"),
    }
    if not np.isfinite(out["backtest_summary"]["profit_factor"]):
        out["backtest_summary"]["profit_factor"] = 999.0
    return out
