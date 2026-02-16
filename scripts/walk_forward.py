from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tradingbot.backtest import run_backtest
from tradingbot.config import PipelineConfig
from tradingbot.data import load_ohlcv
from tradingbot.features import FEATURE_COLUMNS, add_features
from tradingbot.labels import triple_barrier_labels
from tradingbot.model import train_classifier


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Rolling walk-forward backtest")
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--interval", default="1m")
    p.add_argument("--lookback-days", type=int, default=60)
    p.add_argument("--train-days", type=int, default=20)
    p.add_argument("--test-days", type=int, default=5)
    p.add_argument("--step-days", type=int, default=2)
    p.add_argument("--windows", type=int, default=10)
    p.add_argument("--out-dir", default="artifacts")
    p.add_argument("--long-threshold", type=float, default=0.5)
    p.add_argument("--short-threshold", type=float, default=0.5)
    p.add_argument("--min-prob-gap", type=float, default=0.0)
    p.add_argument("--min-expected-edge", type=float, default=0.0)
    p.add_argument("--stop-atr-mult", type=float, default=1.2)
    p.add_argument("--take-atr-mult", type=float, default=2.0)
    return p


def main() -> None:
    args = build_parser().parse_args()
    cfg = PipelineConfig(
        symbol=args.symbol,
        interval=args.interval,
        lookback_days=args.lookback_days,
        train_days=args.train_days,
        test_days=args.test_days,
        long_threshold=args.long_threshold,
        short_threshold=args.short_threshold,
        min_prob_gap=args.min_prob_gap,
        min_expected_edge=args.min_expected_edge,
        stop_atr_mult=args.stop_atr_mult,
        take_atr_mult=args.take_atr_mult,
    )

    raw = load_ohlcv(symbol=cfg.symbol, interval=cfg.interval, lookback_days=cfg.lookback_days)
    feat = add_features(raw, atr_window=cfg.atr_window)
    feat["label"] = triple_barrier_labels(
        feat,
        horizon=cfg.barrier_horizon,
        up_atr_mult=cfg.label_up_atr_mult,
        down_atr_mult=cfg.label_down_atr_mult,
    )
    feat = feat.dropna(subset=FEATURE_COLUMNS + ["label", "atr"]).reset_index(drop=True)
    if len(feat) < 200:
        raise RuntimeError("Not enough rows for walk-forward. Increase --lookback-days.")

    latest = pd.Timestamp(feat["open_time"].max())
    rows: list[dict] = []
    for w in range(max(1, args.windows)):
        test_end = latest - pd.Timedelta(days=w * args.step_days)
        test_start = test_end - pd.Timedelta(days=args.test_days)
        train_start = test_start - pd.Timedelta(days=args.train_days)

        train_df = feat[(feat["open_time"] >= train_start) & (feat["open_time"] < test_start)].copy()
        test_df = feat[(feat["open_time"] >= test_start) & (feat["open_time"] < test_end)].copy()
        if len(train_df) < 100 or len(test_df) < max(50, cfg.barrier_horizon + 5):
            continue

        model = train_classifier(train_df[FEATURE_COLUMNS], train_df["label"].astype(int))
        proba_test = model.model.predict_proba(test_df[FEATURE_COLUMNS])
        bt = run_backtest(test_df, model.classes, proba_test, cfg)
        summary = bt.summary
        rows.append(
            {
                "window": w + 1,
                "train_start": pd.Timestamp(train_start).isoformat(),
                "train_end": pd.Timestamp(test_start).isoformat(),
                "test_start": pd.Timestamp(test_start).isoformat(),
                "test_end": pd.Timestamp(test_end).isoformat(),
                "train_rows": int(len(train_df)),
                "test_rows": int(len(test_df)),
                "num_trades": float(summary.get("num_trades", 0.0)),
                "total_return": float(summary.get("total_return", 0.0)),
                "max_drawdown": float(summary.get("max_drawdown", 0.0)),
                "win_rate": float(summary.get("win_rate", 0.0)),
                "profit_factor": float(summary.get("profit_factor", 0.0)),
            }
        )

    if not rows:
        raise RuntimeError("No valid windows produced. Increase --lookback-days or reduce windows.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).sort_values("test_start").reset_index(drop=True)
    csv_path = out_dir / "walkforward_summary.csv"
    json_path = out_dir / "walkforward_summary.json"
    df.to_csv(csv_path, index=False)

    agg = {
        "windows": int(len(df)),
        "avg_total_return": float(df["total_return"].mean()),
        "median_total_return": float(df["total_return"].median()),
        "avg_max_drawdown": float(df["max_drawdown"].mean()),
        "avg_win_rate": float(df["win_rate"].mean()),
        "avg_num_trades": float(df["num_trades"].mean()),
        "profitable_windows": int((df["total_return"] > 0).sum()),
    }
    out = {"config": vars(args), "aggregate": agg, "windows": df.to_dict(orient="records")}
    with json_path.open("w") as f:
        json.dump(out, f, indent=2)

    print(json.dumps({"csv": str(csv_path), "json": str(json_path), "aggregate": agg}, indent=2))


if __name__ == "__main__":
    main()
