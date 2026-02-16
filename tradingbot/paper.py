from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from tradingbot.config import PipelineConfig
from tradingbot.data import load_ohlcv
from tradingbot.features import FEATURE_COLUMNS, add_features
from tradingbot.labels import triple_barrier_labels
from tradingbot.model import TrainedModel, train_classifier
from tradingbot.strategy import choose_signal, class_proba
from tradingbot.trend_filter import aggregate_mtf_bias, interval_to_minutes, parse_intervals, resample_ohlcv


def _interval_to_seconds(interval: str) -> int:
    unit = interval[-1]
    value = int(interval[:-1])
    if unit == "m":
        return value * 60
    if unit == "h":
        return value * 3600
    if unit == "d":
        return value * 86400
    raise ValueError(f"Unsupported interval: {interval}")


@dataclass
class Position:
    side: int
    entry_price: float
    qty_frac: float
    stop_price: float
    take_price: float
    entry_time: pd.Timestamp
    p_long: float
    p_short: float
    expected_edge: float


def run_paper_trading(
    cfg: PipelineConfig,
    loops: int,
    poll_seconds: int,
    retrain_every: int,
    out_dir: str,
) -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    trades_path = out_path / "paper_trades.csv"
    status_path = out_path / "paper_status.csv"

    if not trades_path.exists():
        with trades_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "time",
                    "event",
                    "side",
                    "price",
                    "qty_frac",
                    "p_long",
                    "p_short",
                    "net_ret",
                    "equity",
                ]
            )
    if not status_path.exists():
        with status_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "time",
                    "equity",
                    "daily_pnl",
                    "open_position",
                    "consecutive_losses",
                    "trades_today",
                    "cooldown",
                    "mtf_bias",
                    "mtf_score",
                    "mtf_count",
                ]
            )

    trained = _train_model(cfg)
    trend_intervals = [x for x in parse_intervals(cfg.trend_intervals) if x != cfg.interval]
    position: Optional[Position] = None
    loop_idx = 0
    bars_since_retrain = 0
    equity = 1.0
    daily_pnl = 0.0
    consecutive_losses = 0
    trades_today = 0
    cooldown_remaining = 0
    current_day = datetime.now(tz=timezone.utc).date()

    while loop_idx < loops:
        now_day = datetime.now(tz=timezone.utc).date()
        if now_day != current_day:
            current_day = now_day
            daily_pnl = 0.0
            consecutive_losses = 0
            trades_today = 0
            cooldown_remaining = 0

        raw = load_ohlcv(symbol=cfg.symbol, interval=cfg.interval, lookback_days=max(cfg.lookback_days, 30))
        feat = add_features(raw, atr_window=cfg.atr_window).dropna(subset=FEATURE_COLUMNS + ["atr"]).reset_index(drop=True)
        if len(feat) < 5:
            time.sleep(poll_seconds)
            continue

        # Use last fully closed candle (second last row).
        row = feat.iloc[-2]
        x = pd.DataFrame([row[FEATURE_COLUMNS].to_dict()])
        proba = trained.model.predict_proba(x)[0]
        p_long = class_proba(trained.classes, proba, 1)
        p_short = class_proba(trained.classes, proba, -1)
        px = float(row["close"])
        atr = float(row["atr"])
        trend = int(row["regime_trend"])
        ts = pd.Timestamp(row["open_time"])

        round_trip_cost = 2.0 * (cfg.fee_bps + cfg.slippage_bps) / 10000.0
        mtf_bias, mtf_score, mtf_count = _compute_mtf_bias(cfg, trend_intervals, raw)
        if cooldown_remaining > 0:
            cooldown_remaining -= 1

        day_blocked = (
            daily_pnl <= -cfg.daily_loss_limit
            or consecutive_losses >= cfg.max_consecutive_losses
            or trades_today >= cfg.max_trades_per_day
            or cooldown_remaining > 0
        )

        if position is None and not day_blocked and np.isfinite(atr) and atr > 0:
            allow_long = (trend == 1)
            allow_short = (trend == 0)
            if trend_intervals and mtf_count > 0:
                allow_long = allow_long and (mtf_bias == 1)
                allow_short = allow_short and (mtf_bias == -1)

            signal = choose_signal(
                cfg=cfg,
                p_long=p_long,
                p_short=p_short,
                allow_long=allow_long,
                allow_short=allow_short,
                price=px,
                atr=atr,
                round_trip_cost=round_trip_cost,
            )
            if signal is not None:
                side = signal.side
                stop_dist = signal.stop_dist
                take_dist = signal.take_dist
                stop_pct = stop_dist / px
                qty_frac = min(1.0, cfg.risk_per_trade / max(stop_pct, 1e-6)) * signal.size_scale
                position = Position(
                    side=side,
                    entry_price=px,
                    qty_frac=qty_frac,
                    stop_price=px - stop_dist if side == 1 else px + stop_dist,
                    take_price=px + take_dist if side == 1 else px - take_dist,
                    entry_time=ts,
                    p_long=p_long,
                    p_short=p_short,
                    expected_edge=signal.expected_edge,
                )
                trades_today += 1
                with trades_path.open("a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([ts.isoformat(), "OPEN", side, px, qty_frac, p_long, p_short, 0.0, equity])
                print(
                    f"[{ts.isoformat()}] OPEN side={side} px={px:.2f} size={qty_frac:.3f} "
                    f"pL={p_long:.3f} pS={p_short:.3f} edge={signal.expected_edge:.5f} "
                    f"mtf={mtf_bias}({mtf_score}/{max(mtf_count,1)})"
                )

        elif position is not None:
            hi = float(row["high"])
            lo = float(row["low"])
            exit_price = None
            if position.side == 1:
                if lo <= position.stop_price:
                    exit_price = position.stop_price
                elif hi >= position.take_price:
                    exit_price = position.take_price
            else:
                if hi >= position.stop_price:
                    exit_price = position.stop_price
                elif lo <= position.take_price:
                    exit_price = position.take_price

            if exit_price is not None:
                gross = position.side * ((exit_price - position.entry_price) / position.entry_price)
                net = position.qty_frac * (gross - round_trip_cost)
                equity *= 1.0 + net
                daily_pnl += net
                if net < 0:
                    consecutive_losses += 1
                    cooldown_remaining = cfg.cooldown_bars_after_loss
                else:
                    consecutive_losses = 0
                with trades_path.open("a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(
                        [
                            ts.isoformat(),
                            "CLOSE",
                            position.side,
                            exit_price,
                            position.qty_frac,
                            position.p_long,
                            position.p_short,
                            net,
                            equity,
                        ]
                    )
                print(f"[{ts.isoformat()}] CLOSE side={position.side} px={exit_price:.2f} net={net:.5f} equity={equity:.5f}")
                position = None

        with status_path.open("a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    ts.isoformat(),
                    equity,
                    daily_pnl,
                    int(position is not None),
                    consecutive_losses,
                    trades_today,
                    cooldown_remaining,
                    mtf_bias,
                    mtf_score,
                    mtf_count,
                ]
            )
        print(
            f"[{ts.isoformat()}] LOOP {loop_idx + 1}/{loops} equity={equity:.5f} "
            f"day_pnl={daily_pnl:.5f} open={int(position is not None)} "
            f"trades={trades_today} cd={cooldown_remaining} mtf={mtf_bias}({mtf_score}/{mtf_count})"
        )

        bars_since_retrain += 1
        if bars_since_retrain >= retrain_every:
            trained = _train_model(cfg)
            bars_since_retrain = 0

        loop_idx += 1
        time.sleep(max(1, poll_seconds))


def default_poll_seconds(interval: str) -> int:
    return max(10, _interval_to_seconds(interval) // 3)


def _compute_mtf_bias(cfg: PipelineConfig, intervals: list[str], base_raw: pd.DataFrame) -> tuple[int, int, int]:
    if not intervals:
        return 0, 0, 0

    base_minutes = interval_to_minutes(cfg.interval)

    def _loader(interval: str) -> Optional[int]:
        target_minutes = interval_to_minutes(interval)
        tf_raw: Optional[pd.DataFrame] = None
        if (
            base_minutes is not None
            and target_minutes is not None
            and target_minutes >= base_minutes
            and (target_minutes % base_minutes == 0)
        ):
            tf_raw = resample_ohlcv(base_raw, interval)
        if tf_raw is None:
            tf_raw = load_ohlcv(symbol=cfg.symbol, interval=interval, lookback_days=max(1, cfg.trend_lookback_days))
        feat = add_features(tf_raw, atr_window=cfg.atr_window).dropna(subset=["regime_trend"]).reset_index(drop=True)
        if len(feat) < 2:
            return None
        return int(feat.iloc[-2]["regime_trend"])

    return aggregate_mtf_bias(intervals, _loader, cfg.trend_required)


def _train_model(cfg: PipelineConfig) -> TrainedModel:
    raw = load_ohlcv(symbol=cfg.symbol, interval=cfg.interval, lookback_days=cfg.lookback_days)
    feat = add_features(raw, atr_window=cfg.atr_window)
    feat["label"] = triple_barrier_labels(
        feat,
        horizon=cfg.barrier_horizon,
        up_atr_mult=cfg.label_up_atr_mult,
        down_atr_mult=cfg.label_down_atr_mult,
    )
    feat = feat.dropna(subset=FEATURE_COLUMNS + ["label"]).reset_index(drop=True)
    x = feat[FEATURE_COLUMNS]
    y = feat["label"].astype(int)
    return train_classifier(x, y)
