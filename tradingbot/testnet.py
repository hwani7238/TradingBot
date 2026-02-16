from __future__ import annotations

import csv
import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from tradingbot.adaptive import adapt_from_recent, reward_from_trade_ret
from tradingbot.binance_client import BinanceFuturesClient, ceil_to_step, format_to_precision, round_to_step
from tradingbot.config import PipelineConfig
from tradingbot.data import load_ohlcv as load_mainnet_ohlcv
from tradingbot.features import FEATURE_COLUMNS, add_features
from tradingbot.labels import triple_barrier_labels
from tradingbot.model import TrainedModel, train_classifier
from tradingbot.scoring import single_trade_grade
from tradingbot.strategy import choose_signal, class_proba
from tradingbot.telegram_notify import send_telegram_message
from tradingbot.trend_filter import aggregate_mtf_bias, interval_to_minutes, parse_intervals, resample_ohlcv


def _to_ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def _load_ohlcv(client: BinanceFuturesClient, symbol: str, interval: str, lookback_days: int) -> pd.DataFrame:
    end = datetime.now(tz=timezone.utc)
    start = end - timedelta(days=lookback_days)
    rows = []
    cursor = _to_ms(start)
    end_ms = _to_ms(end)

    while cursor < end_ms:
        batch = client.klines(symbol, interval, start_time=cursor, end_time=end_ms, limit=1500)
        if not batch:
            break
        rows.extend(batch)
        last_open = int(batch[-1][0])
        cursor = last_open + 1
        if len(batch) < 1500:
            break

    if not rows:
        raise RuntimeError("No kline data fetched from Binance testnet.")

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


def _load_recent_ohlcv(client: BinanceFuturesClient, symbol: str, interval: str, limit: int = 800) -> pd.DataFrame:
    rows = client.klines(symbol, interval, limit=limit)
    if not rows:
        raise RuntimeError("No recent kline data fetched from Binance testnet.")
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


def _train_model(client: BinanceFuturesClient, cfg: PipelineConfig) -> TrainedModel:
    raw = _load_ohlcv(client, symbol=cfg.symbol, interval=cfg.interval, lookback_days=cfg.lookback_days)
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
    if y.nunique() < 2:
        raise RuntimeError("Training labels have <2 classes. Increase lookback-days or adjust label params.")
    return train_classifier(x, y)


def _order_prices(
    side_signal: int,
    price: float,
    stop_dist: float,
    take_dist: float,
    tick_size: float,
) -> tuple[float, float]:
    raw_stop = price - stop_dist if side_signal == 1 else price + stop_dist
    raw_take = price + take_dist if side_signal == 1 else price - take_dist

    if tick_size > 0:
        if side_signal == 1:
            stop = round_to_step(raw_stop, tick_size)
            take = round_to_step(raw_take, tick_size)
        else:
            stop = ceil_to_step(raw_stop, tick_size)
            take = ceil_to_step(raw_take, tick_size)
    else:
        stop = raw_stop
        take = raw_take
    return float(stop), float(take)


def _append_daily_report(
    report_path: Path,
    *,
    day: date,
    symbol: str,
    interval: str,
    start_balance: float,
    end_balance: float,
    trades: int,
    wins: int,
    losses: int,
    avg_trade_return: float,
    total_trade_return: float,
) -> None:
    if not report_path.exists():
        with report_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "day_utc",
                    "symbol",
                    "interval",
                    "start_balance",
                    "end_balance",
                    "day_return",
                    "trades",
                    "wins",
                    "losses",
                    "win_rate",
                    "avg_trade_return",
                    "total_trade_return",
                ]
            )
    day_return = (end_balance - start_balance) / max(start_balance, 1e-9)
    win_rate = (wins / max(trades, 1)) if trades > 0 else 0.0
    with report_path.open("a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                day.isoformat(),
                symbol,
                interval,
                start_balance,
                end_balance,
                day_return,
                trades,
                wins,
                losses,
                win_rate,
                avg_trade_return,
                total_trade_return,
            ]
        )


def _has_protection_orders(client: BinanceFuturesClient, symbol: str) -> bool:
    try:
        orders = client.open_orders(symbol)
    except Exception:
        return False
    if not isinstance(orders, list):
        return False
    count = 0
    for o in orders:
        t = str(o.get("type", ""))
        cp = str(o.get("closePosition", "false")).lower()
        if t in {"STOP_MARKET", "TAKE_PROFIT_MARKET"} and cp == "true":
            count += 1
    return count >= 2


def _place_protection_orders(
    client: BinanceFuturesClient,
    *,
    symbol: str,
    side_signal: int,
    mark: float,
    atr: float,
    stop_atr_mult: float,
    take_atr_mult: float,
    tick_size: float,
    price_precision: int,
) -> tuple[float, float]:
    stop_price, take_price = _order_prices(
        side_signal=side_signal,
        price=mark,
        stop_dist=stop_atr_mult * atr,
        take_dist=take_atr_mult * atr,
        tick_size=tick_size,
    )
    exit_side = "SELL" if side_signal == 1 else "BUY"
    stop_str = format_to_precision(stop_price, price_precision)
    take_str = format_to_precision(take_price, price_precision)
    client.create_close_order(
        symbol,
        exit_side,
        order_type="STOP_MARKET",
        stop_price=float(stop_str),
    )
    client.create_close_order(
        symbol,
        exit_side,
        order_type="TAKE_PROFIT_MARKET",
        stop_price=float(take_str),
    )
    return float(stop_price), float(take_price)


def run_testnet_trading(
    cfg: PipelineConfig,
    *,
    api_key: str,
    api_secret: str,
    loops: int,
    poll_seconds: int,
    retrain_every: int,
    out_dir: str,
    notional_usdt: float,
    leverage: int,
) -> None:
    client = BinanceFuturesClient(api_key=api_key, api_secret=api_secret, testnet=True)
    rules = client.symbol_rules(cfg.symbol)
    if leverage > 0:
        client.set_leverage(cfg.symbol, leverage)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    trades_path = out_path / "testnet_trades.csv"
    status_path = out_path / "testnet_status.csv"
    daily_report_path = out_path / "testnet_daily_report.csv"
    training_trades_path = out_path / "training_trades.csv"
    training_trades_enriched_path = out_path / "training_trades_enriched.csv"
    trade_path_log_path = out_path / "trade_path_log.csv"

    if not trades_path.exists():
        with trades_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "time",
                    "event",
                    "side_signal",
                    "qty",
                    "price",
                    "p_long",
                    "p_short",
                    "balance",
                    "daily_pnl",
                    "note",
                ]
            )
    if not status_path.exists():
        with status_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "time",
                    "balance",
                    "daily_pnl",
                    "position_amt",
                    "consecutive_losses",
                    "blocked",
                    "trades_today",
                    "cooldown",
                    "recovery_level",
                    "mtf_bias",
                    "mtf_score",
                    "mtf_count",
                ]
            )
    if not daily_report_path.exists():
        with daily_report_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "day_utc",
                    "symbol",
                    "interval",
                    "start_balance",
                    "end_balance",
                    "day_return",
                    "trades",
                    "wins",
                    "losses",
                    "win_rate",
                    "avg_trade_return",
                    "total_trade_return",
                ]
            )
    if not training_trades_path.exists():
        with training_trades_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "entry_time",
                    "exit_time",
                    "side_signal",
                    "entry_qty",
                    "entry_price",
                    "exit_price",
                    "balance_before",
                    "balance_after",
                    "trade_ret",
                    "close_reason",
                    "entry_slippage_bps",
                    "exit_slippage_bps",
                    "mfe_pct",
                    "mae_pct",
                    "hold_bars",
                    "p_long_entry",
                    "p_short_entry",
                    "expected_edge_entry",
                    "size_scale_entry",
                    "atr_entry",
                    "regime_entry",
                    *FEATURE_COLUMNS,
                ]
            )
    if not training_trades_enriched_path.exists():
        with training_trades_enriched_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "entry_time",
                    "exit_time",
                    "side_signal",
                    "entry_qty",
                    "entry_price",
                    "exit_price",
                    "exit_ref_price",
                    "balance_before",
                    "balance_after",
                    "trade_ret",
                    "close_reason",
                    "entry_slippage_bps",
                    "exit_slippage_bps",
                    "mfe_pct",
                    "mae_pct",
                    "hold_bars",
                    "p_long_entry",
                    "p_short_entry",
                    "expected_edge_entry",
                    "size_scale_entry",
                    "atr_entry",
                    "regime_entry",
                    *FEATURE_COLUMNS,
                ]
            )
    if not trade_path_log_path.exists():
        with trade_path_log_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "entry_time",
                    "bar_time",
                    "side_signal",
                    "entry_price",
                    "bar_high",
                    "bar_low",
                    "bar_close",
                    "stop_price",
                    "take_price",
                    "mfe_pct",
                    "mae_pct",
                    "unrealized_pct",
                    "hold_bars",
                    "p_long",
                    "p_short",
                    "atr",
                ]
            )

    trained = _train_model(client, cfg)
    trend_intervals = [x for x in parse_intervals(cfg.trend_intervals) if x != cfg.interval]
    bars_since_retrain = 0
    closed_trades_since_retrain = 0
    force_retrain = False
    loop_idx = 0
    open_balance: Optional[float] = None
    open_side_signal: Optional[int] = None
    consecutive_losses = 0
    trades_today = 0
    cooldown_remaining = 0
    recent_trade_returns: list[float] = []
    recent_trade_rewards: list[float] = []
    recent_trade_points: list[tuple[pd.Timestamp, float]] = []
    recent_reward_points: list[tuple[pd.Timestamp, float]] = []
    notional_scale = 1.0
    recovery_level = 0
    degrade_level = 0
    pyramid_adds = 0
    averaging_adds = 0
    last_pyramid_ts: Optional[pd.Timestamp] = None
    last_averaging_ts: Optional[pd.Timestamp] = None
    last_conf_reduce_ts: Optional[pd.Timestamp] = None
    last_open_ts: Optional[pd.Timestamp] = None
    last_close_ts: Optional[pd.Timestamp] = None
    partial_taken = False
    trail_anchor_price: Optional[float] = None
    last_trail_stop: Optional[float] = None
    last_trail_ts: Optional[pd.Timestamp] = None
    peak_unrealized_ratio: Optional[float] = None
    ma7_flip_bars = 0
    day = datetime.now(tz=timezone.utc).date()
    day_start_balance = client.usdt_balance()
    day_closed_trades = 0
    day_wins = 0
    day_losses = 0
    day_trade_return_sum = 0.0
    open_trade_meta: Optional[dict] = None
    pending_close_reason: Optional[str] = None
    pending_close_ref_price: Optional[float] = None
    telegram_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    telegram_chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()

    while loop_idx < loops:
        try:
            now = datetime.now(tz=timezone.utc)
            if now.date() != day:
                prev_day_end_balance = client.usdt_balance()
                avg_trade_return = day_trade_return_sum / max(day_closed_trades, 1)
                _append_daily_report(
                    daily_report_path,
                    day=day,
                    symbol=cfg.symbol,
                    interval=cfg.interval,
                    start_balance=day_start_balance,
                    end_balance=prev_day_end_balance,
                    trades=day_closed_trades,
                    wins=day_wins,
                    losses=day_losses,
                    avg_trade_return=avg_trade_return if day_closed_trades > 0 else 0.0,
                    total_trade_return=day_trade_return_sum,
                )
                day = now.date()
                day_start_balance = prev_day_end_balance
                consecutive_losses = 0
                trades_today = 0
                cooldown_remaining = 0
                recovery_level = 0
                day_closed_trades = 0
                day_wins = 0
                day_losses = 0
                day_trade_return_sum = 0.0

            balance = client.usdt_balance()
            daily_pnl = (balance - day_start_balance) / max(day_start_balance, 1e-9)

            raw = _load_recent_ohlcv(client, symbol=cfg.symbol, interval=cfg.interval, limit=900)
            feat = add_features(raw, atr_window=cfg.atr_window).dropna(subset=FEATURE_COLUMNS + ["atr"]).reset_index(drop=True)
            if len(feat) < 5:
                time.sleep(max(1, poll_seconds))
                continue

            row = feat.iloc[-2]
            x = pd.DataFrame([row[FEATURE_COLUMNS].to_dict()])
            proba = trained.model.predict_proba(x)[0]
            p_long = class_proba(trained.classes, proba, 1)
            p_short = class_proba(trained.classes, proba, -1)
            px = float(row["close"])
            atr = float(row["atr"])
            ma7 = float(row["ma7"]) if ("ma7" in row and np.isfinite(row["ma7"])) else px
            trend = int(row["regime_trend"])
            ts = pd.Timestamp(row["open_time"])
            mtf_bias, mtf_score, mtf_count = _compute_mtf_bias(client, cfg, trend_intervals, raw)

            pos = client.position_risk(cfg.symbol)
            position_amt = float(pos.get("positionAmt", 0.0))
            has_position = abs(position_amt) > 1e-10
            if not has_position:
                ma7_flip_bars = 0
            if has_position:
                # Recover side tracking after restarts; position side comes from exchange.
                open_side_signal = 1 if position_amt > 0 else -1
                if open_balance is None:
                    open_balance = balance
                if trail_anchor_price is None:
                    try:
                        trail_anchor_price = client.mark_price(cfg.symbol)
                    except Exception:
                        trail_anchor_price = px
                if open_trade_meta is None:
                    recovered_entry = float(pos.get("entryPrice", 0.0) or 0.0)
                    recovered_conf = p_long if open_side_signal == 1 else p_short
                    recovered_gap = (p_long - p_short) if open_side_signal == 1 else (p_short - p_long)
                    open_trade_meta = {
                        "entry_time": ts.isoformat(),
                        "entry_qty": abs(position_amt),
                        "entry_price": recovered_entry if recovered_entry > 0 else px,
                        "stop_price": None,
                        "take_price": None,
                        "entry_slippage_bps": 0.0,
                        "mfe_pct": 0.0,
                        "mae_pct": 0.0,
                        "hold_bars": 0,
                        "metrics_last_ts": None,
                        "balance_before": open_balance,
                        "p_long_entry": p_long,
                        "p_short_entry": p_short,
                        "expected_edge_entry": 0.0,
                        "size_scale_entry": 1.0,
                        "atr_entry": atr,
                        "regime_entry": trend,
                        "conf_entry": recovered_conf,
                        "conf_peak": recovered_conf,
                        "conf_gap_entry": recovered_gap,
                        "recovery_level_entry": recovery_level,
                        "recovery_factor_entry": 1.0,
                        "recovery_applied_entry": 0,
                    }
                    for c in FEATURE_COLUMNS:
                        open_trade_meta[c] = float(row[c]) if np.isfinite(row[c]) else np.nan
                if open_trade_meta is not None:
                    try:
                        entry_px = float(open_trade_meta.get("entry_price", 0.0) or 0.0)
                        if entry_px <= 0:
                            recovered_entry = float(pos.get("entryPrice", 0.0) or 0.0)
                            if recovered_entry > 0:
                                entry_px = recovered_entry
                                open_trade_meta["entry_price"] = recovered_entry
                        if entry_px > 0:
                            if open_side_signal == 1:
                                fav = (float(row["high"]) - entry_px) / entry_px
                                adv = (float(row["low"]) - entry_px) / entry_px
                                unrealized_pct = (float(row["close"]) - entry_px) / entry_px
                            else:
                                fav = (entry_px - float(row["low"])) / entry_px
                                adv = (entry_px - float(row["high"])) / entry_px
                                unrealized_pct = (entry_px - float(row["close"])) / entry_px
                            if peak_unrealized_ratio is None:
                                peak_unrealized_ratio = float(unrealized_pct)
                            else:
                                peak_unrealized_ratio = max(float(peak_unrealized_ratio), float(unrealized_pct))
                            open_trade_meta["peak_unrealized_ratio"] = float(peak_unrealized_ratio)
                            open_trade_meta["mfe_pct"] = max(float(open_trade_meta.get("mfe_pct", 0.0) or 0.0), float(fav))
                            open_trade_meta["mae_pct"] = min(float(open_trade_meta.get("mae_pct", 0.0) or 0.0), float(adv))
                            last_ts = open_trade_meta.get("metrics_last_ts")
                            if last_ts != ts.isoformat():
                                open_trade_meta["hold_bars"] = int(open_trade_meta.get("hold_bars", 0) or 0) + 1
                                open_trade_meta["metrics_last_ts"] = ts.isoformat()
                                try:
                                    with trade_path_log_path.open("a", newline="") as pf:
                                        pwr = csv.writer(pf)
                                        pwr.writerow(
                                            [
                                                open_trade_meta.get("entry_time"),
                                                ts.isoformat(),
                                                open_side_signal,
                                                entry_px,
                                                float(row["high"]),
                                                float(row["low"]),
                                                float(row["close"]),
                                                open_trade_meta.get("stop_price"),
                                                open_trade_meta.get("take_price"),
                                                float(open_trade_meta.get("mfe_pct", 0.0) or 0.0),
                                                float(open_trade_meta.get("mae_pct", 0.0) or 0.0),
                                                float(unrealized_pct),
                                                int(open_trade_meta.get("hold_bars", 0) or 0),
                                                float(p_long),
                                                float(p_short),
                                                float(atr),
                                            ]
                                        )
                                except Exception:
                                    pass
                    except Exception:
                        pass
        except Exception as exc:
            err_ts = datetime.now(tz=timezone.utc).isoformat()
            with trades_path.open("a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([err_ts, "WARN", 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, f"loop_error={exc}"])
            print(f"[{err_ts}] WARN loop_error={exc}")
            time.sleep(max(5, poll_seconds))
            continue

        if not has_position and open_balance is not None and open_side_signal is not None:
            trade_ret = (balance - open_balance) / max(open_balance, 1e-9)
            close_reason = pending_close_reason or "protect_or_manual"
            # Infer passive close cause when exchange closed the position via protection orders.
            if close_reason == "protect_or_manual" and open_trade_meta is not None:
                stop_hint = open_trade_meta.get("stop_price")
                take_hint = open_trade_meta.get("take_price")
                try:
                    stop_hint = float(stop_hint) if stop_hint is not None else None
                    take_hint = float(take_hint) if take_hint is not None else None
                except Exception:
                    stop_hint, take_hint = None, None
                if np.isfinite(px):
                    tol = max(2.0 * rules.tick_size, 0.12 * atr)
                    if open_side_signal == 1:
                        if stop_hint is not None and abs(px - stop_hint) <= tol:
                            close_reason = "stop_loss_hit"
                        elif take_hint is not None and abs(px - take_hint) <= tol:
                            close_reason = "take_profit_hit"
                    else:
                        if stop_hint is not None and abs(px - stop_hint) <= tol:
                            close_reason = "stop_loss_hit"
                        elif take_hint is not None and abs(px - take_hint) <= tol:
                            close_reason = "take_profit_hit"
            reward_ret = reward_from_trade_ret(cfg, trade_ret, close_reason)
            round_trip_cost = 2.0 * (cfg.fee_bps + cfg.slippage_bps) / 10000.0
            if close_reason == "protect_or_manual":
                # Fallback inference when trailing/restore prices moved and exact trigger match is unavailable.
                if trade_ret <= -(0.5 * round_trip_cost):
                    close_reason = "stop_loss_hit"
                elif trade_ret >= (0.5 * round_trip_cost):
                    close_reason = "take_profit_hit"
                reward_ret = reward_from_trade_ret(cfg, trade_ret, close_reason)
            grade_100 = single_trade_grade(trade_ret, close_reason, round_trip_cost)
            exit_ref = pending_close_ref_price
            if exit_ref is None and open_trade_meta is not None:
                if close_reason == "stop_loss_hit":
                    exit_ref = open_trade_meta.get("stop_price")
                elif close_reason == "take_profit_hit":
                    exit_ref = open_trade_meta.get("take_price")
            try:
                exit_ref_f = float(exit_ref) if exit_ref is not None else float(px)
            except Exception:
                exit_ref_f = float(px)
            if open_side_signal == 1:
                exit_slippage_bps = ((exit_ref_f - float(px)) / max(exit_ref_f, 1e-9)) * 10000.0
            else:
                exit_slippage_bps = ((float(px) - exit_ref_f) / max(exit_ref_f, 1e-9)) * 10000.0
            entry_slippage_bps = float(open_trade_meta.get("entry_slippage_bps", 0.0) if open_trade_meta else 0.0)
            mfe_pct = float(open_trade_meta.get("mfe_pct", 0.0) if open_trade_meta else 0.0)
            mae_pct = float(open_trade_meta.get("mae_pct", 0.0) if open_trade_meta else 0.0)
            hold_bars = int(open_trade_meta.get("hold_bars", 0) if open_trade_meta else 0)
            last_close_ts = ts
            recent_trade_returns.append(trade_ret)
            recent_trade_rewards.append(reward_ret)
            recent_trade_points.append((ts, trade_ret))
            recent_reward_points.append((ts, reward_ret))
            closed_trades_since_retrain += 1
            day_closed_trades += 1
            day_trade_return_sum += trade_ret
            if trade_ret < 0:
                consecutive_losses += 1
                cooldown_remaining = cfg.cooldown_bars_after_loss
                if close_reason.startswith("protect") and cfg.protect_loss_cooldown_bars > 0:
                    cooldown_remaining = max(cooldown_remaining, cfg.protect_loss_cooldown_bars)
                day_losses += 1
                if cfg.recovery_mode:
                    recovery_level = min(int(cfg.recovery_max_steps), recovery_level + 1)
            else:
                consecutive_losses = 0
                day_wins += 1
                if cfg.recovery_mode and cfg.recovery_reset_on_win:
                    recovery_level = 0
            with trades_path.open("a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        ts.isoformat(),
                        "CLOSE",
                        open_side_signal,
                        0.0,
                        px,
                        0.0,
                        0.0,
                        balance,
                        daily_pnl,
                        (
                            f"ret={trade_ret:.5f},reason={close_reason},"
                            f"eslip={entry_slippage_bps:.2f},xslip={exit_slippage_bps:.2f},"
                            f"mfe={mfe_pct:.4f},mae={mae_pct:.4f},bars={hold_bars},rec={recovery_level}"
                        ),
                    ]
                )
            meta = open_trade_meta or {}
            entry_time_v = meta.get("entry_time", "")
            entry_qty_v = meta.get("entry_qty", 0.0)
            entry_price_v = meta.get("entry_price", px)
            balance_before_v = meta.get("balance_before", open_balance)
            p_long_entry_v = meta.get("p_long_entry", p_long)
            p_short_entry_v = meta.get("p_short_entry", p_short)
            expected_edge_v = meta.get("expected_edge_entry", 0.0)
            size_scale_v = meta.get("size_scale_entry", 1.0)
            atr_entry_v = meta.get("atr_entry", atr)
            regime_entry_v = meta.get("regime_entry", trend)
            feature_values = []
            for c in FEATURE_COLUMNS:
                if c in meta:
                    feature_values.append(meta.get(c, np.nan))
                else:
                    feature_values.append(float(row[c]) if np.isfinite(row[c]) else np.nan)
            base_row = [
                entry_time_v,
                ts.isoformat(),
                open_side_signal,
                entry_qty_v,
                entry_price_v,
                px,
                balance_before_v,
                balance,
                trade_ret,
                close_reason,
                entry_slippage_bps,
                exit_slippage_bps,
                mfe_pct,
                mae_pct,
                hold_bars,
                p_long_entry_v,
                p_short_entry_v,
                expected_edge_v,
                size_scale_v,
                atr_entry_v,
                regime_entry_v,
                *feature_values,
            ]
            with training_trades_path.open("a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(base_row)
            with training_trades_enriched_path.open("a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        entry_time_v,
                        ts.isoformat(),
                        open_side_signal,
                        entry_qty_v,
                        entry_price_v,
                        px,
                        exit_ref_f,
                        balance_before_v,
                        balance,
                        trade_ret,
                        close_reason,
                        entry_slippage_bps,
                        exit_slippage_bps,
                        mfe_pct,
                        mae_pct,
                        hold_bars,
                        p_long_entry_v,
                        p_short_entry_v,
                        expected_edge_v,
                        size_scale_v,
                        atr_entry_v,
                        regime_entry_v,
                        *feature_values,
                    ]
                )
            with trades_path.open("a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        ts.isoformat(),
                        "REWARD",
                        open_side_signal,
                        0.0,
                        px,
                        p_long,
                        p_short,
                        balance,
                        daily_pnl,
                        f"reward={reward_ret:.5f},ret={trade_ret:.5f},reason={close_reason}",
                    ]
                )
            if telegram_token and telegram_chat_id:
                pnl_usdt = balance - open_balance
                outcome = "WIN" if trade_ret > 0 else "LOSS"
                msg = (
                    f"[{cfg.symbol}] TRADE CLOSED ({outcome})\n"
                    f"------------------------------\n"
                    f"Score  : {grade_100:5.1f}/100\n"
                    f"PnL    : {pnl_usdt:+8.2f} USDT\n"
                    f"Return : {trade_ret:+.4%}\n"
                    f"Reward : {reward_ret:+.4%}\n"
                    f"Reason : {close_reason}\n"
                    f"Balance: {balance:,.2f} USDT"
                )
                send_telegram_message(telegram_token, telegram_chat_id, msg)
            lb = max(4, int(cfg.degrade_lookback_trades))
            if len(recent_trade_rewards) >= lb:
                arr = np.array(recent_trade_rewards[-lb:], dtype=float)
                avg_recent = float(arr.mean())
                win_recent = float((arr > 0).mean())
                prev_level = degrade_level
                if (avg_recent <= cfg.degrade_hard_avg_ret) or (win_recent <= cfg.degrade_hard_win_rate):
                    degrade_level = 2
                    notional_scale = max(cfg.min_notional_scale, notional_scale * 0.55)
                    cooldown_remaining = max(cooldown_remaining, cfg.degrade_pause_bars)
                    if cfg.online_retrain_on_degrade:
                        force_retrain = True
                elif (avg_recent <= cfg.degrade_soft_avg_ret) or (win_recent <= cfg.degrade_soft_win_rate):
                    degrade_level = 1
                    notional_scale = max(cfg.min_notional_scale, notional_scale * 0.80)
                    if cfg.online_retrain_on_degrade:
                        force_retrain = True
                else:
                    degrade_level = 0
                    notional_scale = min(cfg.max_notional_scale, max(1.0, notional_scale * 1.02))
                if degrade_level != prev_level:
                    with trades_path.open("a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow(
                            [
                                ts.isoformat(),
                                "DEGRADE",
                                0,
                                0.0,
                                px,
                                0.0,
                                0.0,
                                balance,
                                daily_pnl,
                                f"level={degrade_level},avg={avg_recent:.5f},win={win_recent:.3f},scale={notional_scale:.3f}",
                            ]
                        )
            try:
                client.cancel_all_orders(cfg.symbol)
            except Exception:
                pass
            open_balance = None
            open_side_signal = None
            open_trade_meta = None
            pending_close_reason = None
            pending_close_ref_price = None
            pyramid_adds = 0
            averaging_adds = 0
            last_pyramid_ts = None
            last_averaging_ts = None
            last_conf_reduce_ts = None
            partial_taken = False
            trail_anchor_price = None
            last_trail_stop = None
            last_trail_ts = None
            peak_unrealized_ratio = None
            ma7_flip_bars = 0

        if cooldown_remaining > 0:
            cooldown_remaining -= 1

        # Trend-following hold/reversal exit: keep holding while trend aligns, close only on strong opposite evidence.
        if has_position and open_side_signal is not None:
            reversal_close = False
            reason = ""
            entry_price = float(pos.get("entryPrice", 0.0) or 0.0)
            mark_for_close = client.mark_price(cfg.symbol)
            close_fee_buffer = (2.0 * (cfg.fee_bps + cfg.slippage_bps) / 10000.0) + 0.0002
            unrealized_ratio = 0.0
            if entry_price > 0:
                if open_side_signal == 1:
                    unrealized_ratio = (mark_for_close - entry_price) / entry_price
                else:
                    unrealized_ratio = (entry_price - mark_for_close) / entry_price
            if peak_unrealized_ratio is None:
                peak_unrealized_ratio = unrealized_ratio
            else:
                peak_unrealized_ratio = max(float(peak_unrealized_ratio), float(unrealized_ratio))
            if open_trade_meta is not None:
                open_trade_meta["peak_unrealized_ratio"] = float(peak_unrealized_ratio)
            atr_ratio = (atr / max(entry_price, 1e-9)) if entry_price > 0 else 0.0
            peak_ref = max(float(peak_unrealized_ratio or unrealized_ratio), float(unrealized_ratio))
            giveback = peak_ref - float(unrealized_ratio)
            lock_arm = max(1.5 * close_fee_buffer, 0.65 * atr_ratio)
            lock_floor = max(0.35 * close_fee_buffer, 0.20 * atr_ratio)
            lock_giveback = max(0.90 * close_fee_buffer, 0.45 * max(0.0, peak_ref))
            allow_discretionary_close = unrealized_ratio >= (0.35 * close_fee_buffer)
            ma7_flip_ready = False
            ma7_buffer = max(0.0, cfg.ma7_flip_buffer_atr) * atr
            if cfg.ma7_flip_enabled and np.isfinite(ma7):
                if open_side_signal == 1:
                    ma7_against = px <= (ma7 - ma7_buffer)
                    ma7_conf_ok = p_short >= cfg.ma7_flip_conf_threshold
                else:
                    ma7_against = px >= (ma7 + ma7_buffer)
                    ma7_conf_ok = p_long >= cfg.ma7_flip_conf_threshold
                ma7_flip_bars = (ma7_flip_bars + 1) if ma7_against else 0
                ma7_flip_ready = ma7_conf_ok and (ma7_flip_bars >= max(1, int(cfg.ma7_flip_confirm_bars)))
            else:
                ma7_flip_bars = 0
            if open_side_signal == 1:
                strong_short = (p_short >= cfg.short_threshold + 0.02) and ((p_short - p_long) >= (cfg.min_prob_gap + 0.01))
                trend_flip = (trend == 0) or (mtf_count > 0 and mtf_bias == -1)
                if ma7_flip_ready:
                    ma7_giveback_trigger = giveback >= max(0.60 * close_fee_buffer, 0.20 * atr_ratio)
                    ma7_loss_cut = unrealized_ratio <= -max(0.20 * close_fee_buffer, 0.12 * atr_ratio)
                    if ma7_giveback_trigger or ma7_loss_cut or allow_discretionary_close:
                        reversal_close = True
                        reason = "ma7_flip_to_short"
                elif (peak_ref >= lock_arm) and (giveback >= lock_giveback) and (unrealized_ratio >= lock_floor) and (trend_flip or p_short >= max(0.52, p_long - 0.02)):
                    reversal_close = True
                    reason = "profit_lock_exit"
                elif strong_short and trend_flip and allow_discretionary_close:
                    reversal_close = True
                    reason = "reversal_to_short"
                elif strong_short and trend_flip:
                    deep_adverse = unrealized_ratio <= -max(0.25 * close_fee_buffer, 0.20 * atr_ratio)
                    no_profit_left = (peak_ref <= close_fee_buffer) and (unrealized_ratio <= 0.0)
                    if deep_adverse or no_profit_left:
                        reversal_close = True
                        reason = "reversal_risk_cut_short"
            else:
                strong_long = (p_long >= cfg.long_threshold + 0.02) and ((p_long - p_short) >= (cfg.min_prob_gap + 0.01))
                trend_flip = (trend == 1) or (mtf_count > 0 and mtf_bias == 1)
                if ma7_flip_ready:
                    ma7_giveback_trigger = giveback >= max(0.60 * close_fee_buffer, 0.20 * atr_ratio)
                    ma7_loss_cut = unrealized_ratio <= -max(0.20 * close_fee_buffer, 0.12 * atr_ratio)
                    if ma7_giveback_trigger or ma7_loss_cut or allow_discretionary_close:
                        reversal_close = True
                        reason = "ma7_flip_to_long"
                elif (peak_ref >= lock_arm) and (giveback >= lock_giveback) and (unrealized_ratio >= lock_floor) and (trend_flip or p_long >= max(0.52, p_short - 0.02)):
                    reversal_close = True
                    reason = "profit_lock_exit"
                elif strong_long and trend_flip and allow_discretionary_close:
                    reversal_close = True
                    reason = "reversal_to_long"
                elif strong_long and trend_flip:
                    deep_adverse = unrealized_ratio <= -max(0.25 * close_fee_buffer, 0.20 * atr_ratio)
                    no_profit_left = (peak_ref <= close_fee_buffer) and (unrealized_ratio <= 0.0)
                    if deep_adverse or no_profit_left:
                        reversal_close = True
                        reason = "reversal_risk_cut_long"

            if reversal_close:
                try:
                    close_side = "SELL" if open_side_signal == 1 else "BUY"
                    client.create_market_order(cfg.symbol, close_side, abs(position_amt), reduce_only=True)
                    try:
                        client.cancel_all_orders(cfg.symbol)
                    except Exception:
                        pass
                    with trades_path.open("a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow(
                            [
                                ts.isoformat(),
                                "CLOSE_REV",
                                open_side_signal,
                                abs(position_amt),
                                px,
                                p_long,
                                p_short,
                                balance,
                                daily_pnl,
                                reason,
                            ]
                        )
                    print(f"[{ts.isoformat()}] CLOSE_REV side={open_side_signal} reason={reason}")
                    pending_close_reason = reason
                    pending_close_ref_price = mark_for_close
                    last_close_ts = ts
                    partial_taken = False
                    trail_anchor_price = None
                    last_trail_stop = None
                    last_trail_ts = None
                    peak_unrealized_ratio = None
                    ma7_flip_bars = 0
                    loop_idx += 1
                    time.sleep(max(1, poll_seconds))
                    continue
                except Exception as exc:
                    with trades_path.open("a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow([ts.isoformat(), "WARN", 0, 0.0, px, p_long, p_short, balance, daily_pnl, f"close_rev_error={exc}"])

            # If a position exists but no protection orders are present, restore stop/take.
            if (not cfg.market_only) and (not _has_protection_orders(client, cfg.symbol)) and np.isfinite(atr) and atr > 0:
                try:
                    mark = client.mark_price(cfg.symbol)
                    stop_price, take_price = _place_protection_orders(
                        client,
                        symbol=cfg.symbol,
                        side_signal=open_side_signal,
                        mark=mark,
                        atr=atr,
                        stop_atr_mult=cfg.stop_atr_mult,
                        take_atr_mult=cfg.take_atr_mult,
                        tick_size=rules.tick_size,
                        price_precision=rules.price_precision,
                    )
                    last_trail_stop = stop_price
                    if open_trade_meta is not None:
                        open_trade_meta["stop_price"] = stop_price
                        open_trade_meta["take_price"] = take_price
                    with trades_path.open("a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow(
                            [
                                ts.isoformat(),
                                "RESTORE_PROTECT",
                                open_side_signal,
                                abs(position_amt),
                                px,
                                p_long,
                                p_short,
                                balance,
                                daily_pnl,
                                f"stop={stop_price},take={take_price}",
                            ]
                        )
                except Exception as exc:
                    with trades_path.open("a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow([ts.isoformat(), "WARN", 0, 0.0, px, p_long, p_short, balance, daily_pnl, f"restore_protect_error={exc}"])

        # In-position management: partial take-profit + trailing stop update.
        if has_position and (not cfg.market_only) and open_side_signal is not None and np.isfinite(atr) and atr > 0:
            try:
                mark = client.mark_price(cfg.symbol)
                entry_price = float(pos.get("entryPrice", 0.0) or 0.0)
                if trail_anchor_price is None:
                    trail_anchor_price = mark
                if open_side_signal == 1:
                    trail_anchor_price = max(trail_anchor_price, mark)
                else:
                    trail_anchor_price = min(trail_anchor_price, mark)

                if (not partial_taken) and cfg.partial_take_profit_frac > 0 and cfg.partial_take_profit_atr > 0 and entry_price > 0:
                    favorable_move = (mark - entry_price) if open_side_signal == 1 else (entry_price - mark)
                    tp_trigger = cfg.partial_take_profit_atr * atr
                    if favorable_move >= tp_trigger:
                        pos_abs = abs(float(pos.get("positionAmt", position_amt)))
                        close_qty = round_to_step(pos_abs * cfg.partial_take_profit_frac, rules.step_size)
                        close_qty = max(close_qty, rules.min_qty)
                        close_qty = round_to_step(close_qty, rules.step_size)
                        # Keep some runner size so trailing logic can continue.
                        if close_qty >= pos_abs:
                            close_qty = round_to_step(max(rules.min_qty, pos_abs * 0.5), rules.step_size)
                        close_qty_str = format_to_precision(close_qty, rules.qty_precision)
                        close_qty = float(close_qty_str) if close_qty_str else 0.0
                        if 0.0 < close_qty < pos_abs:
                            close_side = "SELL" if open_side_signal == 1 else "BUY"
                            client.create_market_order(cfg.symbol, close_side, close_qty, reduce_only=True)
                            partial_taken = True
                            with trades_path.open("a", newline="") as f:
                                writer = csv.writer(f)
                                writer.writerow(
                                    [
                                        ts.isoformat(),
                                        "PARTIAL_TP",
                                        open_side_signal,
                                        close_qty,
                                        px,
                                        p_long,
                                        p_short,
                                        balance,
                                        daily_pnl,
                                        f"move={favorable_move:.2f},trg={tp_trigger:.2f}",
                                    ]
                                )
                            print(f"[{ts.isoformat()}] PARTIAL_TP side={open_side_signal} qty={close_qty}")

                if cfg.trailing_stop_atr > 0 and trail_anchor_price is not None and last_trail_ts != ts:
                    side_conf = p_long if open_side_signal == 1 else p_short
                    entry_price = float(pos.get("entryPrice", 0.0) or 0.0)
                    in_profit = False
                    favorable_move = 0.0
                    if entry_price > 0:
                        if open_side_signal == 1:
                            favorable_move = mark - entry_price
                            in_profit = mark > entry_price
                        else:
                            favorable_move = entry_price - mark
                            in_profit = mark < entry_price
                    widen_extra = 0.0
                    if in_profit and side_conf >= cfg.conf_widen_start:
                        widen_extra = min(
                            cfg.conf_widen_max_extra_atr,
                            max(0.0, (side_conf - cfg.conf_widen_start) * cfg.conf_widen_slope),
                        )
                    # Prevent over-tight trailing: trailing width should not be narrower than base stop width.
                    trail_base_mult = max(cfg.trailing_stop_atr, cfg.stop_atr_mult)
                    trail_mult = trail_base_mult + widen_extra
                    new_stop = (
                        trail_anchor_price - trail_mult * atr
                        if open_side_signal == 1
                        else trail_anchor_price + trail_mult * atr
                    )
                    # Once trade moved enough in our favor, never place stop worse than breakeven+cost.
                    if entry_price > 0 and favorable_move >= max(atr, 1e-9):
                        be_buffer = (2.0 * (cfg.fee_bps + cfg.slippage_bps) / 10000.0) + 0.0002
                        if open_side_signal == 1:
                            be_stop = entry_price * (1.0 + be_buffer)
                            new_stop = max(new_stop, be_stop)
                        else:
                            be_stop = entry_price * (1.0 - be_buffer)
                            new_stop = min(new_stop, be_stop)
                    if rules.tick_size > 0:
                        if open_side_signal == 1:
                            new_stop = round_to_step(new_stop, rules.tick_size)
                        else:
                            new_stop = ceil_to_step(new_stop, rules.tick_size)
                    improve = False
                    if last_trail_stop is None:
                        improve = True
                    elif open_side_signal == 1:
                        improve = new_stop > (last_trail_stop + max(rules.tick_size, 0.0))
                    else:
                        improve = new_stop < (last_trail_stop - max(rules.tick_size, 0.0))
                    if improve:
                        client.cancel_all_orders(cfg.symbol)
                        stop_price, take_price = _place_protection_orders(
                            client,
                            symbol=cfg.symbol,
                            side_signal=open_side_signal,
                            mark=mark,
                            atr=atr,
                            stop_atr_mult=trail_mult,
                            take_atr_mult=cfg.take_atr_mult,
                            tick_size=rules.tick_size,
                            price_precision=rules.price_precision,
                        )
                        last_trail_stop = stop_price
                        if open_trade_meta is not None:
                            open_trade_meta["stop_price"] = stop_price
                            open_trade_meta["take_price"] = take_price
                        last_trail_ts = ts
                        with trades_path.open("a", newline="") as f:
                            writer = csv.writer(f)
                            writer.writerow(
                                [
                                    ts.isoformat(),
                                    "TRAIL_UPDATE",
                                    open_side_signal,
                                    abs(position_amt),
                                    px,
                                    p_long,
                                    p_short,
                                    balance,
                                    daily_pnl,
                                    f"stop={stop_price},take={take_price},anchor={trail_anchor_price:.2f},trail_mult={trail_mult:.3f},conf={side_conf:.3f}",
                                ]
                            )
            except Exception as exc:
                with trades_path.open("a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([ts.isoformat(), "WARN", 0, 0.0, px, p_long, p_short, balance, daily_pnl, f"manage_pos_error={exc}"])

        blocked = (
            daily_pnl <= -cfg.daily_loss_limit
            or consecutive_losses >= cfg.max_consecutive_losses
            or trades_today >= cfg.max_trades_per_day
            or cooldown_remaining > 0
        )

        if has_position and open_side_signal is not None and cfg.dynamic_size_by_conf and last_conf_reduce_ts != ts:
            try:
                side_conf = p_long if open_side_signal == 1 else p_short
                if side_conf <= cfg.conf_reduce_threshold:
                    pos_abs = abs(float(pos.get("positionAmt", position_amt)))
                    if pos_abs > rules.min_qty:
                        span = max(cfg.conf_reduce_threshold - 0.40, 1e-6)
                        weakness = min(1.0, max(0.0, (cfg.conf_reduce_threshold - side_conf) / span))
                        frac_min = min(cfg.conf_reduce_frac_min, cfg.conf_reduce_frac_max)
                        frac_max = max(cfg.conf_reduce_frac_min, cfg.conf_reduce_frac_max)
                        reduce_frac = frac_min + (frac_max - frac_min) * weakness
                        reduce_qty = round_to_step(pos_abs * reduce_frac, rules.step_size)
                        reduce_qty = max(reduce_qty, rules.min_qty)
                        reduce_qty = round_to_step(reduce_qty, rules.step_size)
                        if reduce_qty >= pos_abs:
                            reduce_qty = round_to_step(max(rules.min_qty, pos_abs * 0.5), rules.step_size)
                        reduce_qty_str = format_to_precision(reduce_qty, rules.qty_precision)
                        reduce_qty = float(reduce_qty_str) if reduce_qty_str else 0.0
                        if 0.0 < reduce_qty < pos_abs:
                            reduce_side = "SELL" if open_side_signal == 1 else "BUY"
                            client.create_market_order(cfg.symbol, reduce_side, reduce_qty, reduce_only=True)
                            last_conf_reduce_ts = ts
                            with trades_path.open("a", newline="") as f:
                                writer = csv.writer(f)
                                writer.writerow(
                                    [
                                        ts.isoformat(),
                                        "CONF_REDUCE",
                                        open_side_signal,
                                        reduce_qty,
                                        px,
                                        p_long,
                                        p_short,
                                        balance,
                                        daily_pnl,
                                        f"conf={side_conf:.3f},thr={cfg.conf_reduce_threshold:.3f},frac={reduce_frac:.3f}",
                                    ]
                                )
            except Exception as exc:
                with trades_path.open("a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([ts.isoformat(), "WARN", 0, 0.0, px, p_long, p_short, balance, daily_pnl, f"conf_reduce_error={exc}"])

        if cfg.market_only and has_position and open_side_signal is not None:
            close_now = False
            reason = ""
            entry_price = float(pos.get("entryPrice", 0.0) or 0.0)
            mark_for_close = client.mark_price(cfg.symbol)
            close_fee_buffer = (2.0 * (cfg.fee_bps + cfg.slippage_bps) / 10000.0) + 0.0002
            unrealized_ratio = 0.0
            if entry_price > 0:
                if open_side_signal == 1:
                    unrealized_ratio = (mark_for_close - entry_price) / entry_price
                else:
                    unrealized_ratio = (entry_price - mark_for_close) / entry_price
            if peak_unrealized_ratio is None:
                peak_unrealized_ratio = unrealized_ratio
            else:
                peak_unrealized_ratio = max(float(peak_unrealized_ratio), float(unrealized_ratio))
            atr_ratio = (atr / max(entry_price, 1e-9)) if entry_price > 0 else 0.0
            peak_ref = max(float(peak_unrealized_ratio or unrealized_ratio), float(unrealized_ratio))
            giveback = peak_ref - float(unrealized_ratio)
            lock_arm = max(1.5 * close_fee_buffer, 0.65 * atr_ratio)
            lock_floor = max(0.35 * close_fee_buffer, 0.20 * atr_ratio)
            lock_giveback = max(0.90 * close_fee_buffer, 0.45 * max(0.0, peak_ref))
            allow_discretionary_close = unrealized_ratio >= (0.35 * close_fee_buffer)
            ma7_flip_ready = False
            ma7_buffer = max(0.0, cfg.ma7_flip_buffer_atr) * atr
            if cfg.ma7_flip_enabled and np.isfinite(ma7):
                if open_side_signal == 1:
                    ma7_against = px <= (ma7 - ma7_buffer)
                    ma7_conf_ok = p_short >= cfg.ma7_flip_conf_threshold
                else:
                    ma7_against = px >= (ma7 + ma7_buffer)
                    ma7_conf_ok = p_long >= cfg.ma7_flip_conf_threshold
                ma7_flip_bars = (ma7_flip_bars + 1) if ma7_against else 0
                ma7_flip_ready = ma7_conf_ok and (ma7_flip_bars >= max(1, int(cfg.ma7_flip_confirm_bars)))
            else:
                ma7_flip_bars = 0
            if ma7_flip_ready:
                ma7_giveback_trigger = giveback >= max(0.60 * close_fee_buffer, 0.20 * atr_ratio)
                ma7_loss_cut = unrealized_ratio <= -max(0.20 * close_fee_buffer, 0.12 * atr_ratio)
                if ma7_giveback_trigger or ma7_loss_cut or allow_discretionary_close:
                    close_now = True
                    reason = "ma7_flip_exit"
            if open_side_signal == 1 and p_short >= cfg.short_threshold and (p_short - p_long) >= cfg.min_prob_gap:
                if allow_discretionary_close:
                    close_now = True
                    reason = "flip_to_short"
                else:
                    deep_adverse = unrealized_ratio <= -max(0.25 * close_fee_buffer, 0.20 * atr_ratio)
                    no_profit_left = (peak_ref <= close_fee_buffer) and (unrealized_ratio <= 0.0)
                    if deep_adverse or no_profit_left:
                        close_now = True
                        reason = "flip_risk_cut_short"
            elif open_side_signal == -1 and p_long >= cfg.long_threshold and (p_long - p_short) >= cfg.min_prob_gap:
                if allow_discretionary_close:
                    close_now = True
                    reason = "flip_to_long"
                else:
                    deep_adverse = unrealized_ratio <= -max(0.25 * close_fee_buffer, 0.20 * atr_ratio)
                    no_profit_left = (peak_ref <= close_fee_buffer) and (unrealized_ratio <= 0.0)
                    if deep_adverse or no_profit_left:
                        close_now = True
                        reason = "flip_risk_cut_long"
            if (not close_now) and (peak_ref >= lock_arm) and (giveback >= lock_giveback) and (unrealized_ratio >= lock_floor):
                close_now = True
                reason = "profit_lock_exit"
            if close_now:
                try:
                    close_side = "SELL" if open_side_signal == 1 else "BUY"
                    client.create_market_order(cfg.symbol, close_side, abs(position_amt), reduce_only=True)
                    partial_taken = False
                    trail_anchor_price = None
                    last_trail_stop = None
                    last_trail_ts = None
                    peak_unrealized_ratio = None
                    ma7_flip_bars = 0
                    with trades_path.open("a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow(
                            [
                                ts.isoformat(),
                                "CLOSE_MKT",
                                open_side_signal,
                                abs(position_amt),
                                px,
                                p_long,
                                p_short,
                                balance,
                                daily_pnl,
                                reason,
                            ]
                        )
                    pending_close_reason = reason
                    pending_close_ref_price = mark_for_close
                    last_close_ts = ts
                except Exception as exc:
                    with trades_path.open("a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow([ts.isoformat(), "WARN", 0, 0.0, px, p_long, p_short, balance, daily_pnl, f"close_mkt_error={exc}"])

        if has_position and cfg.pyramid_mode and open_side_signal is not None and (not blocked) and np.isfinite(atr) and atr > 0:
            entry_price = float(pos.get("entryPrice", 0.0) or 0.0)
            mark = client.mark_price(cfg.symbol)
            if entry_price > 0:
                favorable_move = (mark - entry_price) if open_side_signal == 1 else (entry_price - mark)
                add_trigger = cfg.pyramid_step_atr * atr
                side_conf = p_long if open_side_signal == 1 else p_short
                conf_peak_prev = side_conf
                conf_entry = side_conf
                if open_trade_meta is not None:
                    conf_peak_prev = float(open_trade_meta.get("conf_peak", side_conf) or side_conf)
                    conf_entry = float(open_trade_meta.get("conf_entry", side_conf) or side_conf)
                    open_trade_meta["conf_peak"] = max(conf_peak_prev, side_conf)
                conf_jump = side_conf - max(conf_peak_prev, conf_entry)
                high_conf_boost = side_conf >= min(0.92, cfg.conf_add_threshold + max(0.05, cfg.conf_add_delta))
                conf_boost = ((side_conf >= cfg.conf_add_threshold) and (conf_jump >= cfg.conf_add_delta)) or high_conf_boost
                can_add = (
                    ((favorable_move >= add_trigger) or conf_boost)
                    and (pyramid_adds < cfg.pyramid_max_adds)
                    and (last_pyramid_ts != ts)
                )
                if can_add:
                    add_notional = notional_usdt * cfg.pyramid_notional_scale * notional_scale
                    if conf_boost:
                        bonus = max(0.0, side_conf - cfg.conf_add_threshold)
                        add_notional *= (1.0 + min(1.5, 3.0 * bonus))
                    add_qty = round_to_step(add_notional / max(mark, 1e-9), rules.step_size)
                    min_notional_qty = ceil_to_step((100.0 * 1.01) / max(mark, 1e-9), rules.step_size)
                    add_qty = max(add_qty, rules.min_qty, min_notional_qty)
                    add_qty = ceil_to_step(add_qty, rules.step_size)
                    add_qty_str = format_to_precision(add_qty, rules.qty_precision)
                    add_qty = float(add_qty_str) if add_qty_str else 0.0
                    if add_qty > 0:
                        try:
                            add_side = "BUY" if open_side_signal == 1 else "SELL"
                            client.create_market_order(cfg.symbol, add_side, float(add_qty_str))
                            if not cfg.market_only:
                                try:
                                    client.cancel_all_orders(cfg.symbol)
                                except Exception:
                                    pass
                                stop_price, take_price = _place_protection_orders(
                                    client,
                                    symbol=cfg.symbol,
                                    side_signal=open_side_signal,
                                    mark=mark,
                                    atr=atr,
                                    stop_atr_mult=cfg.stop_atr_mult,
                                    take_atr_mult=cfg.take_atr_mult,
                                    tick_size=rules.tick_size,
                                    price_precision=rules.price_precision,
                                )
                                last_trail_stop = stop_price
                                if open_trade_meta is not None:
                                    open_trade_meta["stop_price"] = stop_price
                                    open_trade_meta["take_price"] = take_price
                        except Exception as exc:
                            with trades_path.open("a", newline="") as f:
                                writer = csv.writer(f)
                                writer.writerow(
                                    [
                                        ts.isoformat(),
                                        "WARN",
                                        0,
                                        0.0,
                                        px,
                                        p_long,
                                        p_short,
                                        balance,
                                        daily_pnl,
                                        f"pyramid_error={exc}",
                                    ]
                                )
                        else:
                            pyramid_adds += 1
                            last_pyramid_ts = ts
                            trail_anchor_price = mark
                            last_trail_ts = ts
                            with trades_path.open("a", newline="") as f:
                                writer = csv.writer(f)
                                writer.writerow(
                                    [
                                        ts.isoformat(),
                                        "PYRAMID",
                                        open_side_signal,
                                        add_qty,
                                        px,
                                        p_long,
                                        p_short,
                                        balance,
                                        daily_pnl,
                                        f"adds={pyramid_adds}/{cfg.pyramid_max_adds},move={favorable_move:.2f},trg={add_trigger:.2f},conf={side_conf:.3f},jump={conf_jump:.3f},boost={int(conf_boost)},hboost={int(high_conf_boost)}",
                                    ]
                                )
                            print(
                                f"[{ts.isoformat()}] PYRAMID side={open_side_signal} qty={add_qty} "
                                f"adds={pyramid_adds}/{cfg.pyramid_max_adds}"
                            )

        if has_position and cfg.averaging_mode and open_side_signal is not None and (not blocked) and np.isfinite(atr) and atr > 0:
            entry_price = float(pos.get("entryPrice", 0.0) or 0.0)
            mark = client.mark_price(cfg.symbol)
            if entry_price > 0:
                adverse_move = (entry_price - mark) if open_side_signal == 1 else (mark - entry_price)
                avg_trigger = cfg.averaging_step_atr * atr
                side_conf = p_long if open_side_signal == 1 else p_short
                opp_conf = p_short if open_side_signal == 1 else p_long
                conf_gap = side_conf - opp_conf
                can_avg = (
                    (adverse_move >= avg_trigger)
                    and (averaging_adds < cfg.averaging_max_adds)
                    and (last_averaging_ts != ts)
                    and (side_conf >= cfg.averaging_conf_threshold)
                    and (conf_gap >= cfg.averaging_conf_gap)
                )
                if can_avg:
                    add_notional = notional_usdt * cfg.averaging_notional_scale * notional_scale
                    conf_bonus = max(0.0, side_conf - cfg.averaging_conf_threshold)
                    add_notional *= (1.0 + min(1.0, 2.0 * conf_bonus))
                    add_qty = round_to_step(add_notional / max(mark, 1e-9), rules.step_size)
                    min_notional_qty = ceil_to_step((100.0 * 1.01) / max(mark, 1e-9), rules.step_size)
                    add_qty = max(add_qty, rules.min_qty, min_notional_qty)
                    add_qty = ceil_to_step(add_qty, rules.step_size)
                    add_qty_str = format_to_precision(add_qty, rules.qty_precision)
                    add_qty = float(add_qty_str) if add_qty_str else 0.0
                    if add_qty > 0:
                        try:
                            add_side = "BUY" if open_side_signal == 1 else "SELL"
                            client.create_market_order(cfg.symbol, add_side, float(add_qty_str))
                            if not cfg.market_only:
                                try:
                                    client.cancel_all_orders(cfg.symbol)
                                except Exception:
                                    pass
                                stop_price, take_price = _place_protection_orders(
                                    client,
                                    symbol=cfg.symbol,
                                    side_signal=open_side_signal,
                                    mark=mark,
                                    atr=atr,
                                    stop_atr_mult=cfg.stop_atr_mult,
                                    take_atr_mult=cfg.take_atr_mult,
                                    tick_size=rules.tick_size,
                                    price_precision=rules.price_precision,
                                )
                                last_trail_stop = stop_price
                                if open_trade_meta is not None:
                                    open_trade_meta["stop_price"] = stop_price
                                    open_trade_meta["take_price"] = take_price
                                    try:
                                        pos_now = client.position_risk(cfg.symbol)
                                        fill_entry = float(pos_now.get("entryPrice", 0.0) or 0.0)
                                        if fill_entry > 0:
                                            open_trade_meta["entry_price"] = fill_entry
                                    except Exception:
                                        pass
                        except Exception as exc:
                            with trades_path.open("a", newline="") as f:
                                writer = csv.writer(f)
                                writer.writerow([ts.isoformat(), "WARN", 0, 0.0, px, p_long, p_short, balance, daily_pnl, f"average_in_error={exc}"])
                        else:
                            averaging_adds += 1
                            last_averaging_ts = ts
                            trail_anchor_price = mark
                            last_trail_ts = ts
                            with trades_path.open("a", newline="") as f:
                                writer = csv.writer(f)
                                writer.writerow(
                                    [
                                        ts.isoformat(),
                                        "AVERAGE_IN",
                                        open_side_signal,
                                        add_qty,
                                        px,
                                        p_long,
                                        p_short,
                                        balance,
                                        daily_pnl,
                                        (
                                            f"adds={averaging_adds}/{cfg.averaging_max_adds},"
                                            f"adverse={adverse_move:.2f},trg={avg_trigger:.2f},"
                                            f"conf={side_conf:.3f},gap={conf_gap:.3f}"
                                        ),
                                    ]
                                )
                            print(
                                f"[{ts.isoformat()}] AVERAGE_IN side={open_side_signal} qty={add_qty} "
                                f"adds={averaging_adds}/{cfg.averaging_max_adds}"
                            )

        if (
            (not has_position)
            and ((not blocked) or cfg.always_in_market)
            and np.isfinite(atr)
            and atr > 0
            and (last_close_ts != ts)
            and (last_open_ts != ts)
        ):
            round_trip_cost = 2.0 * (cfg.fee_bps + cfg.slippage_bps) / 10000.0
            allow_long = (trend == 1)
            allow_short = (trend == 0)
            # If higher-timeframe filter is disabled, allow both directions.
            if (not trend_intervals) and cfg.trend_required <= 0:
                allow_long = True
                allow_short = True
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
            if signal is not None or cfg.always_in_market:
                if signal is not None:
                    side_signal = signal.side
                    sig_size_scale = signal.size_scale
                    sig_edge = signal.expected_edge
                    sig_stop_dist = signal.stop_dist
                    sig_take_dist = signal.take_dist
                else:
                    # Always-in-market fallback: force direction by dominant class probability.
                    conf = max(p_long, p_short)
                    if conf < cfg.always_in_market_conf_floor:
                        loop_idx += 1
                        time.sleep(max(1, poll_seconds))
                        continue
                    side_signal = 1 if p_long >= p_short else -1
                    sig_size_scale = max(1.0, cfg.min_size_scale)
                    sig_edge = max(p_long, p_short) - 0.5
                    sig_stop_dist = cfg.stop_atr_mult * atr
                    sig_take_dist = cfg.take_atr_mult * atr
                side_conf_entry = p_long if side_signal == 1 else p_short
                opp_conf_entry = p_short if side_signal == 1 else p_long
                side_gap_entry = side_conf_entry - opp_conf_entry
                recovery_factor = 1.0
                recovery_applied = False
                if cfg.recovery_mode and recovery_level > 0:
                    allow_recovery = (
                        side_conf_entry >= cfg.recovery_require_conf
                        and side_gap_entry >= cfg.recovery_require_gap
                    )
                    if allow_recovery:
                        step_factor = max(1.0, cfg.recovery_step_multiplier) ** int(recovery_level)
                        recovery_factor = min(cfg.recovery_max_total_scale, max(1.0, step_factor))
                        recovery_applied = recovery_factor > (1.0 + 1e-9)
                mark = client.mark_price(cfg.symbol)
                scaled_notional = notional_usdt * sig_size_scale * notional_scale * recovery_factor
                qty = round_to_step(scaled_notional / max(mark, 1e-9), rules.step_size)
                # Enforce Binance minimum notional (100 USDT on many testnet symbols).
                min_notional_qty = ceil_to_step((100.0 * 1.01) / max(mark, 1e-9), rules.step_size)
                qty = max(qty, rules.min_qty, min_notional_qty)
                qty = ceil_to_step(qty, rules.step_size)
                qty_str = format_to_precision(qty, rules.qty_precision)
                qty = float(qty_str) if qty_str else 0.0
                if qty > 0:
                    entry_side = "BUY" if side_signal == 1 else "SELL"
                    exit_side = "SELL" if side_signal == 1 else "BUY"
                    if cfg.market_only:
                        try:
                            client.create_market_order(cfg.symbol, entry_side, float(qty_str))
                        except Exception as exc:
                            with trades_path.open("a", newline="") as f:
                                writer = csv.writer(f)
                                writer.writerow(
                                    [
                                        ts.isoformat(),
                                        "ERROR",
                                        side_signal,
                                        qty,
                                        px,
                                        p_long,
                                        p_short,
                                        balance,
                                        daily_pnl,
                                        str(exc),
                                    ]
                                )
                            print(f"[{ts.isoformat()}] ERROR order failed: {exc}")
                        else:
                            open_balance = balance
                            open_side_signal = side_signal
                            open_trade_meta = {
                                "entry_time": ts.isoformat(),
                                "entry_qty": qty,
                                "entry_price": mark,
                                "stop_price": None,
                                "take_price": None,
                                "entry_slippage_bps": 0.0,
                                "mfe_pct": 0.0,
                                "mae_pct": 0.0,
                                "hold_bars": 0,
                                "metrics_last_ts": None,
                                "balance_before": balance,
                                "p_long_entry": p_long,
                                "p_short_entry": p_short,
                                "expected_edge_entry": sig_edge,
                                "size_scale_entry": sig_size_scale,
                                "atr_entry": atr,
                                "regime_entry": trend,
                                "conf_entry": (p_long if side_signal == 1 else p_short),
                                "conf_peak": (p_long if side_signal == 1 else p_short),
                                "conf_gap_entry": side_gap_entry,
                                "recovery_level_entry": recovery_level,
                                "recovery_factor_entry": recovery_factor,
                                "recovery_applied_entry": int(recovery_applied),
                            }
                            for c in FEATURE_COLUMNS:
                                open_trade_meta[c] = float(row[c]) if np.isfinite(row[c]) else np.nan
                            try:
                                pos_now = client.position_risk(cfg.symbol)
                                fill_entry = float(pos_now.get("entryPrice", 0.0) or 0.0)
                                if fill_entry > 0:
                                    open_trade_meta["entry_price"] = fill_entry
                                    if side_signal == 1:
                                        open_trade_meta["entry_slippage_bps"] = ((fill_entry - mark) / max(mark, 1e-9)) * 10000.0
                                    else:
                                        open_trade_meta["entry_slippage_bps"] = ((mark - fill_entry) / max(mark, 1e-9)) * 10000.0
                            except Exception:
                                pass
                            pending_close_reason = None
                            pending_close_ref_price = None
                            last_open_ts = ts
                            pyramid_adds = 0
                            averaging_adds = 0
                            last_pyramid_ts = None
                            last_averaging_ts = None
                            last_conf_reduce_ts = None
                            partial_taken = False
                            trail_anchor_price = mark
                            last_trail_stop = None
                            last_trail_ts = None
                            peak_unrealized_ratio = 0.0
                            ma7_flip_bars = 0
                            trades_today += 1
                            with trades_path.open("a", newline="") as f:
                                writer = csv.writer(f)
                                writer.writerow(
                                    [
                                        ts.isoformat(),
                                        "OPEN",
                                        side_signal,
                                        qty,
                                        px,
                                        p_long,
                                        p_short,
                                        balance,
                                        daily_pnl,
                                        (
                                            f"market_only=1,edge={sig_edge:.5f},"
                                            f"conf={side_conf_entry:.3f},gap={side_gap_entry:.3f},"
                                            f"rec_lv={recovery_level},rec_f={recovery_factor:.3f},"
                                            f"rec_on={int(recovery_applied)}"
                                        ),
                                    ]
                                )
                            print(
                                f"[{ts.isoformat()}] OPEN side={side_signal} qty={qty} px={px:.2f} "
                                f"pL={p_long:.3f} pS={p_short:.3f} edge={sig_edge:.5f} market_only=1 "
                                f"rec={recovery_level}/{recovery_factor:.3f}"
                            )
                        loop_idx += 1
                        time.sleep(max(1, poll_seconds))
                        continue
                    stop_price, take_price = _order_prices(
                        side_signal=side_signal,
                        price=mark,
                        stop_dist=sig_stop_dist,
                        take_dist=sig_take_dist,
                        tick_size=rules.tick_size,
                    )
                    # Guard against trigger rejection.
                    if side_signal == 1 and not (stop_price < mark < take_price):
                        with trades_path.open("a", newline="") as f:
                            writer = csv.writer(f)
                            writer.writerow(
                                [
                                    ts.isoformat(),
                                    "SKIP",
                                    side_signal,
                                    qty,
                                    px,
                                    p_long,
                                    p_short,
                                    balance,
                                    daily_pnl,
                                    f"invalid_trigger_relation mark={mark} stop={stop_price} take={take_price}",
                                ]
                            )
                        loop_idx += 1
                        time.sleep(max(1, poll_seconds))
                        continue
                    if side_signal == -1 and not (take_price < mark < stop_price):
                        with trades_path.open("a", newline="") as f:
                            writer = csv.writer(f)
                            writer.writerow(
                                [
                                    ts.isoformat(),
                                    "SKIP",
                                    side_signal,
                                    qty,
                                    px,
                                    p_long,
                                    p_short,
                                    balance,
                                    daily_pnl,
                                    f"invalid_trigger_relation mark={mark} stop={stop_price} take={take_price}",
                                ]
                            )
                        loop_idx += 1
                        time.sleep(max(1, poll_seconds))
                        continue
                    # Some testnet symbols expose unrealistic price filters; skip unsafe orders.
                    if rules.min_price > 0 and (stop_price < rules.min_price or take_price < rules.min_price):
                        with trades_path.open("a", newline="") as f:
                            writer = csv.writer(f)
                            writer.writerow(
                                [
                                    ts.isoformat(),
                                    "SKIP",
                                    side_signal,
                                    qty,
                                    px,
                                    p_long,
                                    p_short,
                                    balance,
                                    daily_pnl,
                                    f"invalid_protect_price min_price={rules.min_price} stop={stop_price} take={take_price}",
                                ]
                            )
                        print(f"[{ts.isoformat()}] SKIP invalid protect price for {cfg.symbol}")
                        loop_idx += 1
                        time.sleep(max(1, poll_seconds))
                        continue
                    stop_str = format_to_precision(stop_price, rules.price_precision)
                    take_str = format_to_precision(take_price, rules.price_precision)
                    try:
                        client.create_market_order(cfg.symbol, entry_side, float(qty_str))
                        client.create_close_order(
                            cfg.symbol,
                            exit_side,
                            order_type="STOP_MARKET",
                            stop_price=float(stop_str),
                        )
                        client.create_close_order(
                            cfg.symbol,
                            exit_side,
                            order_type="TAKE_PROFIT_MARKET",
                            stop_price=float(take_str),
                        )
                    except Exception as exc:
                        # If protection order placement fails, flatten immediately.
                        try:
                            pos_amt_now = abs(client.position_amount(cfg.symbol))
                            if pos_amt_now > 0:
                                close_side = "SELL" if side_signal == 1 else "BUY"
                                client.create_market_order(cfg.symbol, close_side, pos_amt_now, reduce_only=True)
                        except Exception:
                            pass
                        with trades_path.open("a", newline="") as f:
                            writer = csv.writer(f)
                            writer.writerow(
                                [
                                    ts.isoformat(),
                                    "ERROR",
                                    side_signal,
                                    qty,
                                    px,
                                    p_long,
                                    p_short,
                                    balance,
                                    daily_pnl,
                                    str(exc),
                                ]
                            )
                        print(f"[{ts.isoformat()}] ERROR order failed: {exc}")
                    else:
                        open_balance = balance
                        open_side_signal = side_signal
                        open_trade_meta = {
                            "entry_time": ts.isoformat(),
                            "entry_qty": qty,
                            "entry_price": mark,
                            "stop_price": stop_price,
                            "take_price": take_price,
                            "entry_slippage_bps": 0.0,
                            "mfe_pct": 0.0,
                            "mae_pct": 0.0,
                            "hold_bars": 0,
                            "metrics_last_ts": None,
                            "balance_before": balance,
                            "p_long_entry": p_long,
                            "p_short_entry": p_short,
                            "expected_edge_entry": sig_edge,
                            "size_scale_entry": sig_size_scale,
                            "atr_entry": atr,
                            "regime_entry": trend,
                            "conf_entry": (p_long if side_signal == 1 else p_short),
                            "conf_peak": (p_long if side_signal == 1 else p_short),
                            "conf_gap_entry": side_gap_entry,
                            "recovery_level_entry": recovery_level,
                            "recovery_factor_entry": recovery_factor,
                            "recovery_applied_entry": int(recovery_applied),
                        }
                        for c in FEATURE_COLUMNS:
                            open_trade_meta[c] = float(row[c]) if np.isfinite(row[c]) else np.nan
                        try:
                            pos_now = client.position_risk(cfg.symbol)
                            fill_entry = float(pos_now.get("entryPrice", 0.0) or 0.0)
                            if fill_entry > 0:
                                open_trade_meta["entry_price"] = fill_entry
                                if side_signal == 1:
                                    open_trade_meta["entry_slippage_bps"] = ((fill_entry - mark) / max(mark, 1e-9)) * 10000.0
                                else:
                                    open_trade_meta["entry_slippage_bps"] = ((mark - fill_entry) / max(mark, 1e-9)) * 10000.0
                        except Exception:
                            pass
                        pending_close_reason = None
                        pending_close_ref_price = None
                        last_open_ts = ts
                        pyramid_adds = 0
                        averaging_adds = 0
                        last_pyramid_ts = None
                        last_averaging_ts = None
                        last_conf_reduce_ts = None
                        partial_taken = False
                        trail_anchor_price = mark
                        last_trail_stop = stop_price
                        last_trail_ts = ts
                        peak_unrealized_ratio = 0.0
                        ma7_flip_bars = 0
                        trades_today += 1
                        with trades_path.open("a", newline="") as f:
                            writer = csv.writer(f)
                            writer.writerow(
                                [
                                    ts.isoformat(),
                                    "OPEN",
                                    side_signal,
                                    qty,
                                    px,
                                    p_long,
                                    p_short,
                                    balance,
                                    daily_pnl,
                                    (
                                        f"stop={stop_price},take={take_price},edge={sig_edge:.5f},"
                                        f"conf={side_conf_entry:.3f},gap={side_gap_entry:.3f},"
                                        f"rec_lv={recovery_level},rec_f={recovery_factor:.3f},"
                                        f"rec_on={int(recovery_applied)}"
                                    ),
                                ]
                            )
                        print(
                            f"[{ts.isoformat()}] OPEN side={side_signal} qty={qty} px={px:.2f} "
                            f"pL={p_long:.3f} pS={p_short:.3f} stop={stop_price:.2f} take={take_price:.2f} "
                            f"edge={sig_edge:.5f} rec={recovery_level}/{recovery_factor:.3f} "
                            f"mtf={mtf_bias}({mtf_score}/{max(mtf_count,1)})"
                        )

        with status_path.open("a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    ts.isoformat(),
                    balance,
                    daily_pnl,
                    position_amt,
                    consecutive_losses,
                    int(blocked),
                    trades_today,
                    cooldown_remaining,
                    recovery_level,
                    mtf_bias,
                    mtf_score,
                    mtf_count,
                ]
            )
        print(
            f"[{ts.isoformat()}] LOOP {loop_idx + 1}/{loops} bal={balance:.2f} daily={daily_pnl:.4f} "
            f"pos={position_amt:.6f} blocked={int(blocked)} trades={trades_today} cd={cooldown_remaining} "
            f"rec={recovery_level} mtf={mtf_bias}({mtf_score}/{mtf_count})"
        )

        bars_since_retrain += 1
        if cfg.adaptive_mode and (loop_idx + 1) % cfg.adapt_every == 0:
            cutoff = ts - pd.Timedelta(hours=24)
            recent_trade_points = [(t, r) for (t, r) in recent_trade_points if t >= cutoff]
            recent_reward_points = [(t, r) for (t, r) in recent_reward_points if t >= cutoff]
            rolling_24h_returns = [r for (t, r) in recent_trade_points]
            rolling_24h_rewards = [r for (t, r) in recent_reward_points]
            adapt_series = rolling_24h_rewards if cfg.online_adapt_use_reward else rolling_24h_returns
            adapt = adapt_from_recent(cfg, adapt_series, notional_scale)
            notional_scale = adapt.notional_scale
            with trades_path.open("a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        ts.isoformat(),
                        "ADAPT",
                        0,
                        0.0,
                        px,
                        0.0,
                        0.0,
                        balance,
                        daily_pnl,
                        f"24h_ret={len(rolling_24h_returns)},24h_reward={len(rolling_24h_rewards)};{adapt.summary}",
                    ]
                )
            print(
                f"[{ts.isoformat()}] ADAPT24H nret={len(rolling_24h_returns)} "
                f"nrwd={len(rolling_24h_rewards)} {adapt.summary}"
            )
        retrain_on_trades = (
            closed_trades_since_retrain >= cfg.online_retrain_trade_interval
            and bars_since_retrain >= cfg.online_retrain_min_bars
        )
        if bars_since_retrain >= retrain_every or retrain_on_trades or force_retrain:
            retrain_bars = bars_since_retrain
            trained = _train_model(client, cfg)
            bars_since_retrain = 0
            closed_trades_since_retrain = 0
            force_retrain = False
            print(
                f"[{ts.isoformat()}] model retrained "
                f"(bars={retrain_bars},retrain_on_trades={int(retrain_on_trades)},degrade={degrade_level})"
            )

        loop_idx += 1
        time.sleep(max(1, poll_seconds))

    final_balance = client.usdt_balance()
    avg_trade_return = day_trade_return_sum / max(day_closed_trades, 1)
    _append_daily_report(
        daily_report_path,
        day=day,
        symbol=cfg.symbol,
        interval=cfg.interval,
        start_balance=day_start_balance,
        end_balance=final_balance,
        trades=day_closed_trades,
        wins=day_wins,
        losses=day_losses,
        avg_trade_return=avg_trade_return if day_closed_trades > 0 else 0.0,
        total_trade_return=day_trade_return_sum,
    )


def _compute_mtf_bias(
    client: BinanceFuturesClient,
    cfg: PipelineConfig,
    intervals: list[str],
    base_raw: pd.DataFrame,
) -> tuple[int, int, int]:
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
            try:
                tf_raw = _load_ohlcv(
                    client,
                    symbol=cfg.symbol,
                    interval=interval,
                    lookback_days=max(1, cfg.trend_lookback_days),
                )
            except Exception:
                tf_raw = None
        if tf_raw is None or len(tf_raw) < 2:
            try:
                tf_raw = load_mainnet_ohlcv(
                    symbol=cfg.symbol,
                    interval=interval,
                    lookback_days=max(1, cfg.trend_lookback_days),
                )
            except Exception:
                return None
        feat = add_features(tf_raw, atr_window=cfg.atr_window).dropna(subset=["regime_trend"]).reset_index(drop=True)
        if len(feat) < 2:
            return None
        return int(feat.iloc[-2]["regime_trend"])

    return aggregate_mtf_bias(intervals, _loader, cfg.trend_required)
