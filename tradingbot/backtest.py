from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

from tradingbot.config import PipelineConfig
from tradingbot.strategy import choose_signal, class_proba


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    trades: pd.DataFrame
    summary: Dict[str, float]


def run_backtest(
    df: pd.DataFrame,
    classes: np.ndarray,
    proba: np.ndarray,
    cfg: PipelineConfig,
) -> BacktestResult:
    equity = 1.0
    equity_curve = []
    trades: List[dict] = []
    daily_pnl: Dict[pd.Timestamp, float] = {}
    trades_per_day: Dict[pd.Timestamp, int] = {}
    consecutive_losses = 0
    cooldown_remaining = 0
    i = 0
    round_trip_cost = 2.0 * (cfg.fee_bps + cfg.slippage_bps) / 10000.0

    while i < len(df) - cfg.barrier_horizon - 1:
        ts = df.iloc[i]["open_time"]
        day_key = pd.Timestamp(ts).floor("D")
        day_ret = daily_pnl.get(day_key, 0.0)
        if cooldown_remaining > 0:
            cooldown_remaining -= 1
            equity_curve.append(equity)
            i += 1
            continue
        if (
            day_ret <= -cfg.daily_loss_limit
            or consecutive_losses >= cfg.max_consecutive_losses
            or trades_per_day.get(day_key, 0) >= cfg.max_trades_per_day
        ):
            equity_curve.append(equity)
            i += 1
            continue

        px = float(df.iloc[i]["close"])
        atr = float(df.iloc[i]["atr"])
        trend = int(df.iloc[i]["regime_trend"])
        if not np.isfinite(atr) or atr <= 0 or not np.isfinite(px) or px <= 0:
            equity_curve.append(equity)
            i += 1
            continue

        p_long = class_proba(classes, proba[i], 1)
        p_short = class_proba(classes, proba[i], -1)
        signal = choose_signal(
            cfg=cfg,
            p_long=p_long,
            p_short=p_short,
            allow_long=(trend == 1),
            allow_short=(trend == 0),
            price=px,
            atr=atr,
            round_trip_cost=round_trip_cost,
        )
        if signal is None:
            equity_curve.append(equity)
            i += 1
            continue

        side = signal.side
        stop_dist = signal.stop_dist
        take_dist = signal.take_dist
        stop_pct = stop_dist / px
        size = min(1.0, cfg.risk_per_trade / max(stop_pct, 1e-6)) * signal.size_scale
        stop_level = px - stop_dist if side == 1 else px + stop_dist
        take_level = px + take_dist if side == 1 else px - take_dist
        end = min(i + cfg.barrier_horizon, len(df) - 1)

        exit_px = float(df.iloc[end]["close"])
        exit_idx = end
        for j in range(i + 1, end + 1):
            hi = float(df.iloc[j]["high"])
            lo = float(df.iloc[j]["low"])
            if side == 1:
                if lo <= stop_level:
                    exit_px = stop_level
                    exit_idx = j
                    break
                if hi >= take_level:
                    exit_px = take_level
                    exit_idx = j
                    break
            else:
                if hi >= stop_level:
                    exit_px = stop_level
                    exit_idx = j
                    break
                if lo <= take_level:
                    exit_px = take_level
                    exit_idx = j
                    break

        gross = side * ((exit_px - px) / px)
        net = size * (gross - round_trip_cost)
        equity *= 1.0 + net
        daily_pnl[day_key] = daily_pnl.get(day_key, 0.0) + net
        trades_per_day[day_key] = trades_per_day.get(day_key, 0) + 1

        if net < 0:
            consecutive_losses += 1
            cooldown_remaining = cfg.cooldown_bars_after_loss
        else:
            consecutive_losses = 0

        trades.append(
            {
                "entry_idx": i,
                "exit_idx": exit_idx,
                "entry_time": df.iloc[i]["open_time"],
                "exit_time": df.iloc[exit_idx]["open_time"],
                "side": side,
                "p_long": p_long,
                "p_short": p_short,
                "size": size,
                "expected_edge": signal.expected_edge,
                "net_ret": net,
                "equity": equity,
            }
        )
        equity_curve.append(equity)
        i = exit_idx + 1

    eq = pd.Series(equity_curve, name="equity")
    trades_df = pd.DataFrame(trades)
    summary = summarize_performance(eq, trades_df)
    return BacktestResult(equity_curve=eq, trades=trades_df, summary=summary)


def summarize_performance(equity_curve: pd.Series, trades: pd.DataFrame) -> Dict[str, float]:
    if equity_curve.empty:
        return {"total_return": 0.0, "max_drawdown": 0.0, "win_rate": 0.0, "num_trades": 0.0, "profit_factor": 0.0}

    rolling_max = equity_curve.cummax()
    drawdown = (equity_curve / rolling_max) - 1.0
    max_dd = float(drawdown.min())

    total_return = float(equity_curve.iloc[-1] - 1.0)
    num_trades = float(len(trades))
    if trades.empty:
        return {
            "total_return": total_return,
            "max_drawdown": max_dd,
            "win_rate": 0.0,
            "num_trades": num_trades,
            "profit_factor": 0.0,
        }

    wins = trades[trades["net_ret"] > 0]["net_ret"].sum()
    losses = -trades[trades["net_ret"] < 0]["net_ret"].sum()
    pf = float(wins / losses) if losses > 0 else float("inf")
    win_rate = float((trades["net_ret"] > 0).mean())
    return {
        "total_return": total_return,
        "max_drawdown": max_dd,
        "win_rate": win_rate,
        "num_trades": num_trades,
        "profit_factor": pf,
    }
