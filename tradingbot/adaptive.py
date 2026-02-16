from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tradingbot.config import PipelineConfig


@dataclass
class AdaptResult:
    changed: bool
    summary: str
    notional_scale: float


def reward_from_trade_ret(cfg: PipelineConfig, trade_ret: float, close_reason: str) -> float:
    # Reward is net of estimated round-trip costs and churn-heavy exits.
    round_trip_cost = 2.0 * (cfg.fee_bps + cfg.slippage_bps) / 10000.0
    reward = float(trade_ret) - round_trip_cost
    if abs(float(trade_ret)) < round_trip_cost:
        reward -= 0.5 * round_trip_cost
    reason = (close_reason or "").lower()
    if reason.startswith("reversal_") or reason.startswith("flip_"):
        reward -= 0.25 * round_trip_cost
    return float(reward)


def adapt_from_recent(
    cfg: PipelineConfig,
    recent_returns: list[float],
    notional_scale: float,
) -> AdaptResult:
    if len(recent_returns) < max(4, cfg.adapt_window // 2):
        return AdaptResult(changed=False, summary="insufficient_recent_trades", notional_scale=notional_scale)

    arr = np.array(recent_returns[-cfg.adapt_window :], dtype=float)
    avg_ret = float(arr.mean())
    win_rate = float((arr > 0).mean())
    n = int(arr.size)

    changed = False
    scale = notional_scale

    if avg_ret < 0 or win_rate < 0.45:
        cfg.long_threshold = min(0.78, cfg.long_threshold + 0.01)
        cfg.short_threshold = min(0.78, cfg.short_threshold + 0.01)
        cfg.min_expected_edge = min(0.0020, cfg.min_expected_edge + 0.00005)
        cfg.min_prob_gap = min(0.20, cfg.min_prob_gap + 0.005)
        scale = max(cfg.min_notional_scale, scale * 0.90)
        changed = True
    elif avg_ret > 0 and win_rate > 0.55:
        cfg.long_threshold = max(0.50, cfg.long_threshold - 0.005)
        cfg.short_threshold = max(0.50, cfg.short_threshold - 0.005)
        cfg.min_expected_edge = max(0.0, cfg.min_expected_edge - 0.00002)
        cfg.min_prob_gap = max(0.0, cfg.min_prob_gap - 0.002)
        scale = min(cfg.max_notional_scale, scale * 1.05)
        changed = True

    summary = (
        f"n={n},avg={avg_ret:.6f},win={win_rate:.3f},"
        f"th=({cfg.long_threshold:.3f},{cfg.short_threshold:.3f}),"
        f"edge={cfg.min_expected_edge:.5f},gap={cfg.min_prob_gap:.3f},"
        f"scale={scale:.3f}"
    )
    return AdaptResult(changed=changed, summary=summary, notional_scale=scale)
