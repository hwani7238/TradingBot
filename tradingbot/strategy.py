from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from tradingbot.config import PipelineConfig


@dataclass
class SignalDecision:
    side: int
    stop_dist: float
    take_dist: float
    expected_edge: float
    size_scale: float
    p_long: float
    p_short: float


def class_proba(classes: np.ndarray, row_proba: np.ndarray, target: int) -> float:
    idx = np.where(classes == target)[0]
    if len(idx) == 0:
        return 0.0
    return float(row_proba[idx[0]])


def choose_signal(
    *,
    cfg: PipelineConfig,
    p_long: float,
    p_short: float,
    allow_long: bool,
    allow_short: bool,
    price: float,
    atr: float,
    round_trip_cost: float,
) -> Optional[SignalDecision]:
    if not np.isfinite(price) or not np.isfinite(atr) or price <= 0 or atr <= 0:
        return None

    stop_dist = cfg.stop_atr_mult * atr
    take_dist = cfg.take_atr_mult * atr
    stop_pct = stop_dist / price
    take_pct = take_dist / price
    if stop_pct <= 0 or take_pct <= 0:
        return None

    long_gap = p_long - p_short
    short_gap = p_short - p_long
    ev_long = p_long * take_pct - p_short * stop_pct - round_trip_cost
    ev_short = p_short * take_pct - p_long * stop_pct - round_trip_cost

    candidates = []
    if allow_long and p_long >= cfg.long_threshold and long_gap >= cfg.min_prob_gap and ev_long >= cfg.min_expected_edge:
        candidates.append((1, ev_long))
    if allow_short and p_short >= cfg.short_threshold and short_gap >= cfg.min_prob_gap and ev_short >= cfg.min_expected_edge:
        candidates.append((-1, ev_short))

    if not candidates:
        return None

    side, edge = max(candidates, key=lambda x: x[1])
    # Scale down size for weak signals; cap at full size for strong edge.
    scale_den = max(cfg.min_expected_edge * 4.0, 1e-9)
    raw_scale = edge / scale_den
    size_scale = max(cfg.min_size_scale, min(1.0, raw_scale))
    return SignalDecision(
        side=side,
        stop_dist=stop_dist,
        take_dist=take_dist,
        expected_edge=edge,
        size_scale=size_scale,
        p_long=p_long,
        p_short=p_short,
    )
