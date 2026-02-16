from __future__ import annotations


def single_trade_grade(trade_ret: float, close_reason: str, round_trip_cost: float) -> float:
    net = float(trade_ret) - float(round_trip_cost)
    net_bps = net * 10000.0
    # Profit-proportional grading: larger net bps gets materially higher score.
    grade = 50.0 + (2.5 * net_bps)
    if net_bps > 8.0:
        grade += (net_bps - 8.0) * 1.5
    if net_bps > 16.0:
        grade += (net_bps - 16.0) * 1.2
    if net_bps < 0.0:
        grade -= abs(net_bps) * 1.8
    reason = (close_reason or "").lower()
    if reason.startswith("protect") and net < 0:
        grade -= 8.0
    if reason.startswith("reversal") and net < 0:
        grade -= 4.0
    return float(max(0.0, min(100.0, grade)))
