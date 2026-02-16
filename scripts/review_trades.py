from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        if v is None:
            return default
        return float(v)
    except Exception:
        return default


def _recommended_patch(summary: dict[str, float]) -> dict[str, float]:
    patch: dict[str, float] = {}
    n = int(summary.get("trades", 0))
    if n < 5:
        return patch

    win_rate = _safe_float(summary.get("win_rate", 0.0))
    avg_ret = _safe_float(summary.get("avg_ret", 0.0))
    stop_ratio = _safe_float(summary.get("stop_ratio", 0.0))
    protect_ratio = _safe_float(summary.get("protect_ratio", 0.0))
    missed_runner_rate = _safe_float(summary.get("missed_runner_rate", 0.0))
    avg_hold_bars = _safe_float(summary.get("avg_hold_bars", 0.0))

    if (win_rate < 0.45 and avg_ret <= 0) or (stop_ratio >= 0.45):
        patch["--long-threshold"] = 0.58
        patch["--short-threshold"] = 0.58
        patch["--min-prob-gap"] = 0.025
        patch["--min-expected-edge"] = 0.0010
        patch["--stop-atr-mult"] = 2.8
        patch["--take-atr-mult"] = 5.2
        patch["--trailing-stop-atr"] = 1.6
        patch["--partial-take-profit-atr"] = 2.4
        patch["--partial-take-profit-frac"] = 0.10
        patch["--protect-loss-cooldown-bars"] = 4

    if protect_ratio >= 0.50 and avg_ret <= 0:
        patch["--always-in-market-conf-floor"] = 0.64
        patch["--pyramid-max-adds"] = 1

    if missed_runner_rate >= 0.35 and avg_hold_bars < 8:
        patch["--take-atr-mult"] = max(_safe_float(patch.get("--take-atr-mult", 0.0), 0.0), 5.6)
        patch["--trailing-stop-atr"] = max(_safe_float(patch.get("--trailing-stop-atr", 0.0), 0.0), 1.7)
        patch["--partial-take-profit-frac"] = min(
            _safe_float(patch.get("--partial-take-profit-frac", 0.15), 0.15), 0.12
        )
        patch["--ma7-flip-enabled"] = 1
        patch["--ma7-flip-confirm-bars"] = 1
        patch["--ma7-flip-buffer-atr"] = 0.05
        patch["--ma7-flip-conf-threshold"] = 0.54

    return patch


def _series_or_default(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(default)
    return pd.Series(np.full(len(df), default, dtype=float), index=df.index)


def main() -> None:
    p = argparse.ArgumentParser(description="Trade review and corrective patch proposal")
    p.add_argument("--trades", required=True, help="CSV path of training trades")
    p.add_argument("--out", required=True, help="Output JSON summary path")
    p.add_argument("--lookback", type=int, default=60, help="Recent closed trades to review")
    args = p.parse_args()

    trades_path = Path(args.trades)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {"ok": False, "reason": "", "summary": {}, "recommended_patch": {}}
    if not trades_path.exists():
        payload["reason"] = "trades_csv_not_found"
        out_path.write_text(json.dumps(payload, indent=2))
        print(json.dumps(payload, indent=2))
        return

    try:
        df = pd.read_csv(trades_path)
    except Exception as exc:
        payload["reason"] = f"read_error:{exc}"
        out_path.write_text(json.dumps(payload, indent=2))
        print(json.dumps(payload, indent=2))
        return

    if df.empty:
        payload["reason"] = "no_rows"
        out_path.write_text(json.dumps(payload, indent=2))
        print(json.dumps(payload, indent=2))
        return

    if "trade_ret" not in df.columns or "close_reason" not in df.columns:
        payload["reason"] = "missing_required_columns"
        out_path.write_text(json.dumps(payload, indent=2))
        print(json.dumps(payload, indent=2))
        return

    if "exit_time" in df.columns:
        df = df.sort_values("exit_time")
    df = df.tail(max(1, int(args.lookback))).copy()
    df["trade_ret"] = pd.to_numeric(df["trade_ret"], errors="coerce").fillna(0.0)
    df["close_reason"] = df["close_reason"].fillna("").astype(str).str.lower()

    is_win = (df["trade_ret"] > 0).astype(float)
    stop_ratio = float(df["close_reason"].str.startswith("stop_loss").mean())
    protect_ratio = float(df["close_reason"].str.startswith("protect").mean())
    reversal_ratio = float(df["close_reason"].str.startswith("reversal").mean())

    mfe = _series_or_default(df, "mfe_pct", 0.0)
    ret = df["trade_ret"]
    hold_bars = _series_or_default(df, "hold_bars", 0.0)
    entry_slip = _series_or_default(df, "entry_slippage_bps", 0.0)
    exit_slip = _series_or_default(df, "exit_slippage_bps", 0.0)
    mae = _series_or_default(df, "mae_pct", 0.0)

    missed_runner = ((mfe >= 0.008) & (ret <= 0.002)).astype(float)
    summary = {
        "trades": int(len(df)),
        "win_rate": float(is_win.mean()),
        "avg_ret": float(ret.mean()),
        "median_ret": float(ret.median()),
        "avg_mfe": float(mfe.mean()),
        "avg_mae": float(mae.mean()),
        "avg_hold_bars": float(hold_bars.mean()),
        "entry_slippage_bps_mean": float(entry_slip.mean()),
        "exit_slippage_bps_mean": float(exit_slip.mean()),
        "stop_ratio": stop_ratio,
        "protect_ratio": protect_ratio,
        "reversal_ratio": reversal_ratio,
        "missed_runner_rate": float(missed_runner.mean()),
    }
    patch = _recommended_patch(summary)

    payload = {"ok": True, "reason": "ok", "summary": summary, "recommended_patch": patch}
    out_path.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
