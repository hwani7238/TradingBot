from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Optimize training_trades.csv")
    p.add_argument("--csv", required=True, help="Path to training_trades.csv")
    p.add_argument("--keep-last", type=int, default=50000, help="Keep only last N rows after sorting")
    p.add_argument("--write-parquet", type=int, default=1, help="Also write parquet beside csv")
    return p


def main() -> None:
    args = build_parser().parse_args()
    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if df.empty:
        print("No rows to optimize.")
        return

    required = {"entry_time", "exit_time", "side_signal", "entry_price", "exit_price", "trade_ret"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"Missing required columns: {sorted(missing)}")

    for c in ("entry_time", "exit_time"):
        df[c] = pd.to_datetime(df[c], utc=True, errors="coerce")
    numeric_cols = [c for c in df.columns if c not in {"entry_time", "exit_time", "close_reason"}]
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Drop invalid rows early.
    df = df.dropna(subset=["entry_time", "exit_time", "side_signal", "entry_price", "exit_price", "trade_ret"]).copy()

    # Remove exact trade duplicates.
    dedup_key = ["entry_time", "exit_time", "side_signal", "entry_price", "exit_price"]
    df = df.sort_values(["exit_time", "entry_time"]).drop_duplicates(subset=dedup_key, keep="last")

    # Derived features for faster downstream analysis.
    dur = (df["exit_time"] - df["entry_time"]).dt.total_seconds()
    df["duration_sec"] = dur.clip(lower=0).astype(float)
    df["pnl_bps"] = (df["trade_ret"] * 10000.0).astype(float)
    df["is_win"] = (df["trade_ret"] > 0).astype(int)

    # Keep recent slice only.
    keep_last = max(1000, int(args.keep_last))
    if len(df) > keep_last:
        df = df.tail(keep_last).copy()

    # Stable column order: original columns first, derived at tail.
    base_cols = [c for c in pd.read_csv(csv_path, nrows=0).columns if c in df.columns]
    tail_cols = [c for c in ("duration_sec", "pnl_bps", "is_win") if c in df.columns]
    cols = base_cols + [c for c in tail_cols if c not in base_cols]
    df = df[cols]

    # Save compact CSV.
    df = df.sort_values(["exit_time", "entry_time"]).reset_index(drop=True)
    out = df.copy()
    out["entry_time"] = out["entry_time"].dt.strftime("%Y-%m-%dT%H:%M:%S%z")
    out["exit_time"] = out["exit_time"].dt.strftime("%Y-%m-%dT%H:%M:%S%z")
    out.to_csv(csv_path, index=False, float_format="%.10g")

    parquet_path = csv_path.with_suffix(".parquet")
    parquet_written = False
    if int(args.write_parquet) == 1:
        try:
            df.to_parquet(parquet_path, index=False)
            parquet_written = True
        except Exception:
            parquet_written = False

    print(
        f"optimized rows={len(df)} csv={csv_path}"
        + (f" parquet={parquet_path}" if parquet_written else "")
    )


if __name__ == "__main__":
    main()
