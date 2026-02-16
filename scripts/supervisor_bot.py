from __future__ import annotations

import argparse
import csv
import json
import os
import plistlib
import re
import shlex
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in os.sys.path:
    os.sys.path.insert(0, str(ROOT))

from tradingbot.backtest import run_backtest
from tradingbot.config import PipelineConfig
from tradingbot.data import load_ohlcv
from tradingbot.features import FEATURE_COLUMNS, add_features
from tradingbot.labels import triple_barrier_labels
from tradingbot.model import train_classifier
from tradingbot.scoring import single_trade_grade

# 이 파일이 쓰는 도구:
# - backtest/config: 지난 데이터로 설정이 괜찮은지 본다.
# - data/features/labels/model: 학습할 자료를 만든다.
# - scoring: 결과를 쉬운 점수로 바꾼다.

# 너무 위험한 값이 들어오지 않게 막는 기준값.
HARD_GUARDRAILS: dict[str, float] = {
    "--stop-atr-mult": 2.5,
    "--take-atr-mult": 4.5,
    "--trailing-stop-atr": 1.4,
    "--partial-take-profit-atr": 2.2,
    "--always-in-market-conf-floor": 0.60,
    "--ma7-flip-conf-threshold": 0.52,
}

# 꼭 정수로 넣어야 하는 옵션 이름.
INT_FLAGS = {
    "--pyramid-max-adds",
    "--protect-loss-cooldown-bars",
    "--ma7-flip-enabled",
    "--ma7-flip-confirm-bars",
}


def _apply_guardrails(patch: dict[str, float]) -> dict[str, float]:
    """패치 값을 안전한 범위로 바꾼다.

    왜 필요하냐면: 값이 너무 커져서 봇이 위험해지는 일을 막기 위해서다.
    """
    if not patch:
        return patch
    out = dict(patch)
    for k, floor in HARD_GUARDRAILS.items():
        if k in out:
            out[k] = max(float(out[k]), float(floor))
    if ("--trailing-stop-atr" in out) and ("--stop-atr-mult" in out):
        out["--trailing-stop-atr"] = max(float(out["--trailing-stop-atr"]), float(out["--stop-atr-mult"]))
    if "--partial-take-profit-frac" in out:
        out["--partial-take-profit-frac"] = min(float(out["--partial-take-profit-frac"]), 0.15)
    if "--conf-reduce-threshold" in out:
        out["--conf-reduce-threshold"] = min(0.65, max(0.45, float(out["--conf-reduce-threshold"])))
    if "--conf-reduce-frac-min" in out:
        out["--conf-reduce-frac-min"] = min(0.20, max(0.03, float(out["--conf-reduce-frac-min"])))
    if "--conf-reduce-frac-max" in out:
        out["--conf-reduce-frac-max"] = min(0.40, max(0.10, float(out["--conf-reduce-frac-max"])))
    if ("--conf-reduce-frac-min" in out) and ("--conf-reduce-frac-max" in out):
        lo = float(out["--conf-reduce-frac-min"])
        hi = float(out["--conf-reduce-frac-max"])
        if lo > hi:
            out["--conf-reduce-frac-min"], out["--conf-reduce-frac-max"] = hi, lo
    if "--ma7-flip-buffer-atr" in out:
        out["--ma7-flip-buffer-atr"] = min(0.60, max(0.02, float(out["--ma7-flip-buffer-atr"])))
    if "--ma7-flip-conf-threshold" in out:
        out["--ma7-flip-conf-threshold"] = min(0.80, max(0.50, float(out["--ma7-flip-conf-threshold"])))
    if "--ma7-flip-confirm-bars" in out:
        out["--ma7-flip-confirm-bars"] = int(min(4, max(1, round(float(out["--ma7-flip-confirm-bars"])))))
    if "--ma7-flip-enabled" in out:
        out["--ma7-flip-enabled"] = 1 if float(out["--ma7-flip-enabled"]) >= 0.5 else 0
    return out


def _to_float(x: Any, default: float) -> float:
    """숫자를 float로 바꾼다. 실패하면 기본값을 쓴다.

    왜 필요하냐면: 입력이 이상해도 프로그램이 멈추지 않게 하려고.
    """
    try:
        return float(x)
    except Exception:
        return float(default)


def _to_int(x: Any, default: int) -> int:
    """숫자를 int로 바꾼다. 실패하면 기본값을 쓴다.

    왜 필요하냐면: 옵션 값이 엉켜도 정수 옵션을 안전하게 쓰기 위해서다.
    """
    try:
        return int(float(x))
    except Exception:
        return int(default)


def _format_arg_value(key: str, value: float | int | str) -> str:
    """커맨드에 넣을 값 모양을 맞춘다.

    왜 필요하냐면: 값 모양이 계속 바뀌면 쓸데없는 재시작이 생길 수 있어서다.
    """
    if key in INT_FLAGS:
        try:
            return str(int(round(float(value))))
        except Exception:
            return str(value)
    try:
        v = float(value)
    except Exception:
        return str(value)
    if key in {"--long-threshold", "--short-threshold"}:
        return f"{v:.2f}"
    if key in {"--min-prob-gap", "--min-expected-edge"}:
        return f"{v:.4f}"
    if key in {"--stop-atr-mult"}:
        return f"{v:.2f}"
    if key in {"--ma7-flip-conf-threshold"}:
        return f"{v:.2f}"
    if key in {"--ma7-flip-buffer-atr"}:
        return f"{v:.3f}"
    return str(v)


def _apply_patch_to_base_args(base: dict[str, str], patch: dict[str, float]) -> dict[str, str]:
    """패치를 현재 인자 사본에 미리 반영한다.

    왜 필요하냐면: 마지막 저장 전에 어떤 값이 실제로 쓰일지 맞춰 보기 위해서다.
    """
    out = dict(base)
    safe = _apply_guardrails(patch)
    for k, v in safe.items():
        out[str(k)] = _format_arg_value(str(k), v)
    return out


def _parse_testnet_args_from_cmd(cmd: str) -> dict[str, str]:
    """실행 커맨드에서 testnet 옵션을 뽑아낸다.

    왜 필요하냐면: 지금 돌고 있는 값이 진짜 기준이기 때문이다.
    """
    tokens = shlex.split(cmd)
    if "testnet" not in tokens:
        raise RuntimeError("Could not find testnet args in launch command.")
    i = tokens.index("testnet") + 1
    out: dict[str, str] = {}
    while i < len(tokens):
        t = tokens[i]
        if t in {">>", "2>&1"}:
            break
        if t.startswith("--"):
            if i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
                out[t] = tokens[i + 1]
                i += 2
                continue
            out[t] = "1"
        i += 1
    return out


def _upsert_arg_in_cmd(cmd: str, key: str, value: str) -> str:
    """옵션 값을 바꾸거나, 없으면 새로 넣는다.

    왜 필요하냐면: 옵션이 두 번 들어가거나 커맨드가 깨지는 일을 막기 위해서다.
    """
    pat = re.compile(rf"({re.escape(key)}\s+)([^\s]+)")
    if pat.search(cmd):
        return pat.sub(rf"\g<1>{value}", cmd, count=1)
    anchor = " --confirm-testnet "
    if anchor in cmd:
        return cmd.replace(anchor, f" {key} {value}{anchor}", 1)
    return f"{cmd} {key} {value}"


def _candidate_values(base: dict[str, str]) -> list[dict[str, float]]:
    """지금 값 주변에서 시험할 후보값들을 만든다.

    왜 필요하냐면: 한 번에 크게 바꾸지 않고 조금씩 고치기 위해서다.
    """
    long_t = _to_float(base.get("--long-threshold", 0.5), 0.5)
    short_t = _to_float(base.get("--short-threshold", 0.5), 0.5)
    min_gap = _to_float(base.get("--min-prob-gap", 0.01), 0.01)
    stop_atr = _to_float(base.get("--stop-atr-mult", 1.2), 1.2)
    take_atr = _to_float(base.get("--take-atr-mult", 3.0), 3.0)
    trail_atr = _to_float(base.get("--trailing-stop-atr", 0.8), 0.8)
    ptp_atr = _to_float(base.get("--partial-take-profit-atr", 1.0), 1.0)
    ptp_frac = _to_float(base.get("--partial-take-profit-frac", 0.35), 0.35)
    stop_floor = _to_float(HARD_GUARDRAILS.get("--stop-atr-mult", 2.5), 2.5)
    trail_floor = max(_to_float(HARD_GUARDRAILS.get("--trailing-stop-atr", 1.4), 1.4), stop_floor)

    grids = {
        "long_threshold": sorted({max(0.15, long_t - 0.05), long_t, min(0.65, long_t + 0.05)}),
        "short_threshold": sorted({max(0.15, short_t - 0.05), short_t, min(0.65, short_t + 0.05)}),
        "min_prob_gap": sorted({0.0, max(0.0, min_gap), min(0.05, min_gap + 0.01)}),
        "stop_atr_mult": sorted({max(stop_floor, stop_atr - 0.3), max(stop_floor, stop_atr), min(6.0, max(stop_floor, stop_atr + 0.3))}),
        "take_atr_mult": sorted({max(1.5, take_atr - 1.0), take_atr, min(10.0, take_atr + 1.0)}),
        "trailing_stop_atr": sorted(
            {
                max(trail_floor, trail_atr - 0.3),
                max(trail_floor, trail_atr),
                min(6.0, max(trail_floor, trail_atr + 0.3)),
            }
        ),
        "partial_take_profit_atr": sorted({max(0.2, ptp_atr - 0.2), ptp_atr, min(3.0, ptp_atr + 0.2)}),
        "partial_take_profit_frac": sorted({max(0.1, ptp_frac - 0.15), ptp_frac, min(0.8, ptp_frac + 0.15)}),
    }

    candidates: list[dict[str, float]] = []
    base_cfg = {k: v[1] for k, v in grids.items()}
    candidates.append(base_cfg)

    # 기본값에서 하나씩만 바꾼 후보를 만든다.
    for k, vals in grids.items():
        edge_idxs = sorted({0, max(0, len(vals) - 1)})
        for idx in edge_idxs:
            c = dict(base_cfg)
            c[k] = vals[idx]
            candidates.append(c)

    # 자주 쓰는 묶음 후보도 같이 만든다.
    combos = [
        {"long_threshold": grids["long_threshold"][0], "short_threshold": grids["short_threshold"][0], "min_prob_gap": 0.0},
        {
            "stop_atr_mult": grids["stop_atr_mult"][0],
            "trailing_stop_atr": grids["trailing_stop_atr"][0],
            "partial_take_profit_frac": grids["partial_take_profit_frac"][-1],
        },
        {
            "stop_atr_mult": grids["stop_atr_mult"][-1],
            "take_atr_mult": grids["take_atr_mult"][-1],
            "trailing_stop_atr": grids["trailing_stop_atr"][-1],
        },
        {"partial_take_profit_atr": grids["partial_take_profit_atr"][0], "partial_take_profit_frac": grids["partial_take_profit_frac"][0]},
    ]
    for patch in combos:
        c = dict(base_cfg)
        c.update(patch)
        candidates.append(c)

    unique: list[dict[str, float]] = []
    seen = set()
    for c in candidates:
        c_norm = dict(c)
        c_norm["stop_atr_mult"] = max(float(c_norm["stop_atr_mult"]), stop_floor)
        c_norm["trailing_stop_atr"] = max(float(c_norm["trailing_stop_atr"]), trail_floor, float(c_norm["stop_atr_mult"]))
        c_norm["partial_take_profit_frac"] = min(float(c_norm["partial_take_profit_frac"]), 0.15)
        key = tuple((k, round(float(v), 6)) for k, v in sorted(c_norm.items()))
        if key in seen:
            continue
        seen.add(key)
        unique.append(c_norm)
    return unique[:24]


def _score_windows(df: pd.DataFrame, *, round_trip_cost: float) -> float:
    """여러 구간 성적을 하나의 점수로 만든다.

    왜 필요하냐면: 후보끼리 쉽게 비교하려고.
    """
    if df.empty:
        return -1e9
    avg_ret = float(df["total_return"].mean())
    avg_dd = float(df["max_drawdown"].mean())
    avg_wr = float(df["win_rate"].mean())
    avg_nt = float(df["num_trades"].mean())
    expectancy = avg_ret / max(avg_nt, 1.0)
    net_expectancy = expectancy - round_trip_cost
    churn_penalty = max(0.0, avg_nt - 4.0) * 0.10
    sparse_penalty = max(0.0, 3.0 - avg_nt) * 0.03
    losing_penalty = 0.6 if avg_ret <= 0 else 0.0
    weak_edge_penalty = 0.35 if (net_expectancy <= 0 and avg_nt >= 3.0) else 0.0
    score = (
        (2.0 * avg_ret)
        + (0.20 * avg_wr)
        - (1.20 * abs(avg_dd))
        + (0.04 * min(avg_nt, 4.0))
        + (2.0 * net_expectancy)
        - churn_penalty
        - sparse_penalty
        - losing_penalty
        - weak_edge_penalty
    )
    return float(score)


def _grade_100(summary: dict[str, float], *, round_trip_cost: float) -> float:
    """백테스트 결과를 0~100 점수로 바꾼다.

    왜 필요하냐면: 사람이 바로 이해하기 쉽기 때문이다.
    """
    total_ret = float(summary.get("total_return", 0.0))
    max_dd = abs(float(summary.get("max_drawdown", 0.0)))
    win_rate = float(summary.get("win_rate", 0.0))
    num_trades = float(summary.get("num_trades", 0.0))
    expectancy = total_ret / max(num_trades, 1.0)
    net_expectancy = expectancy - round_trip_cost
    grade = 50.0
    grade += 6000.0 * total_ret
    grade += 18.0 * (win_rate - 0.5)
    grade -= 3500.0 * max_dd
    grade += min(6.0, num_trades) * 1.5
    grade += 1200.0 * net_expectancy
    if total_ret <= 0:
        grade -= 15.0
    if net_expectancy <= 0:
        grade -= 12.0
    return float(max(0.0, min(100.0, grade)))


def _evaluate_candidate(
    candidate: dict[str, float],
    *,
    symbol: str,
    interval: str,
    eval_windows: list[dict[str, Any]],
    train_days: int,
    test_days: int,
    round_trip_cost: float,
) -> tuple[float, dict[str, float]]:
    """후보 하나를 테스트해서 점수와 요약을 만든다.

    왜 필요하냐면: 배포하기 전에 안전하게 비교하려고.
    """
    if not eval_windows:
        return -1e9, {"total_return": -1.0, "max_drawdown": -1.0, "win_rate": 0.0, "num_trades": 0.0}
    cfg = PipelineConfig(
        symbol=symbol,
        interval=interval,
        lookback_days=30,
        train_days=train_days,
        test_days=test_days,
        long_threshold=float(candidate["long_threshold"]),
        short_threshold=float(candidate["short_threshold"]),
        min_prob_gap=float(candidate["min_prob_gap"]),
        min_expected_edge=-0.0003,
        stop_atr_mult=float(candidate["stop_atr_mult"]),
        take_atr_mult=float(candidate["take_atr_mult"]),
    )
    rows: list[dict[str, float]] = []
    for w in eval_windows:
        bt = run_backtest(w["test_df"], w["classes"], w["proba_test"], cfg)
        rows.append(bt.summary)

    if not rows:
        return -1e9, {"total_return": -1.0, "max_drawdown": -1.0, "win_rate": 0.0, "num_trades": 0.0}
    res = pd.DataFrame(rows)
    score = _score_windows(res, round_trip_cost=round_trip_cost)
    summary = {
        "total_return": float(res["total_return"].mean()),
        "max_drawdown": float(res["max_drawdown"].mean()),
        "win_rate": float(res["win_rate"].mean()),
        "num_trades": float(res["num_trades"].mean()),
    }
    return float(score), summary


def _prepare_eval_windows(
    feat: pd.DataFrame,
    *,
    train_days: int,
    test_days: int,
    step_days: int,
    windows: int,
    barrier_horizon: int = 24,
) -> list[dict[str, Any]]:
    """학습/테스트 구간을 미리 만들어 둔다.

    왜 필요하냐면: 후보를 빨리, 같은 조건으로 평가하려고.
    """
    if feat.empty:
        return []
    latest = pd.Timestamp(feat["open_time"].max())
    out: list[dict[str, Any]] = []
    for w in range(max(1, windows)):
        test_end = latest - pd.Timedelta(days=w * step_days)
        test_start = test_end - pd.Timedelta(days=test_days)
        train_start = test_start - pd.Timedelta(days=train_days)
        train_df = feat[(feat["open_time"] >= train_start) & (feat["open_time"] < test_start)].copy()
        test_df = feat[(feat["open_time"] >= test_start) & (feat["open_time"] < test_end)].copy()
        if len(train_df) < 100 or len(test_df) < max(50, barrier_horizon + 5):
            continue
        model = train_classifier(train_df[FEATURE_COLUMNS], train_df["label"].astype(int))
        proba_test = model.model.predict_proba(test_df[FEATURE_COLUMNS])
        out.append({"test_df": test_df, "classes": model.classes, "proba_test": proba_test})
    return out


def _apply_best(
    plist_path: Path,
    cmd_key: str,
    best: dict[str, float],
) -> str:
    """가장 좋은 후보 값을 launch 설정에 저장한다.

    왜 필요하냐면: 다음 실행부터 그 값이 바로 쓰이게 하려고.
    """
    data = plistlib.loads(plist_path.read_bytes())
    args = data.get("ProgramArguments", [])
    if len(args) < 3:
        raise RuntimeError("Unexpected ProgramArguments format.")
    cmd = str(args[2])
    safe = _apply_guardrails(
        {
            "--long-threshold": float(best["long_threshold"]),
            "--short-threshold": float(best["short_threshold"]),
            "--min-prob-gap": float(best["min_prob_gap"]),
            "--stop-atr-mult": float(best["stop_atr_mult"]),
            "--take-atr-mult": float(best["take_atr_mult"]),
            "--trailing-stop-atr": float(best["trailing_stop_atr"]),
            "--partial-take-profit-atr": float(best["partial_take_profit_atr"]),
            "--partial-take-profit-frac": float(best["partial_take_profit_frac"]),
        }
    )
    cmd = _upsert_arg_in_cmd(cmd, "--long-threshold", f"{safe['--long-threshold']:.2f}")
    cmd = _upsert_arg_in_cmd(cmd, "--short-threshold", f"{safe['--short-threshold']:.2f}")
    cmd = _upsert_arg_in_cmd(cmd, "--min-prob-gap", f"{safe['--min-prob-gap']:.3f}")
    cmd = _upsert_arg_in_cmd(cmd, "--stop-atr-mult", f"{safe['--stop-atr-mult']:.2f}")
    cmd = _upsert_arg_in_cmd(cmd, "--take-atr-mult", f"{safe['--take-atr-mult']:.2f}")
    cmd = _upsert_arg_in_cmd(cmd, "--trailing-stop-atr", f"{safe['--trailing-stop-atr']:.2f}")
    cmd = _upsert_arg_in_cmd(cmd, "--partial-take-profit-atr", f"{safe['--partial-take-profit-atr']:.2f}")
    cmd = _upsert_arg_in_cmd(cmd, "--partial-take-profit-frac", f"{safe['--partial-take-profit-frac']:.2f}")
    args[2] = cmd
    data["ProgramArguments"] = args
    plist_path.write_bytes(plistlib.dumps(data))
    return cmd


def _apply_patch_args(plist_path: Path, patch: dict[str, float]) -> str:
    """패치 값을 launch 설정에 적용한다.

    왜 필요하냐면: 큰 재배포 없이 필요한 수정만 바로 넣기 위해서다.
    """
    patch = _apply_guardrails(patch)
    data = plistlib.loads(plist_path.read_bytes())
    args = data.get("ProgramArguments", [])
    if len(args) < 3:
        raise RuntimeError("Unexpected ProgramArguments format.")
    cmd = str(args[2])
    for k, v in patch.items():
        if isinstance(v, int) or k in INT_FLAGS:
            try:
                iv = int(round(float(v)))
            except Exception:
                iv = int(v)
            cmd = _upsert_arg_in_cmd(cmd, k, str(iv))
        elif isinstance(v, float):
            if k in {"--long-threshold", "--short-threshold"}:
                cmd = _upsert_arg_in_cmd(cmd, k, f"{v:.2f}")
            elif k in {"--min-prob-gap", "--min-expected-edge"}:
                cmd = _upsert_arg_in_cmd(cmd, k, f"{v:.4f}")
            elif k in {"--stop-atr-mult"}:
                cmd = _upsert_arg_in_cmd(cmd, k, f"{v:.2f}")
            else:
                cmd = _upsert_arg_in_cmd(cmd, k, f"{v}")
        else:
            cmd = _upsert_arg_in_cmd(cmd, k, str(v))
    args[2] = cmd
    data["ProgramArguments"] = args
    plist_path.write_bytes(plistlib.dumps(data))
    return cmd


def _single_trade_patch(base: dict[str, str], grade: float) -> dict[str, float]:
    """가장 최근 거래 점수로 빠른 수정안을 만든다.

    왜 필요하냐면: 나쁜 흐름을 빨리 잡아내기 위해서다.
    """
    long_t = _to_float(base.get("--long-threshold", 0.53), 0.53)
    short_t = _to_float(base.get("--short-threshold", 0.53), 0.53)
    min_gap = _to_float(base.get("--min-prob-gap", 0.015), 0.015)
    min_edge = _to_float(base.get("--min-expected-edge", 0.0009), 0.0009)
    stop_atr = _to_float(base.get("--stop-atr-mult", 1.2), 1.2)
    take_atr = _to_float(base.get("--take-atr-mult", 3.0), 3.0)
    trail_atr = _to_float(base.get("--trailing-stop-atr", 0.9), 0.9)
    pmax = _to_int(base.get("--pyramid-max-adds", 3), 3)

    patch: dict[str, float] = {}
    # 최근 거래가 좋으면 조금 공격적으로, 나쁘면 조금 보수적으로 바꾼다.
    if grade >= 85.0:
        patch["--long-threshold"] = max(0.50, long_t - 0.015)
        patch["--short-threshold"] = max(0.50, short_t - 0.015)
        patch["--min-prob-gap"] = max(0.005, min_gap - 0.003)
        patch["--min-expected-edge"] = max(0.0002, min_edge - 0.00015)
        patch["--take-atr-mult"] = min(6.0, take_atr + 0.4)
        patch["--trailing-stop-atr"] = min(1.5, trail_atr + 0.05)
        patch["--pyramid-max-adds"] = min(5, pmax + 1)
    elif grade >= 70.0:
        patch["--long-threshold"] = max(0.50, long_t - 0.01)
        patch["--short-threshold"] = max(0.50, short_t - 0.01)
        patch["--min-prob-gap"] = max(0.005, min_gap - 0.002)
        patch["--min-expected-edge"] = max(0.0003, min_edge - 0.0001)
        patch["--take-atr-mult"] = min(5.0, take_atr + 0.2)
        patch["--pyramid-max-adds"] = min(5, pmax + 1)
    elif grade <= 25.0:
        patch["--long-threshold"] = min(0.65, long_t + 0.015)
        patch["--short-threshold"] = min(0.65, short_t + 0.015)
        patch["--min-prob-gap"] = min(0.06, min_gap + 0.004)
        patch["--min-expected-edge"] = min(0.0035, min_edge + 0.00025)
        patch["--stop-atr-mult"] = min(1.8, stop_atr + 0.15)
        patch["--pyramid-max-adds"] = max(1, pmax - 1)
    elif grade <= 40.0:
        patch["--long-threshold"] = min(0.65, long_t + 0.01)
        patch["--short-threshold"] = min(0.65, short_t + 0.01)
        patch["--min-prob-gap"] = min(0.05, min_gap + 0.003)
        patch["--min-expected-edge"] = min(0.0030, min_edge + 0.0002)
        patch["--stop-atr-mult"] = min(1.6, stop_atr + 0.1)
        patch["--pyramid-max-adds"] = max(1, pmax - 1)
    return patch


def _extract_recent_closes(trades_log_path: Path, limit: int = 30) -> list[dict[str, Any]]:
    """최근 종료 거래에서 수익률과 종료 이유를 읽어온다.

    왜 필요하냐면: 같은 실수를 반복하는지 보려면 종료 기록이 필요해서.
    """
    out: list[dict[str, Any]] = []
    if not trades_log_path.exists():
        return out
    num_pat = r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
    with trades_log_path.open("r", newline="") as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            if str(row.get("event", "")).upper() != "CLOSE":
                continue
            note = str(row.get("note", "") or "")
            m_ret = re.search(rf"ret={num_pat}", note)
            m_reason = re.search(r"reason=([^,]+)", note)
            if not m_ret:
                continue
            out.append(
                {
                    "time": str(row.get("time", "")),
                    "ret": float(m_ret.group(1)),
                    "reason": (m_reason.group(1).strip() if m_reason else ""),
                }
            )
    return out[-limit:]


def _diagnose_repeated_mistakes(closes: list[dict[str, Any]]) -> tuple[str, dict[str, float]]:
    """최근 종료 기록에서 반복 실수 패턴을 찾는다.

    왜 필요하냐면: 실수 종류마다 고치는 방법이 다르기 때문이다.
    """
    if len(closes) < 6:
        return "none", {}
    arr = np.array([float(x.get("ret", 0.0)) for x in closes], dtype=float)
    reasons = [str(x.get("reason", "")).lower() for x in closes]
    n = int(arr.size)
    loss_rate = float((arr <= 0).mean())
    avg_ret = float(arr.mean())
    median_abs = float(np.median(np.abs(arr)))
    protect_ratio = float(sum(1 for r in reasons if r.startswith("protect")) / max(1, n))
    stop_ratio = float(sum(1 for r in reasons if r.startswith("stop_loss")) / max(1, n))
    reversal_ratio = float(sum(1 for r in reasons if r.startswith("reversal")) / max(1, n))
    metrics = {
        "n": float(n),
        "loss_rate": loss_rate,
        "avg_ret": avg_ret,
        "median_abs_ret": median_abs,
        "protect_ratio": protect_ratio,
        "stop_ratio": stop_ratio,
        "reversal_ratio": reversal_ratio,
    }
    if loss_rate >= 0.70 and avg_ret <= -0.00010 and median_abs <= 0.00070 and (protect_ratio >= 0.60 or stop_ratio >= 0.50):
        return "churn_loss", metrics
    if loss_rate >= 0.60 and reversal_ratio >= 0.40 and avg_ret < 0:
        return "reversal_whipsaw", metrics
    return "none", metrics


def _correction_patch(base: dict[str, str], mode: str, streak: int) -> dict[str, float]:
    """찾은 실수 패턴에 맞는 수정값을 만든다.

    왜 필요하냐면: 손실 구간에서 같은 기준으로 대응하려고.
    """
    if mode == "none":
        return {}
    long_t = _to_float(base.get("--long-threshold", 0.55), 0.55)
    short_t = _to_float(base.get("--short-threshold", 0.55), 0.55)
    min_gap = _to_float(base.get("--min-prob-gap", 0.02), 0.02)
    min_edge = _to_float(base.get("--min-expected-edge", 0.0010), 0.0010)
    stop_atr = _to_float(base.get("--stop-atr-mult", 1.2), 1.2)
    trail_atr = _to_float(base.get("--trailing-stop-atr", 0.9), 0.9)
    ptp_atr = _to_float(base.get("--partial-take-profit-atr", 1.2), 1.2)
    ptp_frac = _to_float(base.get("--partial-take-profit-frac", 0.2), 0.2)
    pmax = _to_int(base.get("--pyramid-max-adds", 3), 3)
    conf_floor = _to_float(base.get("--always-in-market-conf-floor", 0.56), 0.56)
    ma7_buf = _to_float(base.get("--ma7-flip-buffer-atr", 0.08), 0.08)
    ma7_conf = _to_float(base.get("--ma7-flip-conf-threshold", 0.56), 0.56)
    ma7_bars = _to_int(base.get("--ma7-flip-confirm-bars", 2), 2)
    k = max(1, min(3, streak))

    if mode == "churn_loss":
        return {
            "--long-threshold": min(0.72, long_t + 0.01 * k),
            "--short-threshold": min(0.72, short_t + 0.01 * k),
            "--min-prob-gap": min(0.08, min_gap + 0.004 * k),
            "--min-expected-edge": min(0.0050, min_edge + 0.0003 * k),
            "--stop-atr-mult": min(2.2, stop_atr + 0.15 * k),
            "--trailing-stop-atr": min(2.0, trail_atr + 0.10 * k),
            "--partial-take-profit-atr": min(3.0, ptp_atr + 0.25 * k),
            "--partial-take-profit-frac": max(0.10, ptp_frac - 0.04 * k),
            "--pyramid-max-adds": max(1, pmax - k),
            "--always-in-market-conf-floor": min(0.75, conf_floor + 0.02 * k),
            "--protect-loss-cooldown-bars": min(6, 2 + k),
            "--ma7-flip-enabled": 1,
            "--ma7-flip-buffer-atr": min(0.30, ma7_buf + 0.03 * k),
            "--ma7-flip-conf-threshold": min(0.74, ma7_conf + 0.02 * k),
            "--ma7-flip-confirm-bars": min(4, ma7_bars + 1),
        }
    return {
        "--long-threshold": min(0.75, long_t + 0.015 * k),
        "--short-threshold": min(0.75, short_t + 0.015 * k),
        "--min-prob-gap": min(0.08, min_gap + 0.006 * k),
        "--min-expected-edge": min(0.0060, min_edge + 0.0004 * k),
        "--stop-atr-mult": min(2.3, stop_atr + 0.20 * k),
        "--pyramid-max-adds": max(1, pmax - k),
        "--always-in-market-conf-floor": min(0.78, conf_floor + 0.03 * k),
        "--protect-loss-cooldown-bars": min(8, 2 + k),
        "--ma7-flip-enabled": 1,
        "--ma7-flip-buffer-atr": min(0.35, ma7_buf + 0.04 * k),
        "--ma7-flip-conf-threshold": min(0.78, ma7_conf + 0.03 * k),
        "--ma7-flip-confirm-bars": min(4, ma7_bars + 1),
    }


def _patch_changes(base: dict[str, str], patch: dict[str, float]) -> bool:
    """패치가 실제 값을 바꾸는지 확인한다.

    왜 필요하냐면: 바뀐 게 없는데 재시작하는 일을 막으려고.
    """
    if not patch:
        return False
    for k, v in patch.items():
        cur = base.get(k)
        if cur is None:
            return True
        try:
            if abs(float(cur) - float(v)) > 1e-9:
                return True
        except Exception:
            if str(cur) != str(v):
                return True
    return False


def _replay_opportunity_patch(
    *,
    base: dict[str, str],
    training_path: Path,
    symbol: str,
    interval: str,
    lookback: int,
) -> tuple[dict[str, float], dict[str, float]]:
    """지난 거래를 다시 보며 놓친 수익 기회를 찾고 수정값을 만든다.

    왜 필요하냐면: 승패만 보면 놓치는 개선점을 찾기 위해서다.
    """
    metrics: dict[str, float] = {}
    patch: dict[str, float] = {}
    if not training_path.exists():
        return patch, metrics
    try:
        df = pd.read_csv(training_path)
    except Exception:
        return patch, metrics
    if df.empty or ("entry_time" not in df.columns) or ("exit_time" not in df.columns):
        return patch, metrics
    for c in ("entry_time", "exit_time"):
        df[c] = pd.to_datetime(df[c], utc=True, errors="coerce")
    for c in ("entry_price", "trade_ret", "side_signal"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["entry_time", "exit_time", "entry_price", "trade_ret", "side_signal"]).copy()
    if df.empty:
        return patch, metrics
    df = df.sort_values("exit_time").tail(max(10, int(lookback))).copy()
    rep: pd.DataFrame | None = None

    # 가능하면 실제 체결 경로 로그로 먼저 계산한다.
    path_log = training_path.parent / "trade_path_log.csv"
    if path_log.exists():
        try:
            pl = pd.read_csv(path_log)
            if ("entry_time" in pl.columns) and ("mfe_pct" in pl.columns):
                pl["entry_time"] = pd.to_datetime(pl["entry_time"], utc=True, errors="coerce")
                pl["mfe_pct"] = pd.to_numeric(pl["mfe_pct"], errors="coerce")
                pl = pl.dropna(subset=["entry_time", "mfe_pct"]).copy()
                if not pl.empty:
                    mfe_by_trade = pl.groupby("entry_time", as_index=False)["mfe_pct"].max()
                    merged = df.merge(mfe_by_trade, on="entry_time", how="left")
                    merged["actual"] = pd.to_numeric(merged["trade_ret"], errors="coerce")
                    merged["best"] = pd.to_numeric(merged["mfe_pct"], errors="coerce")
                    merged = merged.dropna(subset=["actual", "best"]).copy()
                    if len(merged) >= min(8, len(df)):
                        rep = pd.DataFrame(
                            {
                                "actual": merged["actual"].astype(float),
                                "best": merged["best"].astype(float),
                            }
                        )
                        rep["opp"] = rep["best"] - rep["actual"]
                        metrics["source"] = "trade_path_log"
        except Exception:
            rep = None

    # 로그가 부족하면 캔들 데이터로 대신 계산한다.
    if rep is None or rep.empty:
        start = pd.Timestamp(df["entry_time"].min()) - pd.Timedelta(minutes=5)
        end = pd.Timestamp(df["exit_time"].max()) + pd.Timedelta(minutes=5)
        days = max(2, int(np.ceil((end - start).total_seconds() / 86400.0)) + 1)
        try:
            bars = load_ohlcv(symbol=symbol, interval=interval, lookback_days=days)
        except Exception:
            return patch, metrics
        bars = bars[(bars["open_time"] >= start) & (bars["open_time"] <= end)].copy()
        if bars.empty:
            return patch, metrics

        rows: list[dict[str, float]] = []
        for _, r in df.iterrows():
            ep = float(r["entry_price"])
            if not np.isfinite(ep) or ep <= 0:
                continue
            side = int(r["side_signal"])
            w = bars[(bars["open_time"] >= r["entry_time"]) & (bars["open_time"] <= r["exit_time"])]
            if w.empty:
                continue
            if side == 1:
                best = float((float(w["high"].max()) - ep) / ep)
            else:
                best = float((ep - float(w["low"].min())) / ep)
            actual = float(r["trade_ret"])
            rows.append({"actual": actual, "best": best, "opp": best - actual})
        if not rows:
            return patch, metrics
        rep = pd.DataFrame(rows)
        metrics["source"] = "market_replay"
    avg_actual = float(rep["actual"].mean())
    avg_best = float(rep["best"].mean())
    avg_opp = float(rep["opp"].mean())
    positive_best_ratio = float((rep["best"] > 0).mean())
    missed_big_ratio = float(((rep["best"] >= 0.0015) & (rep["actual"] <= 0.0003)).mean())
    metrics = {
        "n": float(len(rep)),
        "avg_actual": avg_actual,
        "avg_best": avg_best,
        "avg_opportunity": avg_opp,
        "positive_best_ratio": positive_best_ratio,
        "missed_big_ratio": missed_big_ratio,
    }

    trail = _to_float(base.get("--trailing-stop-atr", 1.6), 1.6)
    stop = _to_float(base.get("--stop-atr-mult", 2.8), 2.8)
    take = _to_float(base.get("--take-atr-mult", 5.2), 5.2)
    ptp_frac = _to_float(base.get("--partial-take-profit-frac", 0.10), 0.10)
    conf_reduce_thr = _to_float(base.get("--conf-reduce-threshold", 0.53), 0.53)
    conf_reduce_min = _to_float(base.get("--conf-reduce-frac-min", 0.10), 0.10)
    conf_reduce_max = _to_float(base.get("--conf-reduce-frac-max", 0.35), 0.35)
    conf_add_thr = _to_float(base.get("--conf-add-threshold", 0.62), 0.62)
    ma7_buf = _to_float(base.get("--ma7-flip-buffer-atr", 0.08), 0.08)
    ma7_conf = _to_float(base.get("--ma7-flip-conf-threshold", 0.56), 0.56)
    ma7_bars = _to_int(base.get("--ma7-flip-confirm-bars", 2), 2)

    if avg_opp >= 0.0010 and positive_best_ratio >= 0.85:
        patch["--take-atr-mult"] = min(8.0, take + 0.8)
        patch["--trailing-stop-atr"] = min(4.0, max(trail, stop) + 0.4)
        patch["--stop-atr-mult"] = min(4.5, stop + 0.3)
        patch["--partial-take-profit-frac"] = max(0.05, ptp_frac - 0.03)
        patch["--conf-reduce-threshold"] = max(0.45, conf_reduce_thr - 0.03)
        patch["--conf-reduce-frac-min"] = max(0.05, conf_reduce_min - 0.02)
        patch["--conf-reduce-frac-max"] = max(0.15, conf_reduce_max - 0.05)
        patch["--conf-add-threshold"] = min(0.72, conf_add_thr + 0.01)
        patch["--ma7-flip-enabled"] = 1
        patch["--ma7-flip-buffer-atr"] = max(0.02, ma7_buf - 0.02)
        patch["--ma7-flip-conf-threshold"] = max(0.52, ma7_conf - 0.02)
        patch["--ma7-flip-confirm-bars"] = max(1, ma7_bars - 1)
    if missed_big_ratio >= 0.45:
        patch["--take-atr-mult"] = min(9.0, max(_to_float(patch.get("--take-atr-mult", take), take), take + 1.2))
        patch["--trailing-stop-atr"] = min(4.5, max(_to_float(patch.get("--trailing-stop-atr", trail), trail), stop + 0.8))
        patch["--partial-take-profit-frac"] = max(0.05, min(_to_float(patch.get("--partial-take-profit-frac", ptp_frac), ptp_frac), 0.08))
        patch["--ma7-flip-buffer-atr"] = max(0.02, _to_float(patch.get("--ma7-flip-buffer-atr", ma7_buf), ma7_buf) - 0.01)
        patch["--ma7-flip-conf-threshold"] = max(0.50, _to_float(patch.get("--ma7-flip-conf-threshold", ma7_conf), ma7_conf) - 0.01)
        patch["--ma7-flip-confirm-bars"] = max(1, _to_int(patch.get("--ma7-flip-confirm-bars", ma7_bars), ma7_bars))

    return patch, metrics


def _restart_trader(plist_path: Path) -> None:
    """launch agent를 다시 불러와 새 값이 적용되게 한다.

    왜 필요하냐면: 파일만 바꾸면 바로 적용되지 않기 때문이다.
    """
    subprocess.run(["launchctl", "unload", "-w", str(plist_path)], check=False)
    subprocess.run(["launchctl", "load", "-w", str(plist_path)], check=True)


def main() -> None:
    """감독봇 한 바퀴를 돈다: 점검, 수정, 테스트, 적용, 저장.

    왜 필요하냐면: 같은 순서로 처리해야 결과가 안정적이기 때문이다.
    """
    # 1) 옵션을 읽고 파일 위치를 정한다.
    p = argparse.ArgumentParser(description="Supervisor bot: evaluate and deploy better params")
    p.add_argument("--plist", default="/Users/wma/Library/LaunchAgents/com.wma.tradingbot.plist")
    p.add_argument("--state", default=str(ROOT / "artifacts" / "supervisor_state.json"))
    p.add_argument("--log", default=str(ROOT / "artifacts" / "supervisor.log"))
    p.add_argument("--lookback-days", type=int, default=30)
    p.add_argument("--train-days", type=int, default=10)
    p.add_argument("--test-days", type=int, default=3)
    p.add_argument("--step-days", type=int, default=1)
    p.add_argument("--windows", type=int, default=6)
    p.add_argument("--min-improve", type=float, default=0.02)
    p.add_argument("--training-trades", default=str(ROOT / "artifacts" / "training_trades.csv"))
    p.add_argument("--trades-log", default=str(ROOT / "artifacts" / "testnet_trades.csv"))
    p.add_argument("--review-script", default=str(ROOT / "scripts" / "review_trades.py"))
    p.add_argument("--review-summary", default=str(ROOT / "artifacts" / "review_summary.json"))
    p.add_argument("--review-lookback", type=int, default=60)
    p.add_argument("--replay-lookback", type=int, default=40)
    p.add_argument("--on-new-trade-only", type=int, default=1)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    plist_path = Path(args.plist)
    state_path = Path(args.state)
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    training_path = Path(args.training_trades)
    trades_log_path = Path(args.trades_log)
    review_script_path = Path(args.review_script)
    review_summary_path = Path(args.review_summary)

    # 2) 지난 상태와 최근 거래 기록을 읽는다.
    prev_state: dict[str, Any] = {}
    if state_path.exists():
        try:
            prev_state = json.loads(state_path.read_text())
        except Exception:
            prev_state = {}
    last_seen_trade_count = int(prev_state.get("last_seen_trade_count", -1))
    training_trade_count = 0
    close_trade_count = 0
    trade_count = 0
    latest_trade_row: dict[str, str] | None = None
    latest_event_trade: dict[str, str] | None = None
    if training_path.exists():
        try:
            # 제목 줄을 빼고 실제 거래 줄 수를 센다.
            training_trade_count = max(0, sum(1 for _ in training_path.open("r")) - 1)
            with training_path.open("r", newline="") as f:
                rdr = csv.DictReader(f)
                for row in rdr:
                    latest_trade_row = row
        except Exception:
            training_trade_count = 0
            latest_trade_row = None
    if trades_log_path.exists():
        try:
            with trades_log_path.open("r", newline="") as f:
                rdr = csv.DictReader(f)
                for row in rdr:
                    ev = str(row.get("event", "")).upper()
                    if ev == "CLOSE":
                        close_trade_count += 1
                    if ev in {"REWARD", "CLOSE"}:
                        latest_event_trade = row
        except Exception:
            latest_event_trade = None
    # 학습 로그가 누락돼도 CLOSE 이벤트를 기준으로 새 거래를 감지한다.
    trade_count = max(training_trade_count, close_trade_count)

    # 3) 새로 끝난 거래가 없으면 바로 끝낸다(옵션).
    if int(args.on_new_trade_only) == 1 and trade_count <= last_seen_trade_count:
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "action": "skip_no_new_trade",
            "trade_count": trade_count,
            "last_seen_trade_count": last_seen_trade_count,
            "training_trade_count": training_trade_count,
            "close_trade_count": close_trade_count,
            "cmd_changed": False,
        }
        with log_path.open("a") as f:
            f.write(json.dumps(payload, ensure_ascii=True) + "\n")
        state_path.write_text(json.dumps(payload, indent=2))
        print(json.dumps(payload, indent=2))
        return

    # 4) 지금 실행 중인 값들을 읽고 패치 큐를 준비한다.
    raw_plist = plistlib.loads(plist_path.read_bytes())
    cmd = str(raw_plist["ProgramArguments"][2])
    base = _parse_testnet_args_from_cmd(cmd)
    fee_bps = _to_float(base.get("--fee-bps", 5.0), 5.0)
    slippage_bps = _to_float(base.get("--slippage-bps", 2.0), 2.0)
    round_trip_cost = 2.0 * (fee_bps + slippage_bps) / 10000.0
    pending_patch: dict[str, float] = {}

    def _queue_patch(patch: dict[str, float]) -> bool:
        """값이 진짜 바뀔 때만 패치를 큐에 넣는다.

        왜 필요하냐면: 여러 수정안을 중복 없이 깔끔하게 합치기 위해서다.
        """
        nonlocal base, pending_patch
        safe = _apply_guardrails(patch)
        if not safe:
            return False
        if not _patch_changes(base, safe):
            return False
        pending_patch.update(safe)
        base = _apply_patch_to_base_args(base, safe)
        return True

    # 5) 반복 실수 교정 + 최근 1건 빠른 피드백을 적용한다.
    correction_closes = _extract_recent_closes(trades_log_path, limit=30)
    correction_mode, correction_metrics = _diagnose_repeated_mistakes(correction_closes)
    prev_mode = str(prev_state.get("correction_mode", "none"))
    prev_streak = int(prev_state.get("correction_streak", 0))
    correction_streak = (prev_streak + 1) if (correction_mode != "none" and correction_mode == prev_mode) else (1 if correction_mode != "none" else 0)
    correction_patch = _apply_guardrails(_correction_patch(base, correction_mode, correction_streak))
    correction_changed = _queue_patch(correction_patch) if correction_mode != "none" else False
    correction_applied = bool(correction_changed and (not args.dry_run))
    single_trade_grade_100 = None
    single_trade_patch = {}
    single_trade_applied = False
    single_trade_ret = None
    single_trade_reason = ""
    if latest_event_trade is not None:
        try:
            ev = str(latest_event_trade.get("event", "")).upper()
            note = str(latest_event_trade.get("note", "") or "")
            num_pat = r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
            if ev == "REWARD" and "reward=" in note:
                m_ret = re.search(rf"ret={num_pat}", note)
                m_reason = re.search(r"reason=([^,]+)", note)
                single_trade_ret = float(m_ret.group(1)) if m_ret else 0.0
                single_trade_reason = m_reason.group(1).strip() if m_reason else ""
            elif ev == "CLOSE" and "ret=" in note:
                m_ret = re.search(rf"ret={num_pat}", note)
                m_reason = re.search(r"reason=([^,]+)", note)
                single_trade_ret = float(m_ret.group(1)) if m_ret else 0.0
                single_trade_reason = m_reason.group(1).strip() if m_reason else ""
            else:
                single_trade_ret = None
        except Exception:
            single_trade_ret = None
    if single_trade_ret is None and latest_trade_row is not None:
        try:
            single_trade_ret = float(latest_trade_row.get("trade_ret", "0.0") or 0.0)
            single_trade_reason = str(latest_trade_row.get("close_reason", "") or "")
        except Exception:
            single_trade_ret = None
    if single_trade_ret is not None:
        try:
            single_trade_grade_100 = single_trade_grade(single_trade_ret, single_trade_reason, round_trip_cost)
            single_trade_patch = _single_trade_patch(base, single_trade_grade_100)
            single_trade_changed = _queue_patch(single_trade_patch) if single_trade_patch else False
            single_trade_applied = bool(single_trade_changed and (not args.dry_run))
        except Exception:
            single_trade_grade_100 = None
            single_trade_patch = {}
            single_trade_applied = False

    # 6) 외부 리뷰 결과를 읽어 추천 수정값을 합친다.
    review_ok = False
    review_reason = "not_run"
    review_summary: dict[str, Any] = {}
    review_patch: dict[str, float] = {}
    review_applied = False
    try:
        def _run_review(target: Path) -> dict[str, Any]:
            subprocess.run(
                [
                    os.sys.executable,
                    str(review_script_path),
                    "--trades",
                    str(target),
                    "--out",
                    str(review_summary_path),
                    "--lookback",
                    str(max(10, int(args.review_lookback))),
                ],
                check=False,
            )
            if not review_summary_path.exists():
                return {"ok": False, "reason": "review_summary_not_written", "summary": {}, "recommended_patch": {}}
            try:
                return json.loads(review_summary_path.read_text())
            except Exception:
                return {"ok": False, "reason": "review_summary_parse_error", "summary": {}, "recommended_patch": {}}

        review_target = training_path
        enriched = training_path.parent / "training_trades_enriched.csv"
        if review_script_path.exists():
            review_json = _run_review(enriched) if enriched.exists() else _run_review(training_path)
            if (not bool(review_json.get("ok", False))) and str(review_json.get("reason", "")) in {
                "no_rows",
                "missing_required_columns",
            }:
                review_json = _run_review(training_path)
            review_ok = bool(review_json.get("ok", False))
            review_reason = str(review_json.get("reason", "unknown"))
            review_summary = dict(review_json.get("summary", {}) or {})
            raw_patch = dict(review_json.get("recommended_patch", {}) or {})
            review_patch = {}
            for k, v in raw_patch.items():
                key = str(k)
                if key in INT_FLAGS:
                    review_patch[key] = int(round(float(v)))
                else:
                    review_patch[key] = float(v)
            review_changed = _queue_patch(review_patch) if review_patch else False
            review_applied = bool(review_changed and (not args.dry_run))
        else:
            review_reason = "review_script_not_found"
    except Exception as exc:
        review_ok = False
        review_reason = f"review_error:{exc}"

    # 7) 리플레이로 놓친 수익 기회를 찾아 개선한다.
    replay_patch: dict[str, float] = {}
    replay_metrics: dict[str, float] = {}
    replay_applied = False
    try:
        replay_target = training_path.parent / "training_trades_enriched.csv"
        if replay_target.exists():
            replay_patch, replay_metrics = _replay_opportunity_patch(
                base=base,
                training_path=replay_target,
                symbol=base.get("--symbol", "BTCUSDT"),
                interval=base.get("--interval", "1m"),
                lookback=max(12, int(args.replay_lookback)),
            )
        if not replay_metrics:
            replay_patch, replay_metrics = _replay_opportunity_patch(
                base=base,
                training_path=training_path,
                symbol=base.get("--symbol", "BTCUSDT"),
                interval=base.get("--interval", "1m"),
                lookback=max(12, int(args.replay_lookback)),
            )
        replay_changed = _queue_patch(replay_patch) if replay_patch else False
        replay_applied = bool(replay_changed and (not args.dry_run))
    except Exception:
        replay_patch = {}
        replay_metrics = {}
        replay_applied = False

    # 8) 여러 후보를 테스트해 점수가 좋은 값을 찾는다.
    symbol = base.get("--symbol", "BTCUSDT")
    interval = base.get("--interval", "1m")
    raw = load_ohlcv(symbol=symbol, interval=interval, lookback_days=args.lookback_days)
    feat = add_features(raw, atr_window=14)
    feat["label"] = triple_barrier_labels(
        feat,
        horizon=24,
        up_atr_mult=2.0,
        down_atr_mult=1.2,
    )
    feat = feat.dropna(subset=FEATURE_COLUMNS + ["label", "atr"]).reset_index(drop=True)
    eval_windows = _prepare_eval_windows(
        feat,
        train_days=args.train_days,
        test_days=args.test_days,
        step_days=args.step_days,
        windows=args.windows,
        barrier_horizon=24,
    )

    candidates = _candidate_values(base)
    results: list[dict[str, Any]] = []
    for c in candidates:
        score, summary = _evaluate_candidate(
            c,
            symbol=symbol,
            interval=interval,
            eval_windows=eval_windows,
            train_days=args.train_days,
            test_days=args.test_days,
            round_trip_cost=round_trip_cost,
        )
        row = {"candidate": c, "score": score, "summary": summary}
        results.append(row)

    results.sort(key=lambda x: x["score"], reverse=True)
    best = results[0]
    current = next((r for r in results if r["candidate"] == candidates[0]), results[-1])
    improve = float(best["score"] - current["score"])

    # 9) 고른 수정값을 적용하고 필요하면 트레이더를 다시 시작한다.
    action = "hold"
    new_cmd = cmd
    queued_patch_applied = False
    best_ret = float(best.get("summary", {}).get("total_return", -1.0))
    cur_ret = float(current.get("summary", {}).get("total_return", -1.0))
    best_score = float(best.get("score", -1e9))
    cur_score = float(current.get("score", -1e9))
    profitable_upgrade = best_ret > max(0.0, cur_ret + 0.0002)
    meaningful_upgrade = (best_score > cur_score) and (improve >= args.min_improve)
    plist_updated = False
    if not args.dry_run:
        if pending_patch:
            new_cmd = _apply_patch_args(plist_path, pending_patch)
            plist_updated = True
            queued_patch_applied = True
        if meaningful_upgrade and profitable_upgrade:
            new_cmd = _apply_best(plist_path, "ProgramArguments", best["candidate"])
            plist_updated = True
            action = "deploy"
        if plist_updated:
            _restart_trader(plist_path)
            raw_plist = plistlib.loads(plist_path.read_bytes())
            cmd = str(raw_plist["ProgramArguments"][2])
            base = _parse_testnet_args_from_cmd(cmd)

    # 10) 이번 결정 내용을 저장해 다음에 이어서 쓴다.
    payload = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "action": action,
        "trade_count": trade_count,
        "last_seen_trade_count": trade_count,
        "training_trade_count": training_trade_count,
        "close_trade_count": close_trade_count,
        "correction_mode": correction_mode,
        "correction_streak": correction_streak,
        "correction_metrics": correction_metrics,
        "correction_patch": correction_patch,
        "correction_applied": correction_applied,
        "single_trade_ret": single_trade_ret,
        "single_trade_reason": single_trade_reason,
        "single_trade_grade_100": single_trade_grade_100,
        "single_trade_patch": single_trade_patch,
        "single_trade_applied": single_trade_applied,
        "review_ok": review_ok,
        "review_reason": review_reason,
        "review_summary": review_summary,
        "review_patch": review_patch,
        "review_applied": review_applied,
        "replay_metrics": replay_metrics,
        "replay_patch": replay_patch,
        "replay_applied": replay_applied,
        "pending_patch": pending_patch,
        "queued_patch_applied": queued_patch_applied,
        "improve": improve,
        "current": current,
        "current_grade_100": _grade_100(current.get("summary", {}), round_trip_cost=round_trip_cost),
        "best": best,
        "best_grade_100": _grade_100(best.get("summary", {}), round_trip_cost=round_trip_cost),
        "top5": results[:5],
        "cmd_changed": bool(plist_updated),
    }
    with log_path.open("a") as f:
        f.write(json.dumps(payload, ensure_ascii=True) + "\n")
    state_path.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
