from __future__ import annotations

import argparse
import json
import os

from tradingbot.config import PipelineConfig


def _resolve_mult(specific: float | None, legacy: float | None, default: float) -> float:
    if specific is not None:
        return float(specific)
    if legacy is not None:
        return float(legacy)
    return float(default)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Binance Futures BTCUSDT MVP pipeline")
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run full training/backtest pipeline")
    run.add_argument("--symbol", default="BTCUSDT")
    run.add_argument("--interval", default="5m")
    run.add_argument("--lookback-days", type=int, default=120)
    run.add_argument("--train-days", type=int, default=90)
    run.add_argument("--test-days", type=int, default=30)
    run.add_argument("--atr-window", type=int, default=14)
    run.add_argument("--barrier-horizon", type=int, default=24)
    run.add_argument("--barrier-atr-mult", type=float, default=None)
    run.add_argument("--stop-atr-mult", type=float, default=None)
    run.add_argument("--take-atr-mult", type=float, default=None)
    run.add_argument("--label-up-atr-mult", type=float, default=None)
    run.add_argument("--label-down-atr-mult", type=float, default=None)
    run.add_argument("--long-threshold", type=float, default=0.60)
    run.add_argument("--short-threshold", type=float, default=0.60)
    run.add_argument("--min-prob-gap", type=float, default=0.08)
    run.add_argument("--min-expected-edge", type=float, default=0.0005)
    run.add_argument("--min-size-scale", type=float, default=0.25)
    run.add_argument("--trend-intervals", default="5m,15m")
    run.add_argument("--trend-required", type=int, default=2)
    run.add_argument("--trend-lookback-days", type=int, default=3)
    run.add_argument("--adaptive-mode", type=int, default=1)
    run.add_argument("--adapt-every", type=int, default=30)
    run.add_argument("--adapt-window", type=int, default=20)
    run.add_argument("--fee-bps", type=float, default=5.0)
    run.add_argument("--slippage-bps", type=float, default=2.0)
    run.add_argument("--risk-per-trade", type=float, default=0.004)
    run.add_argument("--daily-loss-limit", type=float, default=0.02)
    run.add_argument("--max-consecutive-losses", type=int, default=3)
    run.add_argument("--max-trades-per-day", type=int, default=4)
    run.add_argument("--cooldown-bars-after-loss", type=int, default=3)

    paper = sub.add_parser("paper", help="Run paper trading loop with live market data")
    paper.add_argument("--symbol", default="BTCUSDT")
    paper.add_argument("--interval", default="5m")
    paper.add_argument("--lookback-days", type=int, default=120)
    paper.add_argument("--atr-window", type=int, default=14)
    paper.add_argument("--barrier-horizon", type=int, default=24)
    paper.add_argument("--barrier-atr-mult", type=float, default=None)
    paper.add_argument("--stop-atr-mult", type=float, default=None)
    paper.add_argument("--take-atr-mult", type=float, default=None)
    paper.add_argument("--label-up-atr-mult", type=float, default=None)
    paper.add_argument("--label-down-atr-mult", type=float, default=None)
    paper.add_argument("--long-threshold", type=float, default=0.60)
    paper.add_argument("--short-threshold", type=float, default=0.60)
    paper.add_argument("--min-prob-gap", type=float, default=0.08)
    paper.add_argument("--min-expected-edge", type=float, default=0.0005)
    paper.add_argument("--min-size-scale", type=float, default=0.25)
    paper.add_argument("--trend-intervals", default="5m,15m")
    paper.add_argument("--trend-required", type=int, default=2)
    paper.add_argument("--trend-lookback-days", type=int, default=3)
    paper.add_argument("--adaptive-mode", type=int, default=1)
    paper.add_argument("--adapt-every", type=int, default=30)
    paper.add_argument("--adapt-window", type=int, default=20)
    paper.add_argument("--fee-bps", type=float, default=5.0)
    paper.add_argument("--slippage-bps", type=float, default=2.0)
    paper.add_argument("--risk-per-trade", type=float, default=0.004)
    paper.add_argument("--daily-loss-limit", type=float, default=0.02)
    paper.add_argument("--max-consecutive-losses", type=int, default=3)
    paper.add_argument("--max-trades-per-day", type=int, default=4)
    paper.add_argument("--cooldown-bars-after-loss", type=int, default=3)
    paper.add_argument("--loops", type=int, default=200)
    paper.add_argument("--poll-seconds", type=int, default=0)
    paper.add_argument("--retrain-every", type=int, default=24)
    paper.add_argument("--out-dir", default="artifacts")

    testnet = sub.add_parser("testnet", help="Run Binance Futures TESTNET auto-trader")
    testnet.add_argument("--symbol", default="BTCUSDT")
    testnet.add_argument("--interval", default="5m")
    testnet.add_argument("--lookback-days", type=int, default=120)
    testnet.add_argument("--atr-window", type=int, default=14)
    testnet.add_argument("--barrier-horizon", type=int, default=24)
    testnet.add_argument("--barrier-atr-mult", type=float, default=None)
    testnet.add_argument("--stop-atr-mult", type=float, default=None)
    testnet.add_argument("--take-atr-mult", type=float, default=None)
    testnet.add_argument("--label-up-atr-mult", type=float, default=None)
    testnet.add_argument("--label-down-atr-mult", type=float, default=None)
    testnet.add_argument("--long-threshold", type=float, default=0.60)
    testnet.add_argument("--short-threshold", type=float, default=0.60)
    testnet.add_argument("--min-prob-gap", type=float, default=0.08)
    testnet.add_argument("--min-expected-edge", type=float, default=0.0005)
    testnet.add_argument("--min-size-scale", type=float, default=0.25)
    testnet.add_argument("--trend-intervals", default="5m,15m")
    testnet.add_argument("--trend-required", type=int, default=2)
    testnet.add_argument("--trend-lookback-days", type=int, default=3)
    testnet.add_argument("--adaptive-mode", type=int, default=1)
    testnet.add_argument("--adapt-every", type=int, default=30)
    testnet.add_argument("--adapt-window", type=int, default=20)
    testnet.add_argument("--fee-bps", type=float, default=5.0)
    testnet.add_argument("--slippage-bps", type=float, default=2.0)
    testnet.add_argument("--risk-per-trade", type=float, default=0.004)
    testnet.add_argument("--daily-loss-limit", type=float, default=0.02)
    testnet.add_argument("--max-consecutive-losses", type=int, default=3)
    testnet.add_argument("--max-trades-per-day", type=int, default=4)
    testnet.add_argument("--cooldown-bars-after-loss", type=int, default=3)
    testnet.add_argument("--loops", type=int, default=200)
    testnet.add_argument("--poll-seconds", type=int, default=0)
    testnet.add_argument("--retrain-every", type=int, default=24)
    testnet.add_argument("--out-dir", default="artifacts")
    testnet.add_argument("--notional-usdt", type=float, default=100.0)
    testnet.add_argument("--leverage", type=int, default=2)
    testnet.add_argument("--market-only", type=int, default=0)
    testnet.add_argument("--pyramid-mode", type=int, default=0)
    testnet.add_argument("--pyramid-step-atr", type=float, default=1.5)
    testnet.add_argument("--pyramid-max-adds", type=int, default=2)
    testnet.add_argument("--pyramid-notional-scale", type=float, default=0.5)
    testnet.add_argument("--partial-take-profit-atr", type=float, default=1.0)
    testnet.add_argument("--partial-take-profit-frac", type=float, default=0.35)
    testnet.add_argument("--trailing-stop-atr", type=float, default=0.8)
    testnet.add_argument("--always-in-market", type=int, default=0)
    testnet.add_argument("--always-in-market-conf-floor", type=float, default=0.55)
    testnet.add_argument("--online-adapt-use-reward", type=int, default=1)
    testnet.add_argument("--degrade-lookback-trades", type=int, default=8)
    testnet.add_argument("--degrade-soft-avg-ret", type=float, default=-0.0015)
    testnet.add_argument("--degrade-hard-avg-ret", type=float, default=-0.0035)
    testnet.add_argument("--degrade-soft-win-rate", type=float, default=0.42)
    testnet.add_argument("--degrade-hard-win-rate", type=float, default=0.32)
    testnet.add_argument("--degrade-pause-bars", type=int, default=8)
    testnet.add_argument("--min-notional-scale", type=float, default=0.30)
    testnet.add_argument("--max-notional-scale", type=float, default=2.00)
    testnet.add_argument("--online-retrain-on-degrade", type=int, default=1)
    testnet.add_argument("--online-retrain-trade-interval", type=int, default=3)
    testnet.add_argument("--online-retrain-min-bars", type=int, default=3)
    testnet.add_argument("--protect-loss-cooldown-bars", type=int, default=2)
    testnet.add_argument("--dynamic-size-by-conf", type=int, default=1)
    testnet.add_argument("--conf-add-threshold", type=float, default=0.62)
    testnet.add_argument("--conf-add-delta", type=float, default=0.03)
    testnet.add_argument("--conf-reduce-threshold", type=float, default=0.53)
    testnet.add_argument("--conf-reduce-frac-min", type=float, default=0.10)
    testnet.add_argument("--conf-reduce-frac-max", type=float, default=0.35)
    testnet.add_argument("--conf-widen-start", type=float, default=0.62)
    testnet.add_argument("--conf-widen-slope", type=float, default=4.0)
    testnet.add_argument("--conf-widen-max-extra-atr", type=float, default=1.2)
    testnet.add_argument("--averaging-mode", type=int, default=1)
    testnet.add_argument("--averaging-step-atr", type=float, default=1.0)
    testnet.add_argument("--averaging-max-adds", type=int, default=2)
    testnet.add_argument("--averaging-notional-scale", type=float, default=0.6)
    testnet.add_argument("--averaging-conf-threshold", type=float, default=0.60)
    testnet.add_argument("--averaging-conf-gap", type=float, default=0.03)
    testnet.add_argument("--ma7-flip-enabled", type=int, default=1)
    testnet.add_argument("--ma7-flip-confirm-bars", type=int, default=2)
    testnet.add_argument("--ma7-flip-buffer-atr", type=float, default=0.08)
    testnet.add_argument("--ma7-flip-conf-threshold", type=float, default=0.56)
    testnet.add_argument("--recovery-mode", type=int, default=1)
    testnet.add_argument("--recovery-step-multiplier", type=float, default=1.45)
    testnet.add_argument("--recovery-max-steps", type=int, default=2)
    testnet.add_argument("--recovery-max-total-scale", type=float, default=2.0)
    testnet.add_argument("--recovery-require-conf", type=float, default=0.60)
    testnet.add_argument("--recovery-require-gap", type=float, default=0.03)
    testnet.add_argument("--recovery-reset-on-win", type=int, default=1)
    testnet.add_argument("--api-key-env", default="BINANCE_API_KEY")
    testnet.add_argument("--api-secret-env", default="BINANCE_API_SECRET")
    testnet.add_argument("--confirm-testnet", default="no")
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "run":
        from tradingbot.pipeline import run_pipeline

        cfg = PipelineConfig(
            symbol=args.symbol,
            interval=args.interval,
            lookback_days=args.lookback_days,
            train_days=args.train_days,
            test_days=args.test_days,
            atr_window=args.atr_window,
            barrier_horizon=args.barrier_horizon,
            barrier_atr_mult=args.barrier_atr_mult if args.barrier_atr_mult is not None else 1.5,
            stop_atr_mult=_resolve_mult(args.stop_atr_mult, args.barrier_atr_mult, 1.2),
            take_atr_mult=_resolve_mult(args.take_atr_mult, args.barrier_atr_mult, 2.0),
            label_up_atr_mult=_resolve_mult(args.label_up_atr_mult, args.barrier_atr_mult, 2.0),
            label_down_atr_mult=_resolve_mult(args.label_down_atr_mult, args.barrier_atr_mult, 1.2),
            long_threshold=args.long_threshold,
            short_threshold=args.short_threshold,
            min_prob_gap=args.min_prob_gap,
            min_expected_edge=args.min_expected_edge,
            min_size_scale=args.min_size_scale,
            trend_intervals=args.trend_intervals,
            trend_required=args.trend_required,
            trend_lookback_days=args.trend_lookback_days,
            adaptive_mode=bool(args.adaptive_mode),
            adapt_every=max(5, int(args.adapt_every)),
            adapt_window=max(8, int(args.adapt_window)),
            fee_bps=args.fee_bps,
            slippage_bps=args.slippage_bps,
            risk_per_trade=args.risk_per_trade,
            daily_loss_limit=args.daily_loss_limit,
            max_consecutive_losses=args.max_consecutive_losses,
            max_trades_per_day=args.max_trades_per_day,
            cooldown_bars_after_loss=args.cooldown_bars_after_loss,
        )
        result = run_pipeline(cfg)
        print(json.dumps(result, indent=2, default=str))
    elif args.command == "paper":
        from tradingbot.paper import default_poll_seconds, run_paper_trading

        cfg = PipelineConfig(
            symbol=args.symbol,
            interval=args.interval,
            lookback_days=args.lookback_days,
            atr_window=args.atr_window,
            barrier_horizon=args.barrier_horizon,
            barrier_atr_mult=args.barrier_atr_mult if args.barrier_atr_mult is not None else 1.5,
            stop_atr_mult=_resolve_mult(args.stop_atr_mult, args.barrier_atr_mult, 1.2),
            take_atr_mult=_resolve_mult(args.take_atr_mult, args.barrier_atr_mult, 2.0),
            label_up_atr_mult=_resolve_mult(args.label_up_atr_mult, args.barrier_atr_mult, 2.0),
            label_down_atr_mult=_resolve_mult(args.label_down_atr_mult, args.barrier_atr_mult, 1.2),
            long_threshold=args.long_threshold,
            short_threshold=args.short_threshold,
            min_prob_gap=args.min_prob_gap,
            min_expected_edge=args.min_expected_edge,
            min_size_scale=args.min_size_scale,
            trend_intervals=args.trend_intervals,
            trend_required=args.trend_required,
            trend_lookback_days=args.trend_lookback_days,
            adaptive_mode=bool(args.adaptive_mode),
            adapt_every=max(5, int(args.adapt_every)),
            adapt_window=max(8, int(args.adapt_window)),
            fee_bps=args.fee_bps,
            slippage_bps=args.slippage_bps,
            risk_per_trade=args.risk_per_trade,
            daily_loss_limit=args.daily_loss_limit,
            max_consecutive_losses=args.max_consecutive_losses,
            max_trades_per_day=args.max_trades_per_day,
            cooldown_bars_after_loss=args.cooldown_bars_after_loss,
        )
        poll_seconds = args.poll_seconds if args.poll_seconds > 0 else default_poll_seconds(args.interval)
        run_paper_trading(
            cfg=cfg,
            loops=args.loops,
            poll_seconds=poll_seconds,
            retrain_every=max(1, args.retrain_every),
            out_dir=args.out_dir,
        )
    elif args.command == "testnet":
        from tradingbot.paper import default_poll_seconds
        from tradingbot.testnet import run_testnet_trading

        if str(args.confirm_testnet).lower() not in {"yes", "y", "true"}:
            raise RuntimeError("testnet mode requires --confirm-testnet yes")

        api_key = os.getenv(args.api_key_env, "")
        api_secret = os.getenv(args.api_secret_env, "")
        if not api_key or not api_secret:
            raise RuntimeError(
                f"Missing API keys. Set env vars {args.api_key_env} and {args.api_secret_env}."
            )

        cfg = PipelineConfig(
            symbol=args.symbol,
            interval=args.interval,
            lookback_days=args.lookback_days,
            atr_window=args.atr_window,
            barrier_horizon=args.barrier_horizon,
            barrier_atr_mult=args.barrier_atr_mult if args.barrier_atr_mult is not None else 1.5,
            stop_atr_mult=_resolve_mult(args.stop_atr_mult, args.barrier_atr_mult, 1.2),
            take_atr_mult=_resolve_mult(args.take_atr_mult, args.barrier_atr_mult, 2.0),
            label_up_atr_mult=_resolve_mult(args.label_up_atr_mult, args.barrier_atr_mult, 2.0),
            label_down_atr_mult=_resolve_mult(args.label_down_atr_mult, args.barrier_atr_mult, 1.2),
            long_threshold=args.long_threshold,
            short_threshold=args.short_threshold,
            min_prob_gap=args.min_prob_gap,
            min_expected_edge=args.min_expected_edge,
            min_size_scale=args.min_size_scale,
            trend_intervals=args.trend_intervals,
            trend_required=args.trend_required,
            trend_lookback_days=args.trend_lookback_days,
            adaptive_mode=bool(args.adaptive_mode),
            adapt_every=max(5, int(args.adapt_every)),
            adapt_window=max(8, int(args.adapt_window)),
            fee_bps=args.fee_bps,
            slippage_bps=args.slippage_bps,
            risk_per_trade=args.risk_per_trade,
            daily_loss_limit=args.daily_loss_limit,
            max_consecutive_losses=args.max_consecutive_losses,
            max_trades_per_day=args.max_trades_per_day,
            cooldown_bars_after_loss=args.cooldown_bars_after_loss,
            market_only=bool(args.market_only),
            pyramid_mode=bool(args.pyramid_mode),
            pyramid_step_atr=max(0.1, float(args.pyramid_step_atr)),
            pyramid_max_adds=max(0, int(args.pyramid_max_adds)),
            pyramid_notional_scale=max(0.1, float(args.pyramid_notional_scale)),
            partial_take_profit_atr=max(0.0, float(args.partial_take_profit_atr)),
            partial_take_profit_frac=min(0.9, max(0.0, float(args.partial_take_profit_frac))),
            trailing_stop_atr=max(0.0, float(args.trailing_stop_atr)),
            always_in_market=bool(args.always_in_market),
            always_in_market_conf_floor=min(0.75, max(0.50, float(args.always_in_market_conf_floor))),
            online_adapt_use_reward=bool(args.online_adapt_use_reward),
            degrade_lookback_trades=max(4, int(args.degrade_lookback_trades)),
            degrade_soft_avg_ret=float(args.degrade_soft_avg_ret),
            degrade_hard_avg_ret=float(args.degrade_hard_avg_ret),
            degrade_soft_win_rate=min(1.0, max(0.0, float(args.degrade_soft_win_rate))),
            degrade_hard_win_rate=min(1.0, max(0.0, float(args.degrade_hard_win_rate))),
            degrade_pause_bars=max(0, int(args.degrade_pause_bars)),
            min_notional_scale=min(2.0, max(0.10, float(args.min_notional_scale))),
            max_notional_scale=min(3.0, max(0.20, float(args.max_notional_scale))),
            online_retrain_on_degrade=bool(args.online_retrain_on_degrade),
            online_retrain_trade_interval=max(1, int(args.online_retrain_trade_interval)),
            online_retrain_min_bars=max(1, int(args.online_retrain_min_bars)),
            protect_loss_cooldown_bars=max(0, int(args.protect_loss_cooldown_bars)),
            dynamic_size_by_conf=bool(args.dynamic_size_by_conf),
            conf_add_threshold=min(0.90, max(0.50, float(args.conf_add_threshold))),
            conf_add_delta=min(0.20, max(0.00, float(args.conf_add_delta))),
            conf_reduce_threshold=min(0.80, max(0.35, float(args.conf_reduce_threshold))),
            conf_reduce_frac_min=min(0.50, max(0.00, float(args.conf_reduce_frac_min))),
            conf_reduce_frac_max=min(0.90, max(0.01, float(args.conf_reduce_frac_max))),
            conf_widen_start=min(0.90, max(0.50, float(args.conf_widen_start))),
            conf_widen_slope=min(20.0, max(0.0, float(args.conf_widen_slope))),
            conf_widen_max_extra_atr=min(3.0, max(0.0, float(args.conf_widen_max_extra_atr))),
            averaging_mode=bool(args.averaging_mode),
            averaging_step_atr=min(6.0, max(0.2, float(args.averaging_step_atr))),
            averaging_max_adds=max(0, int(args.averaging_max_adds)),
            averaging_notional_scale=min(2.5, max(0.10, float(args.averaging_notional_scale))),
            averaging_conf_threshold=min(0.95, max(0.50, float(args.averaging_conf_threshold))),
            averaging_conf_gap=min(0.30, max(0.00, float(args.averaging_conf_gap))),
            ma7_flip_enabled=bool(args.ma7_flip_enabled),
            ma7_flip_confirm_bars=min(5, max(1, int(args.ma7_flip_confirm_bars))),
            ma7_flip_buffer_atr=min(1.0, max(0.0, float(args.ma7_flip_buffer_atr))),
            ma7_flip_conf_threshold=min(0.90, max(0.50, float(args.ma7_flip_conf_threshold))),
            recovery_mode=bool(args.recovery_mode),
            recovery_step_multiplier=min(3.0, max(1.0, float(args.recovery_step_multiplier))),
            recovery_max_steps=max(0, int(args.recovery_max_steps)),
            recovery_max_total_scale=min(5.0, max(1.0, float(args.recovery_max_total_scale))),
            recovery_require_conf=min(0.95, max(0.50, float(args.recovery_require_conf))),
            recovery_require_gap=min(0.30, max(0.00, float(args.recovery_require_gap))),
            recovery_reset_on_win=bool(args.recovery_reset_on_win),
        )
        poll_seconds = args.poll_seconds if args.poll_seconds > 0 else default_poll_seconds(args.interval)
        run_testnet_trading(
            cfg=cfg,
            api_key=api_key,
            api_secret=api_secret,
            loops=args.loops,
            poll_seconds=poll_seconds,
            retrain_every=max(1, args.retrain_every),
            out_dir=args.out_dir,
            notional_usdt=max(5.0, float(args.notional_usdt)),
            leverage=max(1, int(args.leverage)),
        )


if __name__ == "__main__":
    main()
