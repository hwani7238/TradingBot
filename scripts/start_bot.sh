#!/bin/zsh
set -euo pipefail

ROOT="/Users/wma/Documents/TraidingBot"
LOG_DIR="$ROOT/artifacts"
LOG_FILE="$LOG_DIR/bot_live.log"

mkdir -p "$LOG_DIR"
cd "$ROOT"

source "$ROOT/.venv/bin/activate"
set -a
source "$ROOT/.env.testnet"
set +a

# Keep Mac awake while bot runs.
exec /usr/bin/caffeinate -dimsu \
  "$ROOT/.venv/bin/python" -m tradingbot.main testnet \
  --symbol BTCUSDT \
  --interval 1m \
  --trend-intervals 5m,15m \
  --trend-required 1 \
  --trend-lookback-days 3 \
  --lookback-days 30 \
  --long-threshold 0.55 \
  --short-threshold 0.55 \
  --min-prob-gap 0.04 \
  --min-expected-edge 0.0002 \
  --min-size-scale 1.0 \
  --stop-atr-mult 1.0 \
  --take-atr-mult 1.4 \
  --max-trades-per-day 6 \
  --cooldown-bars-after-loss 2 \
  --notional-usdt 200 \
  --leverage 2 \
  --loops 1000000 \
  --poll-seconds 60 \
  --retrain-every 60 \
  --out-dir artifacts \
  --confirm-testnet yes \
  >> "$LOG_FILE" 2>&1
