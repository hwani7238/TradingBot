# TraidingBot MVP (Binance Futures BTCUSDT)

이 프로젝트는 BTCUSDT 무기한 선물용 최소 파이프라인입니다.

- 데이터 수집: Binance Futures Klines
- 피처 생성: 수익률, EMA, RSI, ATR, 변동성
- 라벨링: Triple Barrier (Long/Short/No-trade)
- 모델: `HistGradientBoostingClassifier`
- 백테스트: 수수료/슬리피지/ATR 기반 손절·익절 반영

## 빠른 시작

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 -m tradingbot.main run \
  --interval 5m \
  --lookback-days 120 \
  --train-days 90 \
  --test-days 30
```

## 페이퍼 트레이딩 데모

```bash
python3 -m tradingbot.main paper \
  --interval 1m \
  --trend-intervals 5m,15m \
  --trend-required 2 \
  --lookback-days 120 \
  --stop-atr-mult 1.2 \
  --take-atr-mult 2.0 \
  --min-prob-gap 0.08 \
  --min-expected-edge 0.0005 \
  --max-trades-per-day 4 \
  --cooldown-bars-after-loss 3 \
  --loops 100 \
  --retrain-every 24 \
  --out-dir artifacts
```

- 결과 로그:
  - `artifacts/paper_trades.csv`
  - `artifacts/paper_status.csv`

## 바이낸스 테스트넷 자동매매 데모

```bash
export BINANCE_API_KEY=your_testnet_key
export BINANCE_API_SECRET=your_testnet_secret

python3 -m tradingbot.main testnet \
  --symbol BTCUSDT \
  --interval 1m \
  --trend-intervals 5m,15m \
  --trend-required 2 \
  --stop-atr-mult 1.2 \
  --take-atr-mult 2.0 \
  --min-prob-gap 0.08 \
  --min-expected-edge 0.0005 \
  --max-trades-per-day 4 \
  --cooldown-bars-after-loss 3 \
  --notional-usdt 100 \
  --leverage 2 \
  --loops 100 \
  --retrain-every 24 \
  --out-dir artifacts \
  --confirm-testnet yes
```

- 결과 로그:
  - `artifacts/testnet_trades.csv`
  - `artifacts/testnet_status.csv`
  - `artifacts/testnet_daily_report.csv`
- 주의:
  - `testnet` 명령은 실제로 Binance Futures TESTNET 주문을 전송합니다.
  - 실계정(mainnet) 키는 사용하지 마세요.
  - 기존 로그 파일 포맷이 다르면 `artifacts/testnet_*.csv`를 삭제 후 재실행하세요.
  - 트레이드 단위 학습 데이터는 `artifacts/training_trades.csv`에 누적됩니다.

## 워크포워드 검증

```bash
python3 scripts/walk_forward.py \
  --symbol BTCUSDT \
  --interval 1m \
  --lookback-days 60 \
  --train-days 20 \
  --test-days 5 \
  --step-days 2 \
  --windows 10 \
  --out-dir artifacts
```

- 결과:
  - `artifacts/walkforward_summary.csv`
  - `artifacts/walkforward_summary.json`

## 우상향 지향 필터 (기본 내장)

- `EV(기대수익) > 0` 필터를 통과한 신호만 진입
- 멀티타임프레임 추세 필터: 진입봉(`--interval`) + 상위봉(`--trend-intervals`, 기본 `5m,15m`)
- 손절/익절 비대칭 (`stop_atr_mult` < `take_atr_mult`)으로 RR 개선
- 손실 발생 후 `cooldown` 바 동안 신규 진입 중단
- 하루 최대 거래 횟수 제한
- 신호 강도(`edge`)에 따라 진입 수량 자동 축소/확대

## 주의

- 연구/개발 목적 코드입니다.
- 실거래 전 반드시 장기간 워크포워드와 페이퍼 트레이딩을 진행하세요.

## 상시 실행(LaunchAgent)

- 런타임 경로: `/Users/wma/TraidingBotRuntime`
- 서비스 라벨: `com.wma.tradingbot`
- 상태 확인:
  - `launchctl print "gui/$(id -u)/com.wma.tradingbot" | head -n 40`
  - `pgrep -fal "caffeinate -dimsu /Users/wma/TraidingBotRuntime/.venv/bin/python"`
- 로그:
  - `/Users/wma/TraidingBotRuntime/artifacts/bot_live.log`
  - `/Users/wma/TraidingBotRuntime/artifacts/launchd_stderr.log`
- 중지:
  - `launchctl unload -w /Users/wma/Library/LaunchAgents/com.wma.tradingbot.plist`
- 재시작:
  - `launchctl load -w /Users/wma/Library/LaunchAgents/com.wma.tradingbot.plist`

## 감독봇 (자동 튜닝)

- 역할:
  - 실행봇 파라미터 후보를 워크포워드로 평가
  - 현재값 대비 개선폭이 기준 이상일 때만 자동 배포
  - 배포 시 트레이딩 LaunchAgent 재시작
- 스크립트:
  - `/Users/wma/TraidingBotRuntime/scripts/supervisor_bot.py`
- 상태/로그:
  - `/Users/wma/TraidingBotRuntime/artifacts/supervisor_state.json`
  - `/Users/wma/TraidingBotRuntime/artifacts/supervisor.log`
- 수동 실행:
  - `python /Users/wma/TraidingBotRuntime/scripts/supervisor_bot.py --plist /Users/wma/Library/LaunchAgents/com.wma.tradingbot.plist`
