# XAUT-DIRECTION-1H

Kraken Futures market scanner for one-hour BUY/SELL signals.

## Signal rules

- Log Regression centerline is calculated on log(close) with a 300-candle rolling linear regression; its slope must point in the signal direction.
- RSI(14) with a 9-period simple signal line: At the RSI crossover, market price must be below the Log Regression centerline for BUY and above it for SELL.
- MACD(12,26,9): BUY crossover must occur below zero; SELL crossover must occur above zero.
- Both RSI and MACD crossovers must be present in the latest three 1h candles.
- Signals are informational only. The scanner never places orders.

## Setup

Add repository Actions secrets:
- `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_CHAT_ID`

Workflow runs every five minutes and can also be started manually. It scans active PF_ futures instruments using Kraken's public candles API. The current candle is used when returned by Kraken, so a signal can be detected before the hourly candle closes; intrabar signals may disappear before close.

## Important implementation note

"Log Regression" is not a single universal formula. This initial implementation explicitly defines it as a 300-candle linear regression of log(close), transformed back to price. RSI signal is defined as SMA(9) of RSI(14). Confirm these match the exact chart indicator/settings before relying on alerts.
