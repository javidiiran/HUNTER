# XAUT-DIRECTION-1H

Kraken Futures scanner: one-hour setup discovery, top-10 ranking, then 15m + 5m entry confirmation. Signals are informational; no orders are placed.

## 1h setup and ranking

- Active Kraken Futures instruments with `PF_` symbols are scanned.
- Log Regression centerline uses a rolling 300-candle OLS regression of log(close), transformed back to price.
- RSI(14) with SMA(9) signal line:
  - BUY: RSI crosses upward through its signal line while market price is below LogReg centerline.
  - SELL: RSI crosses downward through its signal line while market price is above LogReg centerline.
- MACD(12,26,9):
  - BUY: MACD crosses upward through signal below zero.
  - SELL: MACD crosses downward through signal above zero.
- Both RSI and MACD crosses must be found in the latest three 1h candles, and the current LogReg centerline slope must agree with the side.
- If more than ten symbols qualify, only the ten with the strongest directional percentage slope of the LogReg centerline are selected. BUY and SELL candidates compete in one combined top-ten ranking.
- The current/in-progress 1h candle is considered for earliest setup discovery. An intrabar cross can disappear before candle close.

## Entry triggers (implemented)

Both triggers must occur before a signal is sent:

- 15m confirmation: RSI(14) crosses its SMA(9) in the signal direction on one of the last two completed 15m candles; MACD is aligned and close is on the correct side of EMA20.
- 5m entry: the latest completed 5m candle closes beyond the preceding three-candle high (BUY) or low (SELL), with EMA9/EMA21 and EMA20 aligned and volume at least 1.2 times the preceding 20-candle average (if average volume is zero, volume filter is bypassed).

The top-ten list is sent to Telegram when its membership/order changes and is also written to `top10.json`. Signal messages include Tehran time. Duplicate alerts are suppressed by symbol, side, hourly setup candle and 5m trigger candle.

## Runtime

GitHub Actions scans active `PF_` futures contracts every five minutes and repeats scans during each run. Add repository Actions secrets `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`.

## Indicator compatibility note

The exact Log Regression period and RSI signal-line formula must match the chart indicator used by the user. This implementation uses 300 candles and SMA(9) over RSI(14). Intrabar 1h setup detection is faster but can repaint; 15m and 5m entry triggers use completed candles to avoid acting on unfinished trigger bars.
