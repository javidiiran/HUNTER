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
- Both RSI and MACD crosses must be found in the latest three completed 1h candles, and the current LogReg centerline slope must agree with the side.
- After a valid cross, the scanner builds a support (BUY) or resistance (SELL) zone from confirmed 1h pivot lows/highs near the LogReg centerline. Zone width adapts to 1h ATR; it is not a fixed percentage offset.
- Each symbol's setup and original zone are persisted in `state.json`. Moving outside the zone temporarily does not remove the setup, so returning to the same zone makes it eligible for the top ten again. A setup is invalidated if the LogReg slope reverses or price breaks beyond the zone by more than one ATR.
- A symbol enters the live top ten only while its current price is inside its saved zone. The 5m entry price must also still be inside that zone when both lower-timeframe triggers confirm.
- If more than ten symbols qualify, only the ten with the strongest directional percentage slope of the LogReg centerline are selected. BUY and SELL candidates compete in one combined top-ten ranking.

## Entry triggers (implemented)

Both triggers must occur before a signal is sent:

- 15m confirmation: RSI(14) crosses its SMA(9) in the signal direction on one of the last two completed 15m candles; MACD is aligned and close is on the correct side of EMA20.
- 5m entry: the latest completed 5m candle closes beyond the preceding three-candle high (BUY) or low (SELL), with EMA9/EMA21 and EMA20 aligned and volume at least 1.2 times the preceding 20-candle average (if average volume is zero, volume filter is bypassed).

The top-ten list is sent to Telegram when its membership/order changes and is also written to `top10.json`. Signal messages include Tehran time. Duplicate alerts are suppressed by symbol, side and hourly setup candle.

## Runtime

GitHub Actions scans active `PF_` futures contracts every five minutes and repeats scans during each run. Add repository Actions secrets `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`.

## Indicator compatibility note

The exact Log Regression period and RSI signal-line formula must match the chart indicator used by the user. This implementation uses 300 candles and SMA(9) over RSI(14). Intrabar 1h setup detection is faster but can repaint; 15m and 5m entry triggers use completed candles to avoid acting on unfinished trigger bars.


## Trade plan and Telegram chart buttons

Every final BUY/SELL report includes:
- Entry: latest completed 5m close after both entry triggers.
- BUY stop: lowest low among the latest 10 completed 1h candles.
- SELL stop: highest high among the latest 10 completed 1h candles (inverse protective geometry).
- Suggested leverage: `0.30 / stop_distance_fraction`, targeting approximately 30% loss of isolated margin if stop is hit. This is a theoretical estimate before fees, funding, slippage and exchange leverage limits; it is not an account-equity risk setting.
- 24h TP estimate: current 300-candle Log Regression centerline projected 24 hourly bars using its fitted log-price slope. The plan is rejected if the projected target is not beyond entry in the trade direction.
- Risk/reward ratio is shown. No order is placed.

The top-ten list and every final signal carry inline Telegram chart buttons. Pressing a symbol button requests its chart; images are not sent automatically. The image renderer follows the NEXUS-style 1200x1340 dark layout: 120 visible 1h candles with 300-candle Log Regression channel, symbol-specific 30m/15m SMC overlays, 1h Impulse MACD, 1h two-line RSI, and separate asset/BTC WaveTrend panels calculated from the latest 40 one-hour candles. Callback clicks are polled during the scanner's GitHub Actions runtime; a click made between scheduled runs is processed on the next run.
