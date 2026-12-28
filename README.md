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
- A valid RSI and MACD cross pair in the latest three completed 1h candles admits the symbol to the candidate list; finding a price zone is not a prerequisite for the initial admission.
- The support/resistance range is selected from the active 1h NEXUS SMC order-block levels (internal and swing), using the nearest matching-side level without a restrictive LogReg-distance cutoff. BUY uses bullish SMC support; SELL uses bearish SMC resistance.
- The original cross time, selected SMC zone and its bounds are stored in `state.json`. During the first three hours after the cross, 15m and 5m triggers may confirm without any price-in-zone restriction, even if the SMC zone is unavailable.
- From hour 3 through hour 24, the current price must be inside the stored SMC zone for the symbol to remain eligible and for the 5m entry to fire. The original zone is not recalculated as price moves; it remains the reference support/resistance level for 24 hours after the cross, then expires.
- If more than ten symbols qualify, only the ten with the strongest directional percentage slope of the LogReg centerline are selected. BUY and SELL candidates compete in one combined top-ten ranking.

## Entry triggers (implemented)

Both triggers must occur before a signal is sent:

- 15m confirmation: RSI(14) crosses its SMA(9) in the signal direction on one of the last two completed 15m candles; MACD is aligned and close is on the correct side of EMA20.
- 5m entry: the latest completed 5m candle closes beyond the preceding three-candle high (BUY) or low (SELL), with EMA9/EMA21 and EMA20 aligned and volume at least 1.2 times the preceding 20-candle average (if average volume is zero, volume filter is bypassed).

The top-ten list is sent to Telegram when its membership/order changes and is also written to `top10.json`. Signal messages include Tehran time. Duplicate alerts are suppressed by symbol, side and hourly setup candle.

## Runtime

GitHub Actions scans active `PF_` futures contracts every five minutes and repeats scans during each run. The Telegram listener is a separate long-poll workflow: it runs for 5h40m, dispatches its successor before exit, and a five-minute guardian recovers it if a runner stops unexpectedly. Add repository Actions secrets `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`; the listener uses the built-in `GITHUB_TOKEN` with Actions and Contents permissions.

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

The top-ten list and every final signal carry inline Telegram chart buttons. Pressing a symbol button requests its chart; images are not sent automatically. The image renderer follows the NEXUS-style 1200x1340 dark layout: 120 visible 1h candles with 300-candle Log Regression channel, the stored 1h NEXUS SMC support/resistance zone with its exact price bounds and 24h validity, symbol-specific 30m/15m SMC overlays, 1h Impulse MACD, 1h two-line RSI, and separate asset/BTC WaveTrend panels calculated from the latest 40 one-hour candles. The independent Telegram listener handles `/start` and `/menu`, acknowledges callback clicks immediately, and processes reports without competing with the scanner's Kraken loop. Each button reads the latest saved `top10.json` or signal archive; it never launches a fresh market scan. Chart rendering runs as detached work so it does not block the listener's long-poll loop.

## Telegram report menu and saved history

A report menu is posted when each scanner runtime starts and is also attached to top-ten and signal reports:

- **🏆 ده ارز برتر** reads the latest saved `top10.json` snapshot. The snapshot is refreshed on every scan cycle, including its Tehran timestamp, direction, rank, price, LogReg values and support/resistance zone. It is committed to the repository after the Actions run.
- **🗂 سیگنال‌های ذخیره‌شده** reads the archived signal history from `state.json` and displays the saved trade details.
- **🧹 پاک کردن سیگنال‌های ذخیره‌شده** asks for confirmation, then clears only the signal archive. It does not clear active setups, the top-ten snapshot or scanner state.

Each delivered signal is archived with its original entry, stop loss, 24h take profit, stop distance, leverage estimate, risk/reward, zone, LogReg slope, trigger timestamps and Tehran creation time. TP and SL are immutable historical values and are not recalculated when later scan cycles run. The archive is retained until the user confirms deletion. No exchange orders are submitted.
