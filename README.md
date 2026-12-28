# XAUT-DIRECTION-1H

Kraken Futures scanner for directional BUY/SELL setups. The scanner only sends informational signals; it never places exchange orders.

## Market universe and 1h discovery

- Every scan cycle checks active, tradeable Kraken Futures contracts whose symbols start with `PF_`.
- The 1h LogReg centerline is a rolling 300-candle OLS regression of log(close), transformed back to price.
- RSI(14) uses an SMA(9) signal line. A setup requires a directionally correct RSI cross in the latest three **closed** 1h candles, and RSI must still be on the matching side of its signal line on the latest closed candle:
  - BUY: upward RSI cross, current RSI above signal, and price below the LogReg centerline at the cross.
  - SELL: downward RSI cross, current RSI below signal, and price above the LogReg centerline at the cross.
- MACD(12,26,9) is a line-order filter on the latest closed 1h candle, not a crossover requirement:
  - BUY: MACD line above Signal.
  - SELL: Signal above MACD line.
  - No zero-line condition is applied.
- The current LogReg slope must agree with the setup direction. A non-aligned or zero slope removes the symbol from the current ranked list without deleting its stored setup.

## Fixed support/resistance box and setup lifetime

- When the RSI setup is first confirmed, the scanner builds a fixed box from the latest 10 closed 1h candles:
  - BUY support: the lowest Low candle's Low through that same candle's Open.
  - SELL resistance: that same candle's Open through its highest High.
- The box and its creation time are stored in `state.json`; later scans do not move or rebuild a valid box.
- A box remains visible in saved setup/chart data for 34 hours from its actual creation time.
- Price touch and entry confirmation are valid only during the first 24 hours from box creation. Missing or invalid creation timestamps fail closed and cannot authorize an entry.

## Top-ten ranking

Only eligible setups with a valid fixed box and a current direction-aligned LogReg slope enter the ranked pool.

Each cycle calculates the live price's distance from the latest 24 **closed** 1h candles:
- BUY: distance from the 24h lowest Low; closer is better.
- SELL: distance from the 24h highest High; closer is better.

Distance and directional slope are separately normalized to 0–100 percentile scores. The final score is the equal-weight mean: 50% proximity and 50% slope. The ten highest scores are saved to `top10.json`. The top-ten report is sent only when its Telegram button is pressed; images are never sent automatically.

## Entry confirmation and trade plan

Both completed-candle triggers are required:
- 15m: MACD line ordering agrees with direction and close is on the correct side of EMA20. A new RSI cross is not required.
- 5m: close breaks the previous three-candle high (BUY) or low (SELL), EMA20 and EMA9/EMA21 agree with direction, and volume is at least 1.2× the preceding 20-candle average when that average is positive.

Before sending a signal, the current market price and 5m entry price must both be inside the stored box and the 24h box window must still be active.

The signal includes:
- Entry from the fresh live Kraken ticker snapshot after both closed-candle triggers pass.
- BUY stop at the lowest Low, or SELL stop at the highest High, among the latest 10 completed 1h candles.
- Theoretical leverage `0.30 / stop_distance_fraction`, corresponding to approximately 30% isolated-margin loss at the stop before fees, funding, slippage and exchange limits.
- A 24h target projected from the signal-time LogReg centerline and slope. The plan is rejected if the target is not beyond entry in the trade direction.

Signals are deduplicated by symbol, direction and the original hourly setup candle, and delivered plans are archived with immutable entry/SL/TP values.

## Runtime and Telegram

- GitHub Actions runs the scanner in a bounded continuous session, repeats Kraken scans during that session, and dispatches its successor before exit. A five-minute guardian recovers a missing scanner run.
- A separate Telegram long-poll listener handles commands and buttons; it persists its update offset in `telegram_listener_state.json`. Its own guardian recovers the listener.
- GitHub Actions writes `top10.json` and `state.json` to the `main` branch. The listener reads saved data and does not launch a market scan.
- Add repository secrets `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`. The workflow-provided `GITHUB_TOKEN` needs Actions and Contents permissions.
- The menu offers the saved top-ten report, archived signals, per-asset details and on-demand charts. Images are never sent automatically. The NEXUS-format chart includes 120 visible 1h candles, a 300-candle LogReg channel with RSI overlay, 30m/15m SMC overlays, 1h Impulse MACD, a separate 1h RSI(14)/SMA9 panel, and asset/BTC WaveTrend panels based on 40 candles.
