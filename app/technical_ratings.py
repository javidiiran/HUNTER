"""Read-only TradingView technical context for Telegram signal reports."""
from __future__ import annotations

import math
import httpx

TV_SCAN_URL = "https://scanner.tradingview.com/global/scan"
TIMEFRAMES = {"5m": "5", "15m": "15", "30m": "30", "1h": "60", "4h": "240", "1d": ""}
RATING_COLUMNS = ["Recommend.All" if not suffix else f"Recommend.All|{suffix}"
                  for suffix in TIMEFRAMES.values()]
MACD_COLUMNS = [column for suffix in TIMEFRAMES.values()
                for column in (("MACD.macd", "MACD.signal") if not suffix
                               else (f"MACD.macd|{suffix}", f"MACD.signal|{suffix}"))]


def _ticker(symbol: str) -> str | None:
    value = str(symbol or "").strip().upper()
    for prefix in ("PF_", "PI_", "FI_", "FF_"):
        if value.startswith(prefix):
            value = value[len(prefix):]
            break
    return f"KRAKEN:{value}" if value.endswith(("USD", "USDT")) else None


def _finite(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _rating(value):
    number = _finite(value)
    if number is None:
        return None
    return "BULLISH" if number > 0.1 else "BEARISH" if number < -0.1 else "NEUTRAL"


def fetch_technical_snapshot(symbol: str) -> dict:
    ticker = _ticker(symbol)
    result = {
        "source": "TradingView",
        "status": "unavailable",
        "timeframes": {
            tf: {"rating": None, "macd": None, "signal": None, "macd_direction": None}
            for tf in TIMEFRAMES
        },
    }
    if not ticker:
        return result
    response = httpx.post(
        TV_SCAN_URL,
        json={"symbols": {"tickers": [ticker]},
              "columns": RATING_COLUMNS + MACD_COLUMNS},
        headers={"User-Agent": "XAUT-Direction-Technical-Report/1.0",
                 "Accept": "application/json"},
        timeout=15.0,
    )
    response.raise_for_status()
    payload = response.json()
    rows = payload.get("data", []) if isinstance(payload, dict) else []
    values = next((row.get("d") for row in rows
                   if isinstance(row, dict) and isinstance(row.get("d"), list)), None)
    if not isinstance(values, list):
        return result
    available = 0
    offset = len(RATING_COLUMNS)
    for index, timeframe in enumerate(TIMEFRAMES):
        rating = _rating(values[index] if index < len(values) else None)
        macd = _finite(values[offset + index * 2] if offset + index * 2 < len(values) else None)
        signal = _finite(values[offset + index * 2 + 1] if offset + index * 2 + 1 < len(values) else None)
        macd_direction = ("BULLISH" if macd > signal else
                          "BEARISH" if macd < signal else "NEUTRAL") if macd is not None and signal is not None else None
        result["timeframes"][timeframe] = {
            "rating": rating, "macd": macd, "signal": signal,
            "macd_direction": macd_direction,
        }
        if rating is not None or macd_direction is not None:
            available += 1
    result["status"] = "ok" if available else "unavailable"
    return result
