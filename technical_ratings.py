"""TradingView Recommend.All extraction ported from NEXUS SMC."""
from __future__ import annotations

import asyncio
import logging
import math
from typing import Any

TV_SCAN_URL = "https://scanner.tradingview.com/global/scan"
TV_INTERVAL_COLUMNS = {"5m": "5", "15m": "15", "30m": "30", "1h": "60", "4h": "240", "1d": ""}
TV_COLUMNS = [
    "Recommend.All" if not suffix else f"Recommend.All|{suffix}"
    for suffix in TV_INTERVAL_COLUMNS.values()
]
LOG = logging.getLogger("xaut.technical_ratings")


def classify_recommendation(value: Any) -> str | None:
    try:
        score = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(score):
        return None
    return "BULLISH" if score > 0.1 else "BEARISH" if score < -0.1 else "NEUTRAL"


def tradingview_ticker_for_futures_symbol(symbol: str) -> str | None:
    value = str(symbol or "").strip().upper()
    for prefix in ("PF_", "PI_", "FI_", "FF_"):
        if value.startswith(prefix):
            value = value[len(prefix):]
            break
    return f"KRAKEN:{value}" if value.endswith(("USD", "USDT")) else None


def _parse_rows(rows: Any, requested: dict[str, str]) -> dict[str, list[Any]]:
    parsed: dict[str, list[Any]] = {}
    if not isinstance(rows, list):
        return parsed
    reverse = {ticker: symbol for symbol, ticker in requested.items()}
    for row in rows:
        if not isinstance(row, dict):
            continue
        symbol = reverse.get(str(row.get("s") or "").upper())
        values = row.get("d")
        if symbol is None and len(rows) == 1 and len(requested) == 1:
            symbol = next(iter(requested))
        if symbol and isinstance(values, list):
            parsed[symbol] = values
    return parsed


async def _request(session, tickers: list[str]) -> Any:
    timeout = __import__("aiohttp").ClientTimeout(total=20)
    async with session.post(
        TV_SCAN_URL,
        json={"symbols": {"tickers": tickers}, "columns": TV_COLUMNS},
        timeout=timeout,
        headers={"User-Agent": "NEXUS-FUTURES/2.0", "Accept": "application/json"},
    ) as response:
        response.raise_for_status()
        payload = await response.json()
    return payload.get("data", []) if isinstance(payload, dict) else []


async def fetch_technical_ratings(session, symbols: list[str]) -> dict[str, dict[str, Any]]:
    """Fetch six Recommend.All timeframes, retrying incomplete rows per symbol."""
    requested = {
        str(symbol).strip().upper(): tradingview_ticker_for_futures_symbol(symbol)
        for symbol in symbols if tradingview_ticker_for_futures_symbol(symbol)
    }
    output = {
        str(symbol).strip().upper(): {
            "status": "unavailable", "source": "TradingView Recommend.All",
            "ticker": requested.get(str(symbol).strip().upper()),
            "ratings": {tf: None for tf in TV_INTERVAL_COLUMNS},
        }
        for symbol in symbols
    }
    if not requested:
        return output

    parsed: dict[str, list[Any]] = {}
    tickers = list(dict.fromkeys(requested.values()))
    try:
        # Match NEXUS SMC: request the complete symbol universe in one batch,
        # then retry only incomplete symbols individually.
        parsed = _parse_rows(await _request(session, tickers), requested)
    except Exception as exc:
        LOG.warning("TradingView Recommend.All batch failed: %s", exc)

    async def retry_one(symbol: str, ticker: str) -> tuple[str, list[Any] | None]:
        candidates = [ticker]
        if ticker == "KRAKEN:XBTUSD":
            candidates.append("KRAKEN:BTCUSD")
        best: list[Any] = []
        for candidate in candidates:
            try:
                rows = await _request(session, [candidate])
                one = _parse_rows(rows, {symbol: candidate})
                values = one.get(symbol)
                if values is None and isinstance(rows, list) and len(rows) == 1:
                    row_values = rows[0].get("d") if isinstance(rows[0], dict) else None
                    values = row_values if isinstance(row_values, list) else None
                if isinstance(values, list) and len(values) > len(best):
                    best = list(values)
                if len(best) >= len(TV_INTERVAL_COLUMNS) and all(
                    value is not None for value in best[:len(TV_INTERVAL_COLUMNS)]
                ):
                    break
            except Exception as exc:
                LOG.warning("TradingView Recommend.All retry failed for %s: %s", candidate, exc)
        return symbol, best or None

    retries = []
    for symbol, ticker in requested.items():
        values = parsed.get(symbol)
        complete = (
            isinstance(values, list) and len(values) >= len(TV_INTERVAL_COLUMNS)
            and all(value is not None for value in values[:len(TV_INTERVAL_COLUMNS)])
        )
        if not complete:
            retries.append(retry_one(symbol, ticker))
    if retries:
        retry_semaphore = asyncio.Semaphore(8)
        async def limited_retry(symbol: str, ticker: str):
            async with retry_semaphore:
                return await retry_one(symbol, ticker)
        for symbol, values in await asyncio.gather(*(
            limited_retry(symbol, ticker) for symbol, ticker in (
                (symbol, requested[symbol]) for symbol, _ in [
                    (s, None) for s in requested
                    if not (
                        isinstance(parsed.get(s), list)
                        and len(parsed[s]) >= len(TV_INTERVAL_COLUMNS)
                        and all(value is not None for value in parsed[s][:len(TV_INTERVAL_COLUMNS)])
                    )
                ]
            )
        )):
            if values is not None:
                parsed[symbol] = values

    for symbol, values in parsed.items():
        ratings = {}
        for index, timeframe in enumerate(TV_INTERVAL_COLUMNS):
            ratings[timeframe] = classify_recommendation(
                values[index] if index < len(values) else None
            )
        output[symbol]["ratings"] = ratings
        output[symbol]["status"] = (
            "ok" if any(value is not None for value in ratings.values()) else "unavailable"
        )
    return output
