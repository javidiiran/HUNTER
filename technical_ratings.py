"""Independent Kraken OHLC technical rating; no TradingView dependency."""
from __future__ import annotations

import asyncio
import math
from typing import Any, Callable

TIMEFRAMES = {
    "5m": (300, "5m"),
    "15m": (900, "15m"),
    "30m": (1800, "30m"),
    "1h": (3600, "1h"),
    "4h": (14400, "4h"),
    "1d": (86400, "1d"),
}
VALID = {"BULLISH", "BEARISH", "NEUTRAL"}


def _series(frame: Any, key: str) -> list[float]:
    if hasattr(frame, "columns"):
        values = frame[key].tolist()
    else:
        values = [row[key] for row in frame]
    return [float(x) for x in values]


def _ema(values: list[float], period: int) -> list[float]:
    if not values:
        return []
    alpha = 2.0 / (period + 1.0)
    out = [float(values[0])]
    for value in values[1:]:
        out.append(alpha * float(value) + (1.0 - alpha) * out[-1])
    return out


def _sma(values: list[float], period: int) -> float:
    return sum(values[-period:]) / period


def _rsi(close: list[float], period: int = 14) -> float:
    changes = [close[i] - close[i - 1] for i in range(1, len(close))]
    if len(changes) < period:
        raise ValueError("insufficient RSI history")
    gains = sum(max(x, 0.0) for x in changes[-period:]) / period
    losses = sum(max(-x, 0.0) for x in changes[-period:]) / period
    if gains == losses == 0:
        return 50.0
    if losses == 0:
        return 100.0
    if gains == 0:
        return 0.0
    return 100.0 - 100.0 / (1.0 + gains / losses)


def _votes(close: list[float], high: list[float], low: list[float], volume: list[float]) -> list[int]:
    n = len(close)
    if n < 220:
        raise ValueError("at least 220 closed candles are required")
    price = close[-1]
    result: list[int] = []

    def vote(a: float, b: float) -> int:
        return 1 if a > b else -1 if a < b else 0

    # 12 simple/exponential moving-average votes.
    for period in (10, 20, 30, 50, 100, 200):
        result.append(vote(price, _sma(close, period)))
        result.append(vote(price, _ema(close, period)[-1]))

    # Ichimoku: one combined vote from conversion/base and cloud position.
    tenkan = (max(high[-9:]) + min(low[-9:])) / 2.0
    kijun = (max(high[-26:]) + min(low[-26:])) / 2.0
    span_a = (tenkan + kijun) / 2.0
    span_b = (max(high[-52:]) + min(low[-52:])) / 2.0
    cloud_top, cloud_bottom = max(span_a, span_b), min(span_a, span_b)
    ichi = 1 if price > cloud_top and tenkan > kijun else -1 if price < cloud_bottom and tenkan < kijun else 0
    result.append(ichi)

    # VWMA(20) and HMA(9).
    v = volume[-20:]
    vwma_den = sum(v)
    vwma = sum(close[-20 + i] * v[i] for i in range(20)) / vwma_den if vwma_den > 0 else _sma(close, 20)
    result.append(vote(price, vwma))
    def wma(values: list[float], period: int) -> float:
        sample = values[-period:]
        weights = list(range(1, period + 1))
        return sum(x * w for x, w in zip(sample, weights)) / sum(weights)
    half = max(1, 9 // 2)
    root = max(1, int(math.sqrt(9)))
    raw = [2.0 * wma(close[:i + 1], min(half, i + 1)) - wma(close[:i + 1], min(9, i + 1)) for i in range(n)]
    result.append(vote(price, wma(raw, root)))

    # 11 oscillators. Each contributes exactly one vote.
    rsi_now = _rsi(close, 14)
    rsi_prev = _rsi(close[:-1], 14)
    result.append(1 if rsi_now < 30 else -1 if rsi_now > 70 else vote(rsi_now, 50) if abs(rsi_now-rsi_prev) > 0.15 else 0)

    stoch_values = []
    for end in range(n - 3, n):
        hh, ll = max(high[end-13:end+1]), min(low[end-13:end+1])
        stoch_values.append(50.0 if hh == ll else 100.0 * (close[end] - ll) / (hh - ll))
    stoch_k = stoch_values[-1]
    stoch_d = sum(stoch_values) / len(stoch_values)
    result.append(1 if stoch_k < 20 and stoch_k > stoch_d else -1 if stoch_k > 80 and stoch_k < stoch_d else 0)

    typical = [(high[i] + low[i] + close[i]) / 3.0 for i in range(n)]
    recent = typical[-20:]
    mean = sum(recent) / 20.0
    dev = sum(abs(x - mean) for x in recent) / 20.0
    cci = 0.0 if dev == 0 else (typical[-1] - mean) / (0.015 * dev)
    result.append(1 if cci < -100 else -1 if cci > 100 else 0)

    # ADX(14), using directional movement and a stable rolling TR approximation.
    trs, plus_dm, minus_dm = [], [], []
    for i in range(1, n):
        up, down = high[i] - high[i-1], low[i-1] - low[i]
        plus_dm.append(max(up, 0.0) if up > down else 0.0)
        minus_dm.append(max(down, 0.0) if down > up else 0.0)
        trs.append(max(high[i]-low[i], abs(high[i]-close[i-1]), abs(low[i]-close[i-1])))
    atr = sum(trs[-14:]) / 14.0
    pdi = 100.0 * (sum(plus_dm[-14:]) / 14.0) / atr if atr else 0.0
    mdi = 100.0 * (sum(minus_dm[-14:]) / 14.0) / atr if atr else 0.0
    dx = 100.0 * abs(pdi-mdi) / (pdi+mdi) if pdi+mdi else 0.0
    result.append(vote(pdi, mdi) if dx >= 20 else 0)

    median = [(high[i] + low[i]) / 2.0 for i in range(n)]
    ao = _sma(median, 5) - _sma(median, 34)
    result.append(vote(ao, 0.0))

    result.append(vote(close[-1] - close[-11], 0.0))

    macd_line = [a-b for a,b in zip(_ema(close, 12), _ema(close, 26))]
    result.append(vote(macd_line[-1], _ema(macd_line, 9)[-1]))

    # Stochastic RSI(14,14,3,3).
    rsi_series = [_rsi(close[:i+1], 14) for i in range(14, n)]
    stoch_rsi = []
    for i in range(len(rsi_series)-13, len(rsi_series)):
        sample = rsi_series[i-13:i+1]
        lo, hi = min(sample), max(sample)
        stoch_rsi.append(50.0 if hi == lo else 100.0 * (rsi_series[i] - lo) / (hi-lo))
    srsi_k = sum(stoch_rsi[-3:]) / min(3, len(stoch_rsi))
    srsi_d = sum(stoch_rsi[-6:-3]) / max(1, len(stoch_rsi[-6:-3])) if len(stoch_rsi) >= 6 else srsi_k
    result.append(1 if srsi_k < 20 and srsi_k > srsi_d else -1 if srsi_k > 80 and srsi_k < srsi_d else 0)

    highest, lowest = max(high[-14:]), min(low[-14:])
    williams = -50.0 if highest == lowest else -100.0 * (highest-price)/(highest-lowest)
    result.append(1 if williams < -80 else -1 if williams > -20 else 0)

    result.append(vote(price - _ema(close, 13)[-1], 0.0))

    # Ultimate Oscillator(7,14,28).
    bp, tr = [], []
    for i in range(1, n):
        prev = close[i-1]
        bp.append(close[i] - min(low[i], prev))
        tr.append(max(high[i], prev) - min(low[i], prev))
    avgs = []
    for period in (7, 14, 28):
        den = sum(tr[-period:])
        avgs.append(sum(bp[-period:]) / den if den else 0.5)
    ultimate = 100.0 * (4*avgs[0] + 2*avgs[1] + avgs[2]) / 7.0
    result.append(1 if ultimate < 30 else -1 if ultimate > 70 else 0)

    if len(result) != 26:
        raise AssertionError(f"expected 26 votes, got {len(result)}")
    return result


def calculate_local_technical_rating(frame: Any) -> str | None:
    """Return local 26-vote rating from closed Kraken OHLCV candles."""
    try:
        close, high, low = (_series(frame, key) for key in ("close", "high", "low"))
        try:
            volume = _series(frame, "volume")
        except (KeyError, TypeError):
            volume = [0.0] * len(close)
        if len(close) != len(high) or len(close) != len(low) or len(close) != len(volume):
            return None
        if not all(math.isfinite(x) for x in close + high + low + volume):
            return None
        votes = _votes(close, high, low, volume)
        score = sum(votes) / 26.0
        return "BULLISH" if score > 0.1 else "BEARISH" if score < -0.1 else "NEUTRAL"
    except (KeyError, TypeError, ValueError, IndexError, OverflowError, ZeroDivisionError):
        return None


async def fetch_local_technical_ratings(
    session: Any,
    symbols: list[str],
    candles_func: Callable,
    closed_candles_func: Callable,
    semaphore: asyncio.Semaphore,
    timeframes: tuple[str, ...] = ("5m", "15m", "30m", "1h", "4h", "1d"),
) -> dict[str, dict[str, Any]]:
    """Calculate ratings only from closed Kraken candles, with bounded concurrency."""
    async def one(symbol: str, tf: str):
        seconds, interval = TIMEFRAMES[tf]
        try:
            async with semaphore:
                frame = await candles_func(session, symbol, interval, 260)
            frame = closed_candles_func(frame, seconds)
            return symbol, tf, calculate_local_technical_rating(frame)
        except Exception:
            return symbol, tf, None

    tasks = [one(symbol, tf) for symbol in dict.fromkeys(symbols) for tf in timeframes]
    results = await asyncio.gather(*tasks)
    output = {
        symbol: {"status": "ok", "source": "Kraken OHLCV local 26-vote", "ticker": None,
                 "ratings": {tf: None for tf in TIMEFRAMES}}
        for symbol in dict.fromkeys(symbols)
    }
    for symbol, tf, value in results:
        output[symbol]["ratings"][tf] = value
    for item in output.values():
        count = sum(value in VALID for value in item["ratings"].values())
        item["status"] = "ok" if count == len(TIMEFRAMES) else "partial" if count else "unavailable"
    return output
