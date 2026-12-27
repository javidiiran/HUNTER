"""Causal OHLCV indicators for Kraken Futures research.

All values at index i use candles through i only. VWAP is rolling 24h
(volume-weighted typical price); all calculations use 5m bars.
"""
from __future__ import annotations

import math
from collections import deque


def _ema(values, period):
    out = [None] * len(values)
    alpha = 2.0 / (period + 1.0)
    seed = []
    current = None
    for i, value in enumerate(values):
        if value is None:
            continue
        if current is None:
            seed.append(float(value))
            if len(seed) == period:
                current = sum(seed) / period
                out[i] = current
        else:
            current = alpha * float(value) + (1.0 - alpha) * current
            out[i] = current
    return out


def _rsi(closes, period=14):
    out = [None] * len(closes)
    gains = losses = 0.0
    avg_gain = avg_loss = None
    for i in range(1, len(closes)):
        change = closes[i] - closes[i - 1]
        gain, loss = max(change, 0.0), max(-change, 0.0)
        if i <= period:
            gains += gain
            losses += loss
            if i == period:
                avg_gain, avg_loss = gains / period, losses / period
        else:
            avg_gain = (avg_gain * (period - 1) + gain) / period
            avg_loss = (avg_loss * (period - 1) + loss) / period
        if avg_gain is not None:
            out[i] = 100.0 if avg_loss == 0 else 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    return out


def compute_classic_features(candles):
    """Return one causal feature dictionary per candle (5m input)."""
    n = len(candles)
    if not n:
        return []
    high = [float(x["high"]) for x in candles]
    low = [float(x["low"]) for x in candles]
    close = [float(x["close"]) for x in candles]
    volume = [max(0.0, float(x.get("volume", 0.0))) for x in candles]
    typical = [(high[i] + low[i] + close[i]) / 3.0 for i in range(n)]

    rsi = _rsi(close, 14)
    ema12, ema26 = _ema(close, 12), _ema(close, 26)
    macd = [None if ema12[i] is None or ema26[i] is None else ema12[i] - ema26[i] for i in range(n)]
    signal = _ema(macd, 9)
    hist = [None if macd[i] is None or signal[i] is None else macd[i] - signal[i] for i in range(n)]

    obv = [0.0] * n
    for i in range(1, n):
        obv[i] = obv[i - 1] + (volume[i] if close[i] > close[i - 1] else
                               -volume[i] if close[i] < close[i - 1] else 0.0)
    obv_change = [None] * n
    for i in range(12, n):
        denom = sum(volume[i - 11:i + 1])
        if denom > 0:
            obv_change[i] = (obv[i] - obv[i - 12]) / denom

    # Rolling 24h VWAP, 288 five-minute bars.
    vwap_dev = [None] * n
    for i in range(n):
        left = max(0, i - 287)
        vol = sum(volume[left:i + 1])
        if vol > 0:
            vwap = sum(typical[j] * volume[j] for j in range(left, i + 1)) / vol
            vwap_dev[i] = close[i] / vwap - 1.0 if vwap else None

    # Money Flow Index (14).
    mfi = [None] * n
    positive, negative = [], []
    for i in range(1, n):
        flow = typical[i] * volume[i]
        positive.append(flow if typical[i] > typical[i - 1] else 0.0)
        negative.append(flow if typical[i] < typical[i - 1] else 0.0)
        if len(positive) > 14:
            positive.pop(0); negative.pop(0)
        if len(positive) == 14:
            p, q = sum(positive), sum(negative)
            mfi[i] = 100.0 if q == 0 else 100.0 - 100.0 / (1.0 + p / q)

    # Chaikin Money Flow (20).
    cmf = [None] * n
    for i in range(19, n):
        mfv, vol = 0.0, 0.0
        for j in range(i - 19, i + 1):
            spread = high[j] - low[j]
            multiplier = 0.0 if spread == 0 else ((close[j] - low[j]) - (high[j] - close[j])) / spread
            mfv += multiplier * volume[j]
            vol += volume[j]
        cmf[i] = mfv / vol if vol > 0 else None

    # Bollinger %B and width (20, 2 standard deviations).
    bb_pct_b, bb_width = [None] * n, [None] * n
    for i in range(19, n):
        window = close[i - 19:i + 1]
        mean = sum(window) / 20.0
        variance = sum((x - mean) ** 2 for x in window) / 20.0
        sd = math.sqrt(variance)
        upper, lower = mean + 2 * sd, mean - 2 * sd
        if upper != lower:
            bb_pct_b[i] = (close[i] - lower) / (upper - lower)
        if mean:
            bb_width[i] = (upper - lower) / mean

    # Wilder ADX/+DI/-DI (14).
    tr, plus_dm, minus_dm = [0.0] * n, [0.0] * n, [0.0] * n
    for i in range(1, n):
        up, down = high[i] - high[i - 1], low[i - 1] - low[i]
        plus_dm[i] = up if up > down and up > 0 else 0.0
        minus_dm[i] = down if down > up and down > 0 else 0.0
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
    adx, plus_di, minus_di = [None] * n, [None] * n, [None] * n
    atr_s = plus_s = minus_s = None
    dxs = []
    for i in range(1, n):
        if i <= 14:
            atr_s = (atr_s or 0.0) + tr[i]
            plus_s = (plus_s or 0.0) + plus_dm[i]
            minus_s = (minus_s or 0.0) + minus_dm[i]
            if i == 14:
                dx = 100.0 * abs(plus_s - minus_s) / (plus_s + minus_s) if plus_s + minus_s else 0.0
                dxs.append(dx)
        else:
            atr_s = atr_s - atr_s / 14.0 + tr[i]
            plus_s = plus_s - plus_s / 14.0 + plus_dm[i]
            minus_s = minus_s - minus_s / 14.0 + minus_dm[i]
            if atr_s > 0:
                plus_di[i] = 100.0 * plus_s / atr_s
                minus_di[i] = 100.0 * minus_s / atr_s
                denom = plus_di[i] + minus_di[i]
                dxs.append(100.0 * abs(plus_di[i] - minus_di[i]) / denom if denom else 0.0)
                if len(dxs) == 14:
                    adx[i] = sum(dxs) / 14.0
                elif len(dxs) > 14:
                    prior = next((adx[k] for k in range(i - 1, -1, -1) if adx[k] is not None), None)
                    if prior is not None:
                        adx[i] = (prior * 13.0 + dxs[-1]) / 14.0

    # Supertrend (10, multiplier 3), causal final bands.
    st_direction, st_distance = [None] * n, [None] * n
    atr10 = [None] * n
    for i in range(1, n):
        tr_window = [max(high[j] - low[j], abs(high[j] - close[j - 1]),
                         abs(low[j] - close[j - 1])) for j in range(max(1, i - 9), i + 1)]
        if len(tr_window) == 10:
            atr10[i] = sum(tr_window) / 10.0
    upper_final = lower_final = None
    direction = 1
    for i in range(n):
        if atr10[i] is None:
            continue
        mid = (high[i] + low[i]) / 2.0
        upper_basic, lower_basic = mid + 3 * atr10[i], mid - 3 * atr10[i]
        upper_final = upper_basic if upper_final is None or upper_basic < upper_final or close[i - 1] > upper_final else upper_final
        lower_final = lower_basic if lower_final is None or lower_basic > lower_final or close[i - 1] < lower_final else lower_final
        if close[i] > upper_final:
            direction = 1
        elif close[i] < lower_final:
            direction = -1
        st_direction[i] = direction
        band = lower_final if direction > 0 else upper_final
        st_distance[i] = (close[i] / band - 1.0) if band else None

    return [{
        "rsi14": rsi[i], "macd_hist_pct": None if hist[i] is None or close[i] == 0 else hist[i] / close[i],
        "obv_change_1h": obv_change[i], "vwap24h_deviation": vwap_dev[i],
        "mfi14": mfi[i], "cmf20": cmf[i], "bb_percent_b": bb_pct_b[i],
        "bb_width20": bb_width[i], "adx14": adx[i], "plus_di14": plus_di[i],
        "minus_di14": minus_di[i], "supertrend_direction": st_direction[i],
        "supertrend_distance": st_distance[i],
    } for i in range(n)]
