import asyncio
import base64
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
from charts import render_chart
from smc_breakout import candles_from_rows, build_all_smc_boxes, ob_price_bounds
from technical_ratings import fetch_local_technical_ratings
from fatigue_guard import evaluate_hourly_fatigue

import aiohttp
import numpy as np
import pandas as pd

BASE = "https://futures.kraken.com"
LOOKBACK = int(os.getenv("LOGREG_LENGTH", "300"))
RSI_LENGTH = int(os.getenv("RSI_LENGTH", "14"))
RSI_SIGNAL_LENGTH = int(os.getenv("RSI_SIGNAL_LENGTH", "9"))
MACD_FAST, MACD_SLOW, MACD_SIGNAL = 12, 26, 9
POLL_SECONDS = int(os.getenv("POLL_SECONDS", "45"))
TRIGGER_5M_WINDOW_SECONDS = 2 * 60 * 60
WORKERS = int(os.getenv("WORKERS", "8"))
TOP_N = 10
STATE = Path("state.json")
CANDIDATES_FILE = Path("top10.json")
TEHRAN = ZoneInfo("Asia/Tehran")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def indicators(frame):
    c = frame.close.astype(float)
    logc = np.log(c.clip(lower=1e-12))
    x = np.arange(LOOKBACK, dtype=float)
    xc = x - x.mean()
    denom = float(np.dot(xc, xc))
    # Rolling OLS slope/intercept on log(close); centerline is fitted value at latest x.
    slope = logc.rolling(LOOKBACK).apply(
        lambda y: float(np.dot(y - np.mean(y), xc) / denom), raw=True
    )
    intercept = logc.rolling(LOOKBACK).mean() - slope * x.mean()
    lr_mid = np.exp(intercept + slope * x[-1])
    lr_slope_pct = (np.exp(slope) - 1.0) * 100.0

    # Match NEXUS SMC Engine 1 exactly: Wilder SMMA seeded from the first
    # gain/loss observation, RSI signal = SMA(9) of the RSI stream.
    delta = c.diff().fillna(0.0)
    gains = delta.clip(lower=0).to_numpy(dtype=float)
    losses = (-delta.clip(upper=0)).to_numpy(dtype=float)

    def smma_series(values, length):
        out = np.full(len(values), np.nan, dtype=float)
        if not len(values):
            return out
        out[0] = float(values[0])
        for i in range(1, len(values)):
            out[i] = (out[i - 1] * (length - 1) + float(values[i])) / length
        return out

    avg_gain = smma_series(gains, RSI_LENGTH)
    avg_loss = smma_series(losses, RSI_LENGTH)
    rsi_values = []
    for gain_value, loss_value in zip(avg_gain, avg_loss):
        if gain_value + loss_value == 0:
            rsi_values.append(50.0)
        elif loss_value == 0:
            rsi_values.append(100.0)
        else:
            rsi_values.append(100.0 - 100.0 / (1.0 + gain_value / loss_value))
    rsi = pd.Series(rsi_values, index=c.index, dtype=float)
    rsi_sig = rsi.rolling(RSI_SIGNAL_LENGTH, min_periods=RSI_SIGNAL_LENGTH).mean()

    # Match NEXUS SMC _macd(): SMA-seeded EMA(12/26), then SMA-seeded
    # EMA(9) of the complete MACD line. Do not use pandas' different EWM seed.
    def seeded_ema(values, length):
        values = np.asarray(values, dtype=float)
        out = np.full(len(values), np.nan, dtype=float)
        if len(values) < length:
            return out
        alpha = 2.0 / (length + 1.0)
        out[length - 1] = float(np.mean(values[:length]))
        for i in range(length, len(values)):
            out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
        return out

    close_values = c.to_numpy(dtype=float)
    ema_fast = seeded_ema(close_values, MACD_FAST)
    ema_slow = seeded_ema(close_values, MACD_SLOW)
    macd_values = np.full(len(c), np.nan, dtype=float)
    valid_macd = np.isfinite(ema_fast) & np.isfinite(ema_slow)
    macd_values[valid_macd] = ema_fast[valid_macd] - ema_slow[valid_macd]
    macd = pd.Series(macd_values, index=c.index, dtype=float)
    valid_line = macd.dropna()
    signal_values = seeded_ema(valid_line.to_numpy(dtype=float), MACD_SIGNAL)
    macd_signal_values = np.full(len(c), np.nan, dtype=float)
    if len(valid_line):
        first_position = int(np.flatnonzero(valid_macd)[0])
        macd_signal_values[first_position:first_position + len(signal_values)] = signal_values
    macd_sig = pd.Series(macd_signal_values, index=c.index, dtype=float)
    macd_hist = macd - macd_sig
    macd_hist_slope = macd_hist.diff()
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema9 = c.ewm(span=9, adjust=False).mean()
    ema21 = c.ewm(span=21, adjust=False).mean()

    # Standard Wilder ADX(14) and Kaufman Efficiency Ratio(14), both on 1h candles.
    high = frame.high.astype(float) if "high" in frame else c
    low = frame.low.astype(float) if "low" in frame else c
    previous_close = c.shift(1)
    true_range = pd.concat([
        high - low,
        (high - previous_close).abs(),
        (low - previous_close).abs(),
    ], axis=1).max(axis=1)
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    atr14 = true_range.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean() / atr14.replace(0, np.nan)
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean() / atr14.replace(0, np.nan)
    di_sum = (plus_di + minus_di).replace(0, np.nan)
    dx = (100.0 * (plus_di - minus_di).abs() / di_sum).replace([np.inf, -np.inf], np.nan)
    adx_1h = dx.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    net_move = (c - c.shift(14)).abs()
    path_move = c.diff().abs().rolling(14, min_periods=14).sum()
    er_1h = (net_move / path_move.replace(0, np.nan)).clip(lower=0.0, upper=1.0)
    out = pd.DataFrame({
        "open": frame.open.astype(float) if "open" in frame else c,
        "high": frame.high.astype(float) if "high" in frame else c,
        "low": frame.low.astype(float) if "low" in frame else c,
        "close": c,
        "volume": frame.volume.astype(float) if "volume" in frame else 0.0,
        "lr_mid": lr_mid,
        "lr_slope_pct": lr_slope_pct,
        "rsi": rsi,
        "rsi_sig": rsi_sig,
        "macd": macd,
        "macd_sig": macd_sig,
        "macd_hist": macd_hist,
        "macd_hist_slope": macd_hist_slope,
        "ema20": ema20,
        "ema9": ema9,
        "ema21": ema21,
        "adx_1h": adx_1h,
        "er_1h": er_1h,
    })
    return out


def crossed_up(a, b, i):
    return a.iloc[i - 1] <= b.iloc[i - 1] and a.iloc[i] > b.iloc[i]


def crossed_down(a, b, i):
    return a.iloc[i - 1] >= b.iloc[i - 1] and a.iloc[i] < b.iloc[i]


def _relative_position(value, reference):
    try:
        value, reference = float(value), float(reference)
    except (TypeError, ValueError):
        return "نامشخص"
    if not np.isfinite(value) or not np.isfinite(reference):
        return "نامشخص"
    return "بالاتر" if value > reference else "پایین‌تر" if value < reference else "برابر"


def _zero_position(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "نامشخص"
    if not np.isfinite(value):
        return "نامشخص"
    return "بالای صفر" if value > 0 else "پایین صفر" if value < 0 else "روی صفر"


def _display_number(value, precision=2):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "ناموجود"
    return f"{value:.{precision}f}" if np.isfinite(value) else "ناموجود"


def indicator_line_snapshot(frame):
    """Read latest closed RSI and MACD pairs independently; one missing pair must not hide the other."""
    result = {
        "rsi_value": None, "rsi_signal": None, "rsi_relation": "نامشخص",
        "macd_value": None, "macd_signal": None, "macd_relation": "نامشخص",
        "macd_hist": None, "macd_hist_previous": None, "macd_hist_slope": None,
    }
    if frame is None or frame.empty:
        return result
    row = frame.iloc[-1]
    for prefix, value_key, signal_key, value_col, signal_col in (
        ("rsi", "rsi_value", "rsi_signal", "rsi", "rsi_sig"),
        ("macd", "macd_value", "macd_signal", "macd", "macd_sig"),
    ):
        try:
            value, signal = float(row[value_col]), float(row[signal_col])
        except (KeyError, TypeError, ValueError):
            continue
        if not (np.isfinite(value) and np.isfinite(signal)):
            continue
        result[value_key], result[signal_key] = value, signal
        result[f"{prefix}_relation"] = (
            f"{prefix.upper()} {_relative_position(value, signal)} Signal"
        )
    if "macd_hist" in frame and len(frame) >= 2:
        try:
            current_hist = float(frame["macd_hist"].iloc[-1])
            previous_hist = float(frame["macd_hist"].iloc[-2])
            hist_slope = current_hist - previous_hist
            if np.isfinite(current_hist) and np.isfinite(previous_hist):
                result.update({"macd_hist": current_hist, "macd_hist_previous": previous_hist, "macd_hist_slope": hist_slope})
        except (TypeError, ValueError):
            pass
    return result


def build_price_zone(frame, side, lr_mid=None):
    """Build a fixed 1h support/resistance box on the correct side of LogReg midline."""
    if frame is None or len(frame) < 10 or side not in ("BUY", "SELL"):
        return None
    recent = frame.iloc[-10:]
    if lr_mid is not None:
        try:
            axis = float(lr_mid)
        except (TypeError, ValueError):
            return None
        if not np.isfinite(axis) or axis <= 0:
            return None
        if side == "BUY":
            # A BUY support must be structurally below the current 1h LogReg midline.
            eligible = recent[
                (recent.low.astype(float) < recent.open.astype(float))
                & (recent.open.astype(float) < axis)
            ]
        else:
            # A SELL resistance must be structurally above the current 1h LogReg midline.
            eligible = recent[
                (recent.high.astype(float) > recent.open.astype(float))
                & (recent.open.astype(float) > axis)
            ]
        if eligible.empty:
            return None
    else:
        # Backward compatibility for callers migrating legacy snapshots.
        eligible = recent
    if side == "BUY":
        idx = eligible.low.astype(float).idxmin()
        candle = eligible.loc[idx]
        low = float(candle.low)
        high = float(candle.open)
        source = "last_10x1h_support"
    else:
        idx = eligible.high.astype(float).idxmax()
        candle = eligible.loc[idx]
        high = float(candle.high)
        low = float(candle.open)
        source = "last_10x1h_resistance"
    if not np.isfinite(low) or not np.isfinite(high) or low <= 0 or high <= low:
        return None
    return {
        "zone_low": low, "zone_high": high,
        "zone_level": (low + high) / 2.0,
        "zone_source": source,
        "zone_created_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }

def find_macd_transition(d, side):
    """Return a direction-correct MACD/Signal cross in the latest three CLOSED 1h candles.

    BUY requires MACD to cross above Signal while both lines are below zero.
    SELL requires MACD to cross below Signal while both lines are above zero.
    """
    if d is None or len(d) < 4 or side not in ("BUY", "SELL"):
        return None
    if any(column not in d for column in ("macd", "macd_sig")):
        return None
    start = max(1, len(d) - 3)
    for index in range(len(d) - 1, start - 1, -1):
        try:
            previous = float(d["macd"].iloc[index - 1]) - float(d["macd_sig"].iloc[index - 1])
            current_macd = float(d["macd"].iloc[index])
            current_signal = float(d["macd_sig"].iloc[index])
            current = current_macd - current_signal
        except (TypeError, ValueError):
            continue
        if not all(np.isfinite(value) for value in (previous, current, current_macd, current_signal)):
            continue
        crossed = previous <= 0 < current if side == "BUY" else previous >= 0 > current
        zero_aligned = (
            current_macd < 0 and current_signal < 0 if side == "BUY"
            else current_macd > 0 and current_signal > 0
        )
        if crossed and zero_aligned:
            return index
    return None


def hourly_filter_diagnostic(d, technical_rating=None):
    """Return auditable 1h filter states without dropping rows with missing oscillators."""
    result = {
        "side": None, "slope": None,
        "rsi_position": "unknown", "rsi_cross": "unknown",
        "macd_position": "unknown", "macd_cross": "unknown", "macd_cross_time": None,
        "macd_cross_value": None, "macd_cross_signal": None, "macd_cross_zero_position": "نامشخص",
        "rsi_value": None, "rsi_signal": None,
        "macd_value": None, "macd_signal": None, "macd_hist": None,
        "macd_hist_previous": None, "macd_hist_slope": None, "rsi_cross_time": None,
        "technical_rating_1h": None, "technical_rating_status": "unknown", "technical_rating_position": "unknown",
    }
    if d is None or d.empty:
        return result
    row = d.iloc[-1]  # Always the latest CLOSED candle; never fall back to an older valid row.
    try:
        slope = float(row["lr_slope_pct"])
    except (KeyError, TypeError, ValueError):
        return result
    if not np.isfinite(slope) or slope == 0:
        return result
    side = "BUY" if slope > 0 else "SELL"
    result.update({"side": side, "slope": slope})
    rating = (technical_rating or {}).get("ratings", {}).get("1h")
    result["technical_rating_1h"] = rating
    result["technical_rating_status"] = (technical_rating or {}).get("status", "unavailable")
    if rating in ("BULLISH", "BEARISH", "NEUTRAL"):
        expected = "BULLISH" if side == "BUY" else "BEARISH"
        result["technical_rating_position"] = "aligned" if rating == expected else "opposed"

    def pair_status(a, b, aligned):
        try:
            a, b = float(a), float(b)
        except (TypeError, ValueError):
            return "unknown"
        if not (np.isfinite(a) and np.isfinite(b)):
            return "unknown"
        if a == b:
            return "opposed"
        return "aligned" if aligned(a, b) else "opposed"

    result["rsi_position"] = pair_status(
        row.get("rsi"), row.get("rsi_sig"),
        (lambda a, b: a > b) if side == "BUY" else (lambda a, b: a < b),
    )
    macd_cross_index = find_macd_transition(d, side)
    if macd_cross_index is not None:
        cross_macd = float(d["macd"].iloc[macd_cross_index])
        cross_signal = float(d["macd_sig"].iloc[macd_cross_index])
        result.update({
            "macd_cross": "formed",
            "macd_cross_time": d.index[macd_cross_index].isoformat(),
            "macd_cross_value": cross_macd,
            "macd_cross_signal": cross_signal,
            "macd_cross_zero_position": "زیر صفر" if side == "BUY" else "بالای صفر",
        })
    elif len(d) >= 4 and all(
        column in d and np.isfinite(pd.to_numeric(d[column].iloc[-3:], errors="coerce")).all()
        for column in ("macd", "macd_sig")
    ):
        result["macd_cross"] = "not_formed"
    try:
        hist_now = float(d["macd_hist"].iloc[-1])
        hist_previous = float(d["macd_hist"].iloc[-2])
        hist_slope = hist_now - hist_previous
        if np.isfinite(hist_now) and np.isfinite(hist_previous) and np.isfinite(hist_slope):
            result["macd_position"] = (
                "aligned" if (hist_slope > 0 if side == "BUY" else hist_slope < 0)
                else "opposed"
            )
            result.update({
                "macd_hist": hist_now, "macd_hist_previous": hist_previous,
                "macd_hist_slope": hist_slope,
            })
    except (KeyError, IndexError, TypeError, ValueError):
        pass
    for key, col in (("rsi_value", "rsi"), ("rsi_signal", "rsi_sig"),
                     ("macd_value", "macd"), ("macd_signal", "macd_sig")):
        try:
            value = float(row[col])
            result[key] = value if np.isfinite(value) else None
        except (KeyError, TypeError, ValueError):
            pass

    # Require both relative positions inside the latest four CLOSED candles,
    # with the latest candle aligned to the LogReg direction. The crossover
    # itself is qualified by interpolated RSI at the RSI/Signal intersection vs 50.
    cross_index = find_rsi_transition(d, side, allow_unconfirmed=True)
    if cross_index is not None:
        result["rsi_cross"] = "formed"
        result["rsi_cross_time"] = d.index[cross_index].isoformat()
    elif len(d) >= 4:
        window = d.iloc[-4:]
        needed = ["rsi", "rsi_sig"]
        if all(
            col in window and np.isfinite(pd.to_numeric(window[col], errors="coerce")).all()
            for col in needed
        ):
            result["rsi_cross"] = "not_formed"
    return result

def rsi_cross_axis_snapshot(d, index):
    """Capture RSI at the RSI/Signal intersection; RSI 50 is the middle axis."""
    if d is None or index <= 0 or index >= len(d):
        return {}
    try:
        rsi_prev, rsi_now = float(d["rsi"].iloc[index - 1]), float(d["rsi"].iloc[index])
        sig_prev, sig_now = float(d["rsi_sig"].iloc[index - 1]), float(d["rsi_sig"].iloc[index])
    except (KeyError, TypeError, ValueError, IndexError):
        return {}
    if not all(np.isfinite(x) for x in (rsi_prev, rsi_now, sig_prev, sig_now)):
        return {}
    previous_diff, current_diff = rsi_prev - sig_prev, rsi_now - sig_now
    denominator = current_diff - previous_diff
    if denominator == 0:
        return {}
    fraction = -previous_diff / denominator
    if not np.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        return {}
    rsi_at_cross = rsi_prev + fraction * (rsi_now - rsi_prev)
    result = {
        "rsi_cross_rsi": rsi_at_cross,
        "rsi_cross_signal": rsi_at_cross,
        "rsi_cross_fraction": fraction,
        "rsi_cross_axis_position": (
            "زیر RSI 50" if rsi_at_cross < 50 else
            "بالای RSI 50" if rsi_at_cross > 50 else "روی RSI 50"
        ),
    }
    try:
        price, mid = float(d["close"].iloc[index]), float(d["lr_mid"].iloc[index])
        if np.isfinite(price) and np.isfinite(mid):
            result.update({"rsi_cross_price": price, "rsi_cross_lr_mid": mid})
    except (KeyError, TypeError, ValueError, IndexError):
        pass
    return result


def last_closed_candle_confirms_side(d, side):
    """Use the latest CLOSED 1h candle relative to its LogReg midline as the fallback axis."""
    if d is None or d.empty or side not in ("BUY", "SELL"):
        return False
    try:
        close = float(d["close"].iloc[-1])
        mid = float(d["lr_mid"].iloc[-1])
    except (KeyError, TypeError, ValueError, IndexError):
        return False
    if not (np.isfinite(close) and np.isfinite(mid)):
        return False
    return close < mid if side == "BUY" else close > mid


def rsi_cross_confirms_side(d, side, rsi_at_cross):
    """Accept a cross when either its interpolated RSI or the latest closed candle is aligned."""
    try:
        rsi_at_cross = float(rsi_at_cross)
    except (TypeError, ValueError):
        rsi_at_cross = float("nan")
    rsi_ok = (
        np.isfinite(rsi_at_cross)
        and (rsi_at_cross < 50 if side == "BUY" else rsi_at_cross > 50)
    ) if side in ("BUY", "SELL") else False
    return bool(rsi_ok or last_closed_candle_confirms_side(d, side))


def find_rsi_transition(d, side, allow_unconfirmed=False):
    """Find a directional RSI/Signal cross; priority movers may waive only its RSI/LogReg location check."""
    if d is None or len(d) < 4 or side not in ("BUY", "SELL"):
        return None
    window = d.iloc[-4:]
    if not all(
        col in window and np.isfinite(pd.to_numeric(window[col], errors="coerce")).all()
        for col in ("rsi", "rsi_sig")
    ):
        return None
    relations = np.sign(
        window["rsi"].to_numpy(dtype=float) - window["rsi_sig"].to_numpy(dtype=float)
    )
    aligned = 1 if side == "BUY" else -1
    if relations[-1] != aligned or not np.any(relations[:-1] == -aligned):
        return None
    start = len(d) - 4
    for i in range(len(d) - 1, start, -1):
        previous = float(d.rsi.iloc[i - 1]) - float(d.rsi_sig.iloc[i - 1])
        current = float(d.rsi.iloc[i]) - float(d.rsi_sig.iloc[i])
        transitioned = previous <= 0 < current if side == "BUY" else previous >= 0 > current
        if not transitioned:
            continue
        if allow_unconfirmed:
            return i
        cross = rsi_cross_axis_snapshot(d, i)
        try:
            rsi_at_cross = float(cross["rsi_cross_rsi"])
        except (KeyError, TypeError, ValueError):
            continue
        if rsi_cross_confirms_side(d, side, rsi_at_cross):
            return i
    return None


def summarize_filter_diagnostics(per_symbol):
    """Aggregate counts by LogReg direction and by independently auditable filter stage."""
    summary = {}
    for side in ("BUY", "SELL"):
        rows = [x for x in per_symbol.values() if x.get("side") == side]
        def count(field, value):
            return sum(x.get(field) == value for x in rows)
        summary[side] = {
            "logreg_direction": len(rows),
            "rsi_position_aligned": count("rsi_position", "aligned"),
            "rsi_position_opposed": count("rsi_position", "opposed"),
            "rsi_position_unknown": count("rsi_position", "unknown"),
            "rsi_cross_formed": count("rsi_cross", "formed"),
            "rsi_cross_not_formed": count("rsi_cross", "not_formed"),
            "rsi_cross_unknown": count("rsi_cross", "unknown"),
            # MACD is stage two: count it only for symbols that passed RSI position and cross.
            "rsi_passed": sum(
                x.get("rsi_position") == "aligned" and x.get("rsi_cross") == "formed"
                for x in rows
            ),
            "macd_cross_formed": sum(
                x.get("rsi_position") == "aligned" and x.get("rsi_cross") == "formed"
                and x.get("macd_cross") == "formed" for x in rows
            ),
            "macd_cross_not_formed": sum(
                x.get("rsi_position") == "aligned" and x.get("rsi_cross") == "formed"
                and x.get("macd_cross") == "not_formed" for x in rows
            ),
            "macd_aligned": sum(
                x.get("rsi_position") == "aligned" and x.get("rsi_cross") == "formed"
                and x.get("macd_position") == "aligned" for x in rows
            ),
            "macd_opposed": sum(
                x.get("rsi_position") == "aligned" and x.get("rsi_cross") == "formed"
                and x.get("macd_position") == "opposed" for x in rows
            ),
            "macd_unknown": sum(
                x.get("rsi_position") == "aligned" and x.get("rsi_cross") == "formed"
                and x.get("macd_position") == "unknown" for x in rows
            ),
            "technical_rating_aligned": count("technical_rating_position", "aligned"),
            "technical_rating_opposed": count("technical_rating_position", "opposed"),
            "technical_rating_unknown": count("technical_rating_position", "unknown"),
            "all_oscillator_filters_pass": sum(
                x.get("rsi_position") == "aligned"
                and x.get("rsi_cross") == "formed"
                and x.get("macd_position") == "aligned" for x in rows
            ),
        }
    return summary


def find_opposite_rsi_transition(d, side, after=None):
    """Find any closed-candle RSI/Signal cross against an existing setup after its original cross."""
    if (
        d is None or len(d) < 2 or side not in ("BUY", "SELL")
        or "rsi" not in d or "rsi_sig" not in d
    ):
        return None
    after_stamp = pd.to_datetime(after, utc=True, errors="coerce") if after else None
    if after_stamp is not None and pd.isna(after_stamp):
        after_stamp = None
    for index in range(len(d) - 1, 0, -1):
        if after_stamp is not None:
            candle_time = pd.Timestamp(d.index[index])
            if candle_time.tzinfo is None:
                candle_time = candle_time.tz_localize("UTC")
            else:
                candle_time = candle_time.tz_convert("UTC")
            if candle_time <= after_stamp:
                continue
        try:
            previous = float(d["rsi"].iloc[index - 1]) - float(d["rsi_sig"].iloc[index - 1])
            current = float(d["rsi"].iloc[index]) - float(d["rsi_sig"].iloc[index])
        except (TypeError, ValueError, IndexError):
            continue
        if not (np.isfinite(previous) and np.isfinite(current)):
            continue
        crossed_against = (
            previous >= 0 and current < 0 if side == "BUY"
            else previous <= 0 and current > 0
        )
        if crossed_against:
            return index
    return None


def invalidate_setup_on_reverse_rsi_cross(state, symbol, setup, hourly):
    """Invalidate the exact saved setup and its Top-10/reserve membership on a true reverse RSI cross."""
    if not isinstance(setup, dict) or setup.get("side") not in ("BUY", "SELL"):
        return False
    original_cross = setup.get("rsi_cross") or setup.get("setup_time")
    reverse_index = find_opposite_rsi_transition(hourly, setup.get("side"), original_cross)
    if reverse_index is None:
        return False
    setup_time = setup.get("setup_time") or original_cross
    state.setdefault("active_setups", {}).pop(symbol, None)
    for key in ("top10_members", "top10_reserve"):
        state[key] = [
            item for item in (state.get(key, []) or [])
            if not (
                isinstance(item, dict)
                and item.get("symbol") == symbol
                and item.get("side") == setup.get("side")
                and (item.get("setup_time") or item.get("rsi_cross")) == setup_time
            )
        ]
    return True


def _detect_priority_hourly_candidate(frame, d, side, priority_change_pct):
    """Discover a qualifying >10% mover without requiring LogReg slope direction alignment."""
    if side not in ("BUY", "SELL") or d is None or len(d) < 4:
        return None
    last = len(d) - 1
    try:
        slope = float(d["lr_slope_pct"].iloc[last])
        rsi_value, rsi_signal = float(d["rsi"].iloc[last]), float(d["rsi_sig"].iloc[last])
        hist_slope = float(d["macd_hist_slope"].iloc[last])
        macd_value, macd_signal = float(d["macd"].iloc[last]), float(d["macd_sig"].iloc[last])
        hist_now, hist_previous = float(d["macd_hist"].iloc[last]), float(d["macd_hist"].iloc[last - 1])
        lr_mid, price = float(d["lr_mid"].iloc[last]), float(d["close"].iloc[last])
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    values = (slope, rsi_value, rsi_signal, hist_slope, macd_value, macd_signal,
              hist_now, hist_previous, lr_mid, price)
    if not all(np.isfinite(value) for value in values):
        return None
    if not rsi_position_matches_side({"side": side, "rsi_value": rsi_value, "rsi_signal": rsi_signal}):
        return None
    if not histogram_tip_slope_matches_side(d["macd_hist"].iloc[-2:].to_numpy(dtype=float), side):
        return None
    cross_index = find_rsi_transition(d, side)
    if cross_index is None:
        return None
    zone = build_price_zone(frame, side, lr_mid)
    if not zone:
        return None
    cross_time = d.index[cross_index].isoformat()
    candidate = {
        "side": side, "rank_score": abs(slope), "rsi_cross": cross_time,
        "setup_time": cross_time, **rsi_cross_axis_snapshot(d, cross_index),
        "macd_value": macd_value, "macd_signal": macd_signal,
        "macd_hist": hist_now, "macd_hist_previous": hist_previous,
        "macd_hist_slope": hist_slope, "macd_setup_hist_slope": hist_slope,
        "macd_direction": side, "hour_candle": d.index[last].isoformat(),
        "price": price, "lr_mid": lr_mid, "lr_slope_log": float(np.log1p(slope / 100.0)),
        "logreg_slope_pct": slope, "priority_48h_move": True,
        "priority_48h_change_pct": float(priority_change_pct), **zone,
    }
    return candidate if candidate_report_eligible(candidate) else None


def detect_hourly(frame, calculated=None, priority_side=None, priority_change_pct=None, priority_moves=None):
    """Detect the normal LogReg-aligned setup, or either qualifying >10% mover direction."""
    if len(frame) < LOOKBACK + RSI_LENGTH + RSI_SIGNAL_LENGTH + 5:
        return None
    d = calculated if calculated is not None else indicators(frame)
    if d is None or len(d) < 4:
        return None
    options = priority_moves
    if options is None and priority_side in ("BUY", "SELL") and priority_change_pct is not None:
        options = [(priority_side, priority_change_pct)]
    for side, change_pct in (options or []):
        priority_candidate = _detect_priority_hourly_candidate(frame, d, side, change_pct)
        if priority_candidate is not None:
            return priority_candidate

    diag = hourly_filter_diagnostic(d)
    if diag["side"] is None or diag["rsi_position"] != "aligned" or diag["rsi_cross"] != "formed":
        return None
    if diag["macd_position"] != "aligned":
        return None
    last = len(d) - 1
    slope = float(d.lr_slope_pct.iloc[last])
    if slope == 0:
        return None
    side = "BUY" if slope > 0 else "SELL"
    rsi_cross = find_rsi_transition(d, side)
    if rsi_cross is None:
        return None
    zone = build_price_zone(frame, side, float(d.lr_mid.iloc[last])) or {}
    cross_time = d.index[rsi_cross].isoformat()
    return {
        "side": side, "rank_score": abs(slope), "rsi_cross": cross_time,
        **rsi_cross_axis_snapshot(d, rsi_cross),
        "macd_value": float(d.macd.iloc[last]), "macd_signal": float(d.macd_sig.iloc[last]),
        "macd_hist": float(d.macd_hist.iloc[last]), "macd_hist_previous": float(d.macd_hist.iloc[last - 1]),
        "macd_hist_slope": float(d.macd_hist_slope.iloc[last]),
        "macd_setup_hist_slope": float(d.macd_hist_slope.iloc[last]),
        "macd_cross": diag["macd_cross_time"], "macd_cross_value": diag["macd_cross_value"],
        "macd_cross_signal": diag["macd_cross_signal"], "macd_cross_zero_position": diag["macd_cross_zero_position"],
        "macd_direction": side, "hour_candle": d.index[last].isoformat(),
        "setup_time": cross_time, "price": float(d.close.iloc[last]), "lr_mid": float(d.lr_mid.iloc[last]),
        "lr_slope_log": float(np.log1p(slope / 100.0)), **zone,
    }

def cross_snapshot_from_indicators(d, side, cross_time):
    """Recover immutable RSI-cross evidence using the RSI value at the exact intersection."""
    if d is None or d.empty or side not in ("BUY", "SELL") or not cross_time:
        return {}
    stamp = pd.to_datetime(cross_time, utc=True, errors="coerce")
    if pd.isna(stamp):
        return {}
    try:
        index = d.index.get_indexer([stamp])[0]
    except (TypeError, ValueError):
        return {}
    if index <= 0:
        return {}
    crossed = crossed_up(d.rsi, d.rsi_sig, index) if side == "BUY" else crossed_down(d.rsi, d.rsi_sig, index)
    if not crossed:
        return {}
    snapshot = rsi_cross_axis_snapshot(d, index)
    if not snapshot or not rsi_cross_confirms_side(d, side, snapshot.get("rsi_cross_rsi")):
        return {}
    return snapshot


def setup_timestamp_age_hours(value, now=None):
    """Age from the actual 1h RSI crossover, independent of box creation time."""
    if not value:
        return float("inf")
    stamp = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(stamp):
        return float("inf")
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    return max(0.0, (now.tz_convert("UTC") - stamp).total_seconds() / 3600.0)


def setup_age_hours(setup, now=None):
    raw = setup.get("box_created_at") or setup.get("zone_created_at") or setup.get("setup_time") or setup.get("hour_candle")
    if not raw:
        return float("inf")
    stamp = pd.to_datetime(raw, utc=True, errors="coerce")
    if pd.isna(stamp):
        return float("inf")
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    return max(0.0, (now.tz_convert("UTC") - stamp).total_seconds() / 3600.0)


def update_active_setups(state, detected, symbol, current_price, current_slope, rsi_value=None, rsi_signal=None, macd_value=None, macd_signal=None, macd_hist_slope=None, now=None, require_rsi=False, require_macd=False, priority_48h_change_pct=None):
    """Keep each RSI-confirmed 10-candle level visible for 34h; allow touch-trigger entries for 24h."""
    setups = state.setdefault("active_setups", {})
    old = setups.get(symbol)
    if detected:
        identity = f"{detected['side']}:{detected['rsi_cross']}"
        if old and old.get("side") == detected["side"] and old.get("rsi_cross") == detected["rsi_cross"]:
            old["identity"] = identity
            old["setup_time"] = detected["setup_time"]
            for field in ("macd_value", "macd_signal", "macd_direction"):
                if field in detected:
                    old[field] = detected[field]
            # Refresh cross-candle evidence for legacy setups without resetting
            # their already-fixed support/resistance box or its creation time.
            for field in (
                "rsi_cross_price", "rsi_cross_lr_mid", "rsi_cross_rsi",
                "rsi_cross_signal", "rsi_cross_axis_position",
                "hour_candle", "price", "lr_mid", "lr_slope_log", "rank_score",
                "priority_48h_move", "priority_48h_change_pct",
            ):
                if field in detected:
                    old[field] = detected[field]
            # Preserve the two-bar histogram-tip slope that confirmed discovery.
            # The later return-to-box stage checks the live two-bar slope again.
            if old.get("macd_setup_value") is None:
                old["macd_setup_value"] = detected.get("macd_value")
                old["macd_setup_signal"] = detected.get("macd_signal")
                old["macd_setup_hist_slope"] = detected.get("macd_hist_slope")
            if not old.get("macd_cross") and detected.get("macd_cross"):
                for field in ("macd_cross", "macd_cross_value", "macd_cross_signal", "macd_cross_zero_position"):
                    old[field] = detected.get(field)
            # If no structurally valid box existed at the first confirmation,
            # accept the first valid box found for this same cross. Never move an
            # already-established box or reset its lifetime on later scans.
            if (
                (old.get("zone_low") is None or old.get("zone_high") is None)
                and detected.get("zone_low") is not None
                and detected.get("zone_high") is not None
            ):
                for field in ("zone_low", "zone_high", "zone_level", "zone_source", "zone_created_at"):
                    if field in detected:
                        old[field] = detected[field]
                old["box_created_at"] = detected.get("zone_created_at") or detected.get("setup_time")
        elif not old or old.get("identity") != identity:
            old = {**detected, "identity": identity, "created_at": tehran_now()}
            old["macd_setup_value"] = detected.get("macd_value")
            old["macd_setup_signal"] = detected.get("macd_signal")
            old["macd_setup_hist_slope"] = detected.get("macd_hist_slope")
            for field in ("macd_cross", "macd_cross_value", "macd_cross_signal", "macd_cross_zero_position"):
                old[field] = detected.get(field)
            old["box_created_at"] = detected.get("zone_created_at") or detected.get("setup_time")
            setups[symbol] = old
    if not old:
        return None
    if not old.get("setup_time"):
        old["setup_time"] = old.get("hour_candle") or (now or pd.Timestamp.now(tz="UTC")).isoformat()
    if not old.get("box_created_at"):
        old["box_created_at"] = old.get("zone_created_at") or old["setup_time"]
    age = setup_age_hours(old, now)
    if age >= 34.0:
        setups.pop(symbol, None)
        return None
    # Invalidate a stored setup as soon as the signed 1h LogReg slope reverses.
    try:
        signed_slope = float(current_slope)
    except (TypeError, ValueError):
        signed_slope = float("nan")
    if priority_48h_change_pct is not None:
        old["priority_48h_change_pct"] = float(priority_48h_change_pct)
    else:
        old.pop("priority_48h_change_pct", None)
    old["priority_48h_move"] = is_priority_48h_candidate(old)
    slope_reversed = (
        (old.get("side") == "BUY" and signed_slope <= 0)
        or (old.get("side") == "SELL" and signed_slope >= 0)
    )
    if not np.isfinite(signed_slope) or (slope_reversed and not old["priority_48h_move"]):
        # Keep the fixed box in memory for its full 34h lifetime. A temporary
        # LogReg reversal blocks list eligibility, but must not erase the box
        # needed for chart rendering and a later return-to-box recheck.
        old["directional_setup_active"] = False
        return None
    old["directional_setup_active"] = True
    side = old.get("side")
    if detected and detected.get("side") != side:
        setups.pop(symbol, None)
        return None
    # Missing/non-finite oscillator data is a temporary data-quality gap, not
    # evidence that a valid setup has reversed. Preserve the setup, but keep it
    # out of this scan's candidate list until fresh values are available.
    if require_rsi or rsi_value is not None or rsi_signal is not None:
        try:
            rsi_value, rsi_signal = float(rsi_value), float(rsi_signal)
        except (TypeError, ValueError):
            return None
        if not (np.isfinite(rsi_value) and np.isfinite(rsi_signal)):
            return None
        rsi_aligned = (
            rsi_value > rsi_signal if side == "BUY"
            else rsi_value < rsi_signal if side == "SELL" else False
        )
        if not rsi_aligned:
            setups.pop(symbol, None)
            return None
        old["rsi_value"] = rsi_value
        old["rsi_signal"] = rsi_signal
        old["rsi_position"] = "RSI بالاتر از Signal" if side == "BUY" else "RSI پایین‌تر از Signal"
    if require_macd or macd_hist_slope is not None:
        try:
            macd_hist_slope = float(macd_hist_slope)
            macd_value = float(macd_value)
            macd_signal = float(macd_signal)
        except (TypeError, ValueError):
            return None
        if not all(np.isfinite(value) for value in (macd_hist_slope, macd_value, macd_signal)):
            return None
        # A one-candle histogram slowdown is not enough to invalidate an RSI setup.
        # Remove it only when both histogram momentum and the MACD/Signal position
        # have turned against the setup direction.
        histogram_opposed = (
            macd_hist_slope < 0 if side == "BUY"
            else macd_hist_slope > 0 if side == "SELL" else True
        )
        macd_lines_opposed = (
            macd_value < macd_signal if side == "BUY"
            else macd_value > macd_signal if side == "SELL" else True
        )
        if histogram_opposed and macd_lines_opposed:
            setups.pop(symbol, None)
            return None
        old["macd_hist_slope"] = macd_hist_slope
        old["macd_relation"] = (
            "مومنتوم هیستوگرام موقتاً خلاف جهت" if histogram_opposed
            else "شیب نوک میله‌های هیستوگرام مثبت" if macd_hist_slope > 0            else "شیب نوک میله‌های هیستوگرام منفی" if macd_hist_slope < 0
            else "شیب هیستوگرام خنثی"        )
    old["last_price"] = float(current_price) if current_price is not None and np.isfinite(float(current_price)) and float(current_price) > 0 else None
    low, high = old.get("zone_low"), old.get("zone_high")
    old["in_zone"] = (
        old["last_price"] is not None and low is not None and high is not None
        and float(low) <= old["last_price"] <= float(high)
    )
    old["age_hours"] = age
    old["grace_active"] = False
    old["signal_valid"] = age < 24.0 and low is not None and high is not None
    old["eligible"] = age < 34.0 and low is not None and high is not None
    old["zone_valid_until"] = (pd.Timestamp(old["box_created_at"]) + pd.Timedelta(hours=34)).isoformat()
    old["signal_valid_until"] = (pd.Timestamp(old["box_created_at"]) + pd.Timedelta(hours=24)).isoformat()
    # Preserve out-of-box state. The live scanner enforces the return-to-box
    # histogram/RSI checks after the three-hour grace period in scan_hourly_symbol.
    if require_macd and not old["in_zone"]:
        return None
    return old


def entry_zone_allowed(candidate, entry_price, now=None):
    """Require a touch of the stored support/resistance box and a trigger within 24h of box creation."""
    age = setup_age_hours(candidate, now)
    if age >= 24.0:
        return False
    low, high = candidate.get("zone_low"), candidate.get("zone_high")
    current_price = candidate.get("last_price")
    if low is None or high is None or current_price is None:
        return False
    low, high = float(low), float(high)
    return low <= float(current_price) <= high and low <= float(entry_price) <= high


def closed_candles(frame, timeframe_seconds, now=None):
    if frame is None or frame.empty:
        return frame
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    else:
        now = now.tz_convert("UTC")
    # Kraken chart timestamps are candle opening times. Test/stub frames with
    # non-time indexes cannot be classified as open, so leave them unchanged.
    latest_open = pd.to_datetime(frame.index[-1], utc=True, errors="coerce")
    if pd.isna(latest_open):
        return frame
    if (now - latest_open).total_seconds() < timeframe_seconds:
        return frame.iloc[:-1]
    return frame


def histogram_tip_slope(histogram):
    """Return the slope between the tips of the latest two CLOSED histogram bars."""
    values = np.asarray(histogram, dtype=float)[-2:]
    if len(values) != 2 or not np.isfinite(values).all():
        return None
    slope = float(values[1] - values[0])
    return slope if np.isfinite(slope) else None


def histogram_tip_slope_matches_side(histogram, side):
    """Require the connected last-two 1h histogram tips to slope with the setup."""
    if side not in ("BUY", "SELL"):
        return False
    slope = histogram_tip_slope(histogram)
    return slope is not None and (slope > 0 if side == "BUY" else slope < 0)



def macd_histogram_only(frame):
    """Calculate only the MACD histogram required by the 15m/5m triggers."""
    close = frame["close"].astype(float)
    values = close.to_numpy(dtype=float)

    def seeded_ema(series, length):
        out = np.full(len(series), np.nan, dtype=float)
        if len(series) < length:
            return out
        alpha = 2.0 / (length + 1.0)
        out[length - 1] = float(np.mean(series[:length]))
        for i in range(length, len(series)):
            out[i] = alpha * series[i] + (1.0 - alpha) * out[i - 1]
        return out

    fast = seeded_ema(values, MACD_FAST)
    slow = seeded_ema(values, MACD_SLOW)
    line = np.full(len(values), np.nan, dtype=float)
    valid = np.isfinite(fast) & np.isfinite(slow)
    line[valid] = fast[valid] - slow[valid]
    valid_line = line[valid]
    signal = seeded_ema(valid_line, MACD_SIGNAL)
    signal_full = np.full(len(values), np.nan, dtype=float)
    if len(signal):
        first = int(np.flatnonzero(valid)[0])
        signal_full[first:first + len(signal)] = signal
    return pd.DataFrame({"macd_hist": line - signal_full}, index=frame.index)


def histogram_pivot_confirmation(histogram, side):
    """One V (BUY) or inverted-V (SELL) in the latest six closed 15m histogram bars."""
    values = np.asarray(histogram, dtype=float)[-6:]
    if len(values) != 6 or not np.isfinite(values).all() or side not in ("BUY", "SELL"):
        return False
    # The pivot may be above, below, or cross the zero line. The final
    # histogram segment must also point in the signal direction.
    final_leg_aligned = values[-1] > values[-2] if side == "BUY" else values[-1] < values[-2]
    if not final_leg_aligned:
        return False
    for pivot in range(4, 0, -1):
        left, tip, right = values[pivot - 1], values[pivot], values[pivot + 1]
        if side == "BUY" and tip < left and tip < right and values[-1] > tip:
            return True
        if side == "SELL" and tip > left and tip > right and values[-1] < tip:
            return True
    return False


def trigger_15m_event_key(candidate):
    """Stable identity for one immutable hourly setup."""
    setup_time = candidate.get("setup_time") or candidate.get("rsi_cross") or candidate.get("hour_candle")
    if not setup_time:
        return None
    return f"{candidate.get('symbol')}:{candidate.get('side')}:{setup_time}"


def trigger_15m_event_active(confirmed_at, now=None):
    """A confirmed 15m trigger opens a two-hour window for the 5m trigger only."""
    if not confirmed_at:
        return False
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    stamp = pd.to_datetime(confirmed_at, utc=True, errors="coerce")
    if pd.isna(stamp):
        return False
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    else:
        now = now.tz_convert("UTC")
    age = (now - stamp).total_seconds()
    return 0 <= age < TRIGGER_5M_WINDOW_SECONDS


def trigger_15m(frame, side, now=None, rsi_cross_time=None):
    """15m trigger: exactly six closed MACD-histogram bars; V / inverted-V only."""
    status = trigger_15m_filter_status(frame, side, now)
    return status.get("trigger")



def aggregate_10m_candles(frame5, now=None):
    """Build complete 10m OHLCV bars from closed 5m Kraken candles."""
    if frame5 is None or frame5.empty:
        return None
    now = now or pd.Timestamp.now(tz="UTC")
    closed5 = closed_candles(frame5, 5 * 60, now)
    if closed5 is None or closed5.empty:
        return None
    grouped = closed5.resample("10min", label="left", closed="left", origin="epoch").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"),
        close_count=("close", "count"),
    )
    grouped = grouped[grouped["close_count"] == 2].drop(columns=["close_count"])
    grouped = closed_candles(grouped, 10 * 60, now)
    return grouped if grouped is not None and not grouped.empty else None


def trigger_10m(frame, side):
    """10m entry: close breaks the previous three-bar range with elevated volume and EMA alignment."""
    if frame is None or len(frame) < 21:
        return None
    d = indicators(frame).dropna(subset=["ema20", "ema9", "ema21"])
    if len(d) < 22:
        return None
    i = len(d) - 1
    prior = d.iloc[i - 3:i]
    baseline = float(d.volume.iloc[i - 20:i].mean())
    volume_ok = baseline <= 0 or d.volume.iloc[i] >= 1.2 * baseline
    if side == "BUY":
        breakout = d.close.iloc[i] > prior.high.max()
        trend = d.close.iloc[i] > d.ema20.iloc[i] and d.ema9.iloc[i] > d.ema21.iloc[i]
    else:
        breakout = d.close.iloc[i] < prior.low.min()
        trend = d.close.iloc[i] < d.ema20.iloc[i] and d.ema9.iloc[i] < d.ema21.iloc[i]
    if breakout and trend and volume_ok:
        return d.index[i].isoformat()
    return None



def trigger_mark(value):
    return "✓" if value else "✗"


def _percentile_scores(values, higher_is_better):
    """Map a metric to 0..100 percentile scores; tied values share their average rank."""
    count = len(values)
    if count <= 1:
        return [100.0] * count
    order = sorted(range(count), key=lambda i: values[i], reverse=higher_is_better)
    scores = [0.0] * count
    position = 0
    while position < count:
        end = position + 1
        value = values[order[position]]
        while end < count and values[order[end]] == value:
            end += 1
        average_rank = (position + end - 1) / 2.0
        score = 100.0 - 100.0 * average_rank / (count - 1)
        for offset in range(position, end):
            scores[order[offset]] = score
        position = end
    return scores



def rsi_position_matches_side(item):
    """Fail closed unless the latest closed 1h RSI lines agree with the setup side."""
    try:
        value = float(item["rsi_value"])
        signal = float(item["rsi_signal"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return False
    if not (np.isfinite(value) and np.isfinite(signal)):
        return False
    if side == "BUY":
        return value > signal
    if side == "SELL":
        return value < signal
    return False


def macd_position_matches_side(item):
    """Require only the connected last-two histogram-tip slope to match BUY/SELL."""
    side = item.get("side")
    try:
        slope = float(item.get("macd_setup_hist_slope", item.get("macd_hist_slope")))
    except (KeyError, TypeError, ValueError):
        return False
    if not np.isfinite(slope) or slope == 0:
        return False
    return slope > 0 if side == "BUY" else slope < 0 if side == "SELL" else False


def hourly_fatigue_allows_candidate(report):
    """Only a positively confirmed healthy 1h fatigue state may pass selection or signal checks."""
    return isinstance(report, dict) and report.get("status") == "healthy"


def hourly_box_reentry_matches_side(setup, hourly):
    """At the 1h box revisit, require live RSI ordering and the latest two histogram tips to align."""
    if not isinstance(setup, dict) or hourly is None or len(hourly) < 2:
        return False
    side = setup.get("side")
    if side not in ("BUY", "SELL") or "macd_hist" not in hourly:
        return False
    if not histogram_tip_slope_matches_side(hourly["macd_hist"].iloc[-2:].to_numpy(), side):
        return False
    live = indicator_line_snapshot(hourly)
    return rsi_position_matches_side({**setup, **live})


def rsi_cross_axis_matches_side(item):
    """Validate crossover location; matching >10% movers waive RSI/LogReg-axis location only."""
    try:
        rsi = float(item["rsi_cross_rsi"])
        slope = float(item["logreg_slope_pct"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return False
    if not np.isfinite(slope) or side not in ("BUY", "SELL"):
        return False
    if is_priority_48h_candidate(item):
        return slope > 0 if side == "BUY" else slope < 0
    rsi_ok = np.isfinite(rsi) and (
        rsi < 50 if side == "BUY" else rsi > 50
    )
    candle_ok = False
    try:
        latest_close = float(item["price"])
        latest_mid = float(item["lr_mid"])
        if np.isfinite(latest_close) and np.isfinite(latest_mid):
            candle_ok = latest_close < latest_mid if side == "BUY" else latest_close > latest_mid
    except (KeyError, TypeError, ValueError):
        pass
    return bool(rsi_ok or candle_ok) and (
        slope > 0 if side == "BUY" else slope < 0
    )


def macd_cross_matches_side(item):
    """Validate the immutable MACD cross direction and its location relative to zero."""
    try:
        value = float(item["macd_cross_value"])
        signal = float(item["macd_cross_signal"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return False
    if not item.get("macd_cross") or not (np.isfinite(value) and np.isfinite(signal)):
        return False
    if side == "BUY":
        return value > signal and value < 0 and signal < 0
    if side == "SELL":
        return value < signal and value > 0 and signal > 0
    return False


def oscillator_positions_match_side(item):
    return rsi_position_matches_side(item) and macd_position_matches_side(item)


def candidate_report_eligible(item):
    """Keep a setup eligible from its confirmed RSI cross + 1h histogram-tip slope.
    Current oscillator movement does not erase the fixed box; the return-to-box
    stage separately rechecks live RSI ordering and the current two-tip slope.
    """
    if not isinstance(item, dict):
        return False
    if item.get("side") not in ("BUY", "SELL"):
        return False
    # Legacy snapshots have no immutable RSI-cross candle fields; keep their
    # previous strict live-oscillator validation during migration.
    rsi_discovery_fields = (
        "rsi_cross_price", "rsi_cross_lr_mid", "rsi_cross_rsi",
        "rsi_cross_signal", "logreg_slope_pct", "zone_low", "zone_high",
    )
    if any(item.get(field) is None for field in rsi_discovery_fields):
        return oscillator_positions_match_side(item)
    try:
        slope = float(item.get("logreg_slope_pct"))
        low, high = float(item.get("zone_low")), float(item.get("zone_high"))
    except (TypeError, ValueError):
        return False
    if not (np.isfinite(slope) and np.isfinite(low) and np.isfinite(high)
            and low > 0 and high > low):
        return False
    if item["side"] == "BUY" and slope <= 0:
        return False
    if item["side"] == "SELL" and slope >= 0:
        return False
    return (
        rsi_cross_axis_matches_side(item)
        and macd_position_matches_side(item)
    )


def macd_position_description(item):
    side = item.get("side")
    try:
        slope = float(item.get("macd_setup_hist_slope", item.get("macd_hist_slope")))
    except (KeyError, TypeError, ValueError):
        return "تأیید MACD نامشخص"
    if not np.isfinite(slope) or slope == 0:
        return "شیب خط اتصال دو نوک آخر هیستوگرام نامشخص یا صفر"
    histogram_text = "صعودی" if slope > 0 else "نزولی"
    aligned = (slope > 0 if side == "BUY" else slope < 0 if side == "SELL" else False)
    return f"شیب خط اتصال دو نوک آخر هیستوگرام {histogram_text} ({'همسو' if aligned else 'خلاف جهت'} {side})"


def rsi_position_description(item):
    """Build the displayed RSI relationship from numeric values, never stale text fields."""
    try:
        value = float(item["rsi_value"])
        signal = float(item["rsi_signal"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return "موقعیت RSI نامشخص"
    if not np.isfinite(value) or not np.isfinite(signal):
        return "موقعیت RSI نامشخص"
    relation = "RSI بالاتر از Signal" if value > signal else (
        "RSI پایین‌تر از Signal" if value < signal else "RSI برابر Signal"
    )
    if side in ("BUY", "SELL"):
        aligned = (value > signal) if side == "BUY" else (value < signal)
        return f"{relation} ({'همسو' if aligned else 'خلاف جهت'} {side})"
    return relation


def update_top10_reserve(state, ranked_all, current_top10, now=None):
    """Preserve displaced setups and their original three-hour / stage-two clocks."""
    now_value = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if now_value.tzinfo is None:
        now_value = now_value.tz_localize("UTC")
    now_value = now_value.tz_convert("UTC")
    now_text = now_value.isoformat()

    def same_setup(left, right):
        return (
            isinstance(left, dict) and isinstance(right, dict)
            and left.get("symbol") == right.get("symbol")
            and left.get("side") == right.get("side")
            and left.get("setup_time") == right.get("setup_time")
        )

    def timestamp(value):
        try:
            if value is None:
                return None
            parsed = pd.Timestamp(value)
            if pd.isna(parsed):
                return None
            if parsed.tzinfo is None:
                parsed = parsed.tz_localize("UTC")
            return parsed.tz_convert("UTC")
        except (TypeError, ValueError, OverflowError):
            return None

    def first_valid_timestamp(*values):
        for value in values:
            parsed = timestamp(value)
            if parsed is not None:
                return parsed
        return None

    def attach_lifecycle(item, previous=None):
        previous = previous if isinstance(previous, dict) else {}
        first_top10 = first_valid_timestamp(
            previous.get("last_top10_at"), item.get("last_top10_at")
        )
        if first_top10 is None:
            first_top10 = now_value
        reentry_at = first_valid_timestamp(
            previous.get("reentry_at"), item.get("reentry_at")
        )
        if reentry_at is not None and (now_value - reentry_at).total_seconds() >= 3 * 3600:
            reentry_at = None
        initial_active = (now_value - first_top10).total_seconds() < 3 * 3600
        stage2_active = (
            not initial_active and reentry_at is not None
            and (now_value - reentry_at).total_seconds() < 3 * 3600
        )
        phase = "initial" if initial_active else "stage2" if stage2_active else "stage2_waiting"
        item.update({
            "last_top10_at": first_top10.isoformat(),
            "reentry_at": reentry_at.isoformat() if reentry_at is not None else None,
            "stage2_last_in_zone": previous.get(
                "stage2_last_in_zone", item.get("stage2_last_in_zone", item.get("in_zone"))
            ),
            "stage2_return_seen": bool(previous.get(
                "stage2_return_seen", item.get("stage2_return_seen", False)
            )),
            "lifecycle_phase": phase,
            "signal_window_active": initial_active or stage2_active,
            "signal_window_start_at": (
                reentry_at.isoformat() if stage2_active
                else first_top10.isoformat() if initial_active else None
            ),
        })
        return item

    ranked_by_symbol = {
        item.get("symbol"): item for item in ranked_all
        if isinstance(item, dict) and item.get("symbol")
    }
    current_by_symbol = {
        item.get("symbol"): item for item in current_top10
        if isinstance(item, dict) and item.get("symbol")
    }
    previous_main = state.get("top10_members", [])
    previous_reserve = state.get("top10_reserve", [])
    previous_by_symbol = {
        item.get("symbol"): item for item in list(previous_main) + list(previous_reserve)
        if isinstance(item, dict) and item.get("symbol")
    }

    reserve_by_symbol = {}
    active_setups = state.get("active_setups", {})
    for previous in list(previous_main) + list(previous_reserve):
        if not isinstance(previous, dict):
            continue
        symbol = previous.get("symbol")
        if not symbol or symbol in current_by_symbol:
            continue
        latest = ranked_by_symbol.get(symbol)
        if latest is None:
            active = active_setups.get(symbol) if isinstance(active_setups, dict) else None
            if (
                isinstance(active, dict) and active.get("eligible")
                and same_setup(previous, active)
            ):
                latest = {**previous, **active, "symbol": symbol}
        if not latest or not same_setup(previous, latest):
            continue
        first_top10 = first_valid_timestamp(
            previous.get("last_top10_at"), latest.get("last_top10_at")
        )
        if first_top10 is None:
            continue
        reserve_item = attach_lifecycle(
            {**latest, "displaced_at": previous.get("displaced_at") or now_text},
            previous,
        )
        reserve_by_symbol[symbol] = reserve_item

    next_members = []
    for item in current_top10:
        symbol = item.get("symbol")
        previous = previous_by_symbol.get(symbol, {})
        if not same_setup(previous, item):
            previous = {}
        attach_lifecycle(item, previous)
        next_members.append({
            "symbol": symbol,
            "side": item.get("side"),
            "setup_time": item.get("setup_time"),
            "last_top10_at": item.get("last_top10_at"),
            "reentry_at": item.get("reentry_at"),
            "stage2_last_in_zone": item.get("stage2_last_in_zone"),
            "stage2_return_seen": item.get("stage2_return_seen", False),
        })

    reserve = sorted(
        reserve_by_symbol.values(),
        key=lambda item: item.get("last_top10_at") or "",
    )
    state["top10_members"] = next_members
    state["top10_reserve"] = reserve
    return reserve


def rank_candidates(items, limit=TOP_N):
    """Equal-weight ranking: BUY proximity to 24h low / SELL proximity to 24h high, plus directional slope."""
    valid = []
    for item in items:
        if not item:
            continue
        # The original RSI cross and MACD histogram-tip confirmation establish
        # the setup. Do not discard its fixed box when live oscillator lines move.
        if not candidate_report_eligible(item):
            continue
        distance = item.get("distance_from_24h_extreme_pct")
        if distance is None:
            # Backward compatibility for existing BUY-only snapshots/tests.
            distance = item.get("distance_from_day_low_pct")
        try:
            distance = float(distance)
            slope_strength = float(item.get("rank_score", 0) or 0)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(distance) or distance < 0 or not np.isfinite(slope_strength) or slope_strength <= 0:
            continue
        item["distance_from_24h_extreme_pct"] = distance
        valid.append(item)
    if not valid:
        return []
    proximity_scores = _percentile_scores(
        [float(x["distance_from_24h_extreme_pct"]) for x in valid],
        higher_is_better=False,
    )
    slope_scores = _percentile_scores(
        [float(x["rank_score"]) for x in valid],
        higher_is_better=True,
    )
    for item, proximity, slope in zip(valid, proximity_scores, slope_scores):
        item["proximity_score"] = proximity
        item["slope_score"] = slope
        item["average_score"] = (proximity + slope) / 2.0
    ranked = sorted(valid, key=lambda x: x["average_score"], reverse=True)[:limit]
    for rank, item in enumerate(ranked, 1):
        item["rank"] = rank
    return ranked


async def get_json(session, url, params=None):
    async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=20)) as response:
        response.raise_for_status()
        return await response.json()


async def instruments(session):
    data = await get_json(session, BASE + "/derivatives/api/v3/instruments")
    return sorted({
        item.get("symbol") for item in data.get("instruments", [])
        if item.get("symbol", "").startswith("PF_")
        and item.get("tradeable", True)
        and item.get("suspended", False) is False
    })


def ticker_market_price(ticker, now=None):
    """Use a fresh last fill; fall back to the live bid/ask midpoint or mark price."""
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    last = pd.to_numeric(ticker.get("last"), errors="coerce")
    stamp = pd.to_datetime(ticker.get("lastTime"), utc=True, errors="coerce")
    if pd.notna(last) and float(last) > 0 and pd.notna(stamp):
        age = (now.tz_convert("UTC") - stamp).total_seconds()
        if -30 <= age <= 120:
            return float(last)
    bid = pd.to_numeric(ticker.get("bid"), errors="coerce")
    ask = pd.to_numeric(ticker.get("ask"), errors="coerce")
    if pd.notna(bid) and pd.notna(ask) and 0 < float(bid) <= float(ask):
        return (float(bid) + float(ask)) / 2.0
    mark = pd.to_numeric(ticker.get("markPrice"), errors="coerce")
    return float(mark) if pd.notna(mark) and float(mark) > 0 else None


async def current_market_prices(session):
    """Fetch one batch of live Kraken Futures prices for all PF contracts."""
    try:
        data = await get_json(session, BASE + "/derivatives/api/v3/tickers")
    except Exception as exc:
        logging.warning("Live ticker snapshot unavailable: %s", exc)
        return {}
    prices = {}
    for ticker in data.get("tickers", []):
        symbol = str(ticker.get("symbol") or "").upper()
        if not symbol.startswith("PF_"):
            continue
        price = ticker_market_price(ticker)
        if price is not None:
            prices[symbol] = price
    return prices


async def candles(session, symbol, timeframe, count):
    data = await get_json(
        session, f"{BASE}/api/charts/v1/trade/{symbol}/{timeframe}", {"count": count}
    )
    rows = data.get("candles", [])
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    df = df.set_index("time").sort_index()
    for col in ("open", "high", "low", "close", "volume"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["close"])


async def telegram(session, message, reply_markup=None):
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:
        logging.warning("Telegram secrets are not configured; message not delivered.")
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": chat, "text": message}
    # Inline controls are attached to this message, so the latest bot message owns the buttons.
    payload["reply_markup"] = reply_markup or report_menu_keyboard()
    # Telegram can reset transient connections; never let a report outage stop Kraken scanning.
    for attempt in range(1, 4):
        try:
            async with session.post(url, json=payload, timeout=20) as response:
                response.raise_for_status()
                result = await response.json()
                if not result.get("ok"):
                    logging.warning("Telegram rejected message: %s", result)
                    return False
                return True
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            logging.warning("Telegram send attempt %d/3 failed: %s", attempt, exc)
            if attempt < 3:
                await asyncio.sleep(attempt)
    return False


def load_state():
    try:
        state = json.loads(STATE.read_text())
        if not isinstance(state, dict):
            return {}
    except (OSError, ValueError):
        return {}
    # Migrate historical delivered-signal identities to the original 1h setup
    # timestamp. This keeps deduplication intact even after the archive is cleared.
    stable_keys = set(state.get("sent_setup_keys", []))
    for item in state.get("saved_signals", []):
        if not isinstance(item, dict):
            continue
        stamp = item.get("setup_time") or item.get("rsi_cross")
        if item.get("symbol") and item.get("side") and stamp:
            stable_keys.add(f"{item['symbol']}:{item['side']}:{stamp}")
    state["sent_setup_keys"] = sorted(stable_keys)
    return state


def save_state(state):
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2))


def save_candidates(candidates, btc_context=None, market_window=None, reserve_candidates=None):
    valid = [item for item in candidates if isinstance(item, dict) and candidate_report_eligible(item)]
    reserve = [item for item in (reserve_candidates or []) if isinstance(item, dict) and candidate_report_eligible(item)]
    snapshot = {"updated_at_tehran": tehran_now(), "count": len(valid), "candidates": valid,
                "reserve_count": len(reserve), "reserve_candidates": reserve,
                "filter_diagnostics": getattr(save_candidates, "_diagnostics", {}),
                "trigger_filter_diagnostics": getattr(save_candidates, "_trigger_filter_diagnostics", {}),
                "btc_context": btc_context or {},
                "market_window": market_window or (btc_context or {}).get("market_window", {})}
    CANDIDATES_FILE.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2))


def load_candidates():
    try:
        data = json.loads(CANDIDATES_FILE.read_text())
        if isinstance(data, list):
            snapshot = {"updated_at_tehran": "نامشخص", "candidates": data}
        else:
            snapshot = data if isinstance(data, dict) else {"candidates": []}
        # Telegram reports must never expose stale/legacy rows whose RSI ordering
        # is missing or now conflicts with their BUY/SELL direction.
        snapshot["candidates"] = [
            item for item in snapshot.get("candidates", [])
            if isinstance(item, dict) and candidate_report_eligible(item)
        ]
        snapshot["count"] = len(snapshot["candidates"])
        snapshot["reserve_candidates"] = [
            item for item in snapshot.get("reserve_candidates", [])
            if isinstance(item, dict) and candidate_report_eligible(item)
        ]
        snapshot["reserve_count"] = len(snapshot["reserve_candidates"])
        return snapshot
    except (OSError, ValueError):
        return {"candidates": []}


def merge_persisted_state(local, remote):
    """Merge scanner state with listener updates without undoing a user archive clear."""
    merged = {**remote, **local}
    local_clear = local.get("saved_signals_cleared_at")
    remote_clear = remote.get("saved_signals_cleared_at")
    clear_at = max((x for x in (local_clear, remote_clear) if x), default=None)
    local_was_cleared = bool(remote_clear and (not local_clear or remote_clear > local_clear))

    if local_was_cleared:
        signals = list(remote.get("saved_signals", [])) + [
            item for item in local.get("saved_signals", [])
            if item.get("created_at_utc") and item["created_at_utc"] > remote_clear
        ]
    else:
        signals = list(remote.get("saved_signals", [])) + list(local.get("saved_signals", []))
        if clear_at:            signals = [
                item for item in signals
                if item.get("created_at_utc") and item["created_at_utc"] > clear_at
            ]
    unique = {}
    for item in signals:
        key = item.get("signal_key")
        if key:
            unique[key] = item
    merged["saved_signals"] = list(unique.values())
    merged["saved_signals_cleared_at"] = clear_at
    merged["sent_signal_keys"] = sorted(
        set(remote.get("sent_signal_keys", [])) | set(local.get("sent_signal_keys", []))
    )
    stable_keys = set(remote.get("sent_setup_keys", [])) | set(local.get("sent_setup_keys", []))
    for item in merged.get("saved_signals", []):
        if isinstance(item, dict):
            stamp = item.get("setup_time") or item.get("rsi_cross")
            if item.get("symbol") and item.get("side") and stamp:
                stable_keys.add(f"{item['symbol']}:{item['side']}:{stamp}")
    merged["sent_setup_keys"] = sorted(stable_keys)
    if remote.get("telegram_offset") is not None or local.get("telegram_offset") is not None:
        merged["telegram_offset"] = max(            int(remote.get("telegram_offset", 0) or 0),
            int(local.get("telegram_offset", 0) or 0),
        )
    return merged


async def publish_repo_json(session, path, value, message):
    """Persist live snapshots/state to main through the GitHub contents API."""
    token = os.getenv("GITHUB_TOKEN")
    repository = os.getenv("GITHUB_REPOSITORY")
    if not token or not repository:
        logging.warning("Cannot publish %s: GitHub token/repository is missing", path)
        return None
    url = f"https://api.github.com/repos/{repository}/contents/{path}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    for attempt in range(4):
        async with session.get(url, headers=headers, params={"ref": "main"},
                               timeout=aiohttp.ClientTimeout(total=30)) as response:
            if response.status == 404:
                current = None
            else:
                response.raise_for_status()
                current = await response.json()

        outgoing = value
        if path == "state.json" and current:
            try:
                remote_raw = base64.b64decode(current.get("content", "")).decode("utf-8")
                remote_state = json.loads(remote_raw) if remote_raw else {}
            except (ValueError, json.JSONDecodeError):
                remote_state = {}
            outgoing = merge_persisted_state(value, remote_state)

        encoded = base64.b64encode(
            json.dumps(outgoing, ensure_ascii=False, indent=2).encode("utf-8")
        ).decode("ascii")
        payload = {"message": message, "content": encoded, "branch": "main"}
        if current and current.get("sha"):
            payload["sha"] = current["sha"]
        async with session.put(url, headers=headers, json=payload,
                               timeout=aiohttp.ClientTimeout(total=30)) as response:
            if response.status in (409, 422):
                if attempt < 3:
                    await asyncio.sleep(1 + attempt)
                    continue
                raise RuntimeError(f"GitHub write conflict for {path}")
            response.raise_for_status()
            await response.json()
            return outgoing
    return None


def report_menu_keyboard(symbols=None):
    """NEXUS-style inline controls: each asset opens its saved details and chart on demand."""
    symbols = list(dict.fromkeys(str(s) for s in (symbols or []) if str(s).startswith("PF_")))
    rows = []
    for i in range(0, len(symbols), 2):
        rows.append([
            {"text": f"📈 ارز | {s.replace('PF_', '')}", "callback_data": f"asset|{s}"}
            for s in symbols[i:i+2]
        ])
    rows.append([
        {"text": "₿ آخرین وضعیت بیت‌کوین", "callback_data": "report|btc"},
        {"text": "🟡 آخرین وضعیت طلا XAUT", "callback_data": "report|xaut"},
    ])
    rows.append([
        {"text": "🏆 ده ارز برتر", "callback_data": "report|top10"},
        {"text": "🧪 گزارش فیلترهای اسکن", "callback_data": "report|filters"},
    ])
    rows.append([{"text": "🧺 ارزهای سبد (برتر + رزرو)", "callback_data": "report|basket"}])
    rows.append([{"text": "🗂 سیگنال‌های ذخیره‌شده", "callback_data": "report|signals"}])
    rows.append([{"text": "🧹 پاک کردن سیگنال‌های ذخیره‌شده", "callback_data": "report|clear"}])
    return {"inline_keyboard": rows}


def format_filter_report(snapshot):
    """Show hourly and sequential trigger filter counts for BUY and SELL."""
    diagnostics = snapshot.get("filter_diagnostics", {})
    lines = [
        "🧪 گزارش فیلترهای اسکن یک‌ساعته",
        f"آخرین چرخه: {snapshot.get('updated_at_tehran', 'نامشخص')} تهران",
        f"تعداد ارزهای دارای جهت LogReg: {sum(int(v.get('logreg_direction', 0)) for v in diagnostics.values() if isinstance(v, dict))}",
        "اعداد هر جهت مستقل هستند؛ هر مرحله تعداد عبور/رد/داده نامشخص را نشان می‌دهد.",
    ]
    for side, title in (("BUY", "🟢 BUY | شیب مثبت LogReg"), ("SELL", "🔴 SELL | شیب منفی LogReg")):
        x = diagnostics.get(side, {})
        lines.extend([
            "", f"{title}",
            f"ارزهای دارای این جهت: {x.get('logreg_direction', 0)}",
            f"RSI آخرین کندل همسو: {x.get('rsi_position_aligned', 0)} | مخالف: {x.get('rsi_position_opposed', 0)} | نامشخص: {x.get('rsi_position_unknown', 0)}",
            f"شرط دو موقعیت RSI در چهار کندل و وضعیت نهایی: قبول {x.get('rsi_cross_formed', 0)} | رد {x.get('rsi_cross_not_formed', 0)} | نامشخص {x.get('rsi_cross_unknown', 0)}",
            f"عبور از مرحله RSI: {x.get('rsi_passed', 0)}",
            f"مرحله دوم MACD (فقط روی قبول‌شده‌های RSI) — همسو: {x.get('macd_aligned', 0)} | مخالف: {x.get('macd_opposed', 0)} | نامشخص: {x.get('macd_unknown', 0)}",
            f"Technical Rating همسو: {x.get('technical_rating_aligned', 0)} | مخالف: {x.get('technical_rating_opposed', 0)} | نامشخص: {x.get('technical_rating_unknown', 0)}",
            f"عبور از تمام فیلترهای 1h: {x.get('all_oscillator_filters_pass', 0)}",
        ])
    trigger_diagnostics = snapshot.get("trigger_filter_diagnostics", {})
    lines.extend(["", "⏱ آمار ترتیبی تریگرها | ۱۵m سپس ۵m"])
    for side, title in (("BUY", "🟢 BUY"), ("SELL", "🔴 SELL")):
        x = trigger_diagnostics.get(side, {})
        lines.extend([
            "", title,
            f"ورودی سبد: {x.get('basket_input', 0)}",
            f"۱۵m | داده معتبر: {x.get('15m_data_pass', 0)} | رد داده: {x.get('15m_data_fail', 0)}",
            f"۱۵m | عبور هیستوگرام MACD: {x.get('15m_histogram_pass', 0)} | رد: {x.get('15m_histogram_fail', 0)}",
            f"۵m | ورودی پس از عبور ۱۵m: {x.get('5m_input', 0)} | بررسی‌نشده: {x.get('5m_not_reached', 0)}",
            f"۵m | داده معتبر: {x.get('5m_data_pass', 0)} | رد داده: {x.get('5m_data_fail', 0)}",
            f"۵m | عبور هیستوگرام MACD: {x.get('5m_histogram_pass', 0)} | رد: {x.get('5m_histogram_fail', 0)}",
        ])
    if not diagnostics and not trigger_diagnostics:
        lines.append("\n⚠️ هنوز گزارش تشخیصی معتبری در snapshot ذخیره نشده است.")
    return "\n".join(lines)


def technical_rating_dot(value):
    """Match NEXUS SMC: green bullish, red bearish, yellow neutral, white unavailable."""
    return {"BULLISH": "🟢", "BEARISH": "🔴", "NEUTRAL": "🟡"}.get(value, "⚪")


def _market_change_fields(frame):
    """Calculate latest 24h/1h changes and the strongest rolling 24h moves in the last 48h."""
    empty = {"change_24h_pct": None, "change_1h_pct": None,
             "max_24h_change_48h_pct": None, "min_24h_change_48h_pct": None}
    try:
        closes = pd.to_numeric(frame["close"], errors="coerce").dropna()
        if len(closes) < 2:
            return empty
        latest = float(closes.iloc[-1])
        previous_1h = float(closes.iloc[-2])
        previous_24h = float(closes.iloc[-25]) if len(closes) >= 25 else None
        hourly = ((latest / previous_1h) - 1.0) * 100.0 if previous_1h > 0 else None
        daily = ((latest / previous_24h) - 1.0) * 100.0 if previous_24h and previous_24h > 0 else None
        rolling_24h = []
        if len(closes) >= 72:
            values = closes.to_numpy(dtype=float)
            for index in range(len(values) - 48, len(values)):
                base, current = float(values[index - 24]), float(values[index])
                if np.isfinite(base) and np.isfinite(current) and base > 0:
                    change = (current / base - 1.0) * 100.0
                    if np.isfinite(change):
                        rolling_24h.append(change)
        positive = [value for value in rolling_24h if value > 0]
        negative = [value for value in rolling_24h if value < 0]
        return {
            "change_24h_pct": daily if daily is not None and np.isfinite(daily) else None,
            "change_1h_pct": hourly if hourly is not None and np.isfinite(hourly) else None,
            "max_24h_change_48h_pct": max(positive) if positive else None,
            "min_24h_change_48h_pct": min(negative) if negative else None,
        }
    except (KeyError, TypeError, ValueError, IndexError):
        return empty


def _priority_48h_move_for_side(side, changes):
    if not isinstance(changes, dict):
        return None
    key = "max_24h_change_48h_pct" if side == "BUY" else "min_24h_change_48h_pct" if side == "SELL" else None
    if key is None:
        return None
    try:
        value = float(changes.get(key))
    except (TypeError, ValueError):
        return None
    if not np.isfinite(value):
        return None
    return value if (side == "BUY" and value > 10.0) or (side == "SELL" and value < -10.0) else None


def _priority_48h_candidates(changes):
    """Return every qualifying direction, strongest absolute move first."""
    choices = [(side, _priority_48h_move_for_side(side, changes)) for side in ("BUY", "SELL")]
    choices = [(side, value) for side, value in choices if value is not None]
    return sorted(choices, key=lambda item: abs(item[1]), reverse=True)


def _priority_48h_side(changes):
    choices = [(side, _priority_48h_move_for_side(side, changes)) for side in ("BUY", "SELL")]
    choices = [(side, value) for side, value in choices if value is not None]
    return max(choices, key=lambda item: abs(item[1])) if choices else (None, None)


def is_priority_48h_candidate(item):
    if not isinstance(item, dict):
        return False
    return _priority_48h_move_for_side(
        item.get("side"),
        {"max_24h_change_48h_pct": item.get("priority_48h_change_pct") if item.get("side") == "BUY" else None,
         "min_24h_change_48h_pct": item.get("priority_48h_change_pct") if item.get("side") == "SELL" else None}
    ) is not None

def _market_change_text(item):
    def value(key):
        try:
            number = float(item.get(key))
            return f"{number:+.2f}%" if np.isfinite(number) else "ناموجود"
        except (TypeError, ValueError):
            return "ناموجود"
    return f"تغییر روزانه: {value('change_24h_pct')} | ساعتی: {value('change_1h_pct')}"


def format_basket_report(snapshot, now=None):
    """Display Top-10 and every still-valid displaced member of its 3h reserve."""
    main = [
        item for item in snapshot.get("candidates", [])
        if isinstance(item, dict) and candidate_report_eligible(item)
    ][:TOP_N]
    main_symbols = {x.get("symbol") for x in main}
    reserve = [
        item for item in snapshot.get("reserve_candidates", [])
        if isinstance(item, dict) and candidate_report_eligible(item)
        and item.get("symbol") not in main_symbols
    ]
    current = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if current.tzinfo is None:
        current = current.tz_localize("UTC")
    current = current.tz_convert("UTC")
    lines = [
        f"🧺 ارزهای سبد | آخرین به‌روزرسانی: {snapshot.get('updated_at_tehran', 'نامشخص')} تهران",
        f"تاپ‌تن: {len(main)} | رزرو معتبر: {len(reserve)} | مجموع: {len(main) + len(reserve)}",
        "رزرو فقط شامل اعضای قبلی تاپ‌تن است که هنوز شروط اولیه را دارند و از زمان اولین ورودشان کمتر از ۳ ساعت گذشته است.",
        "",
        "🏆 ده ارز برتر",
    ]
    for n, item in enumerate(main, 1):
        side = "🟢 BUY" if item.get("side") == "BUY" else "🔴 SELL"
        lines.append(
            f"{n}. {side} {item.get('symbol')} | 15m {trigger_mark(item.get('trigger_15m_pass', bool(item.get('trigger_15m'))))} "
            f"| 5m {trigger_mark(item.get('trigger_5m_pass', bool(item.get('trigger_5m'))))}"
        )
    lines.extend(["", "🛟 ارزهای رزرو"])
    for n, item in enumerate(reserve, 1):
        side = "🟢 BUY" if item.get("side") == "BUY" else "🔴 SELL"
        expiry = pd.to_datetime(item.get("reserve_expires_at"), utc=True, errors="coerce")
        remaining = "نامشخص"
        if pd.notna(expiry):
            seconds = max(0, int((expiry - current).total_seconds()))
            remaining = f"{seconds // 3600}ساعت و {(seconds % 3600) // 60}دقیقه"
        lines.append(
            f"{n}. {side} {item.get('symbol')} | مهلت باقی‌مانده: {remaining} | "
            f"15m {trigger_mark(item.get('trigger_15m_pass', bool(item.get('trigger_15m'))))} "
            f"| 5m {trigger_mark(item.get('trigger_5m_pass', bool(item.get('trigger_5m'))))}"
        )
    if not main and not reserve:
        lines.append("سبد در آخرین چرخه خالی است؛ هیچ ارزی برای تریگرگیری انتخاب نشده است.")
    return "\n".join(lines)


def format_candidate_report(snapshot, now=None):
    candidates = [
        item for item in snapshot.get("candidates", [])
        if isinstance(item, dict) and candidate_report_eligible(item)
    ]
    lines = [f"🏆 ده ارز برتر | آخرین به‌روزرسانی: {snapshot.get('updated_at_tehran', 'نامشخص')} تهران",
             f"تعداد واجد شرایط: {len(candidates)}",
             "راهنمای دایره‌ها: 🟢 صعودی | 🔴 نزولی | 🟡 خنثی | ⚪ داده ناموجود",
             format_btc_signal_context(snapshot.get("btc_context") or {}, now)]
    for n, x in enumerate(candidates, 1):
        side = "🟢 BUY" if x.get("side") == "BUY" else "🔴 SELL"
        fatigue = x.get("hourly_fatigue_score")
        fatigue_text = f"{fatigue}/100" if fatigue is not None else (
            f"نامشخص ({x.get('hourly_fatigue_reason') or 'علت ثبت نشده'})"
        )
        ratings = x.get("technical_ratings_all") or {}
        rating_text = " | ".join(
            f"{tf} {technical_rating_dot(ratings.get(tf))}"
            for tf in ("5m", "15m", "30m", "1h", "4h", "1d")
        )
        lines.append(
            f"{n}. {side} {x.get('symbol', '?')} | امتیاز میانگین: {_display_number(x.get('average_score'), 1)}/100\n"
            f"خستگی 1h: {fatigue_text}\n"
            f"Technical Rating: {rating_text}\n"
            f"تریگر 15m: {trigger_mark(x.get('trigger_15m_pass', bool(x.get('trigger_15m'))))} | "
            f"تریگر 5m: {trigger_mark(x.get('trigger_5m_pass', bool(x.get('trigger_5m'))))}"
        )
    if not candidates:
        lines.append("در آخرین چرخه ارز واجد شرایطی پیدا نشد.")
    return "\n".join(lines)


def elapsed_duration(timestamp, now=None):
    if not timestamp: return 'نامشخص'
    try:
        event = pd.Timestamp(timestamp)
        event = event.tz_localize('UTC') if event.tzinfo is None else event.tz_convert('UTC')
        current = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz='UTC')
        current = current.tz_localize('UTC') if current.tzinfo is None else current.tz_convert('UTC')
        seconds = max(0, int((current - event).total_seconds()))
    except (TypeError, ValueError, OverflowError): return 'نامشخص'
    hours, remainder = divmod(seconds, 3600)
    minutes = remainder // 60
    return f'{hours} ساعت و {minutes} دقیقه' if hours else f'{minutes} دقیقه'

def latest_rsi_cross_index(d):
    """Return the positional index of the latest adjacent, valid RSI/Signal cross."""
    if d is None or len(d) < 2 or not {'rsi', 'rsi_sig'}.issubset(d.columns):
        return None
    diff = (
        pd.to_numeric(d['rsi'], errors='coerce')
        - pd.to_numeric(d['rsi_sig'], errors='coerce')
    ).to_numpy(dtype=float)
    for i in range(len(diff) - 1, 0, -1):
        previous, current = diff[i - 1], diff[i]
        if not (np.isfinite(previous) and np.isfinite(current)):
            continue
        if previous == 0 or current == 0:
            continue
        if (previous < 0 < current) or (previous > 0 > current):
            return i
    return None


def latest_rsi_cross_time(d):
    index = latest_rsi_cross_index(d)
    return d.index[index].isoformat() if index is not None else None


def build_btc_signal_context(d, technical_rating=None):
    result = {
        'btc_rsi_direction': 'نامشخص',
        'btc_rsi_relation': 'نامشخص',
        'btc_rsi_value': None,
        'btc_rsi_signal': None,
        'btc_rsi_cross_time': None,
        'btc_rsi_cross_axis_position': 'نامشخص',
        'btc_rsi_cross_price': None,
        'btc_rsi_cross_lr_mid': None,
        'btc_lr_mid': None,
        'btc_lr_slope_pct': None,
        'btc_lr_slope_direction': 'نامشخص',
        'btc_last_close': None,
        'btc_last_close_lr_mid': None,
        'btc_last_close_axis_position': 'نامشخص',
        'btc_macd_value': None,
        'btc_macd_signal': None,
        'btc_macd_relation': 'نامشخص',
        'btc_macd_hist': None,
        'btc_macd_hist_slope': None,
        'btc_macd_zero_position': 'نامشخص',
        'btc_technical_ratings_all': (technical_rating or {}).get('ratings', {}) or {},
    }
    if d is None or d.empty:
        return result
    try:
        latest = d.iloc[-1]
        rsi, signal = float(latest['rsi']), float(latest['rsi_sig'])
        if np.isfinite(rsi) and np.isfinite(signal):
            result['btc_rsi_value'] = rsi
            result['btc_rsi_signal'] = signal
            result['btc_rsi_relation'] = (
                'RSI بالاتر از Signal' if rsi > signal
                else 'RSI پایین‌تر از Signal' if rsi < signal
                else 'RSI برابر Signal'
            )
            if rsi != signal:
                result['btc_rsi_direction'] = 'صعودی' if rsi > signal else 'نزولی'
    except (KeyError, TypeError, ValueError):
        pass
    try:
        mid, slope = float(latest['lr_mid']), float(latest['lr_slope_pct'])
        if np.isfinite(mid):
            result['btc_lr_mid'] = mid
        if np.isfinite(slope):
            result['btc_lr_slope_pct'] = slope
            result['btc_lr_slope_direction'] = (
                'مثبت و رو به بالا' if slope > 0
                else 'منفی و رو به پایین' if slope < 0
                else 'تقریباً افقی'
            )
    except (KeyError, TypeError, ValueError):
        pass
    # Latest closed 1h candle position versus the current LogReg midline.
    try:
        last_close, last_mid = float(latest['close']), float(latest['lr_mid'])
        if np.isfinite(last_close) and np.isfinite(last_mid):
            result['btc_last_close'] = last_close
            result['btc_last_close_lr_mid'] = last_mid
            result['btc_last_close_axis_position'] = (
                'بالاتر از خط میانی' if last_close > last_mid
                else 'پایین‌تر از خط میانی' if last_close < last_mid
                else 'روی خط میانی'
            )
    except (KeyError, TypeError, ValueError):
        pass
    try:
        macd_value, macd_signal = float(latest['macd']), float(latest['macd_sig'])
        hist = float(latest['macd_hist'])
        previous_hist = float(d['macd_hist'].iloc[-2]) if len(d) >= 2 else float('nan')
        if all(np.isfinite(v) for v in (macd_value, macd_signal, hist)):
            result.update({
                'btc_macd_value': macd_value,
                'btc_macd_signal': macd_signal,
                'btc_macd_relation': (
                    'MACD بالاتر از Signal' if macd_value > macd_signal
                    else 'MACD پایین‌تر از Signal' if macd_value < macd_signal
                    else 'MACD برابر Signal'
                ),
                'btc_macd_hist': hist,
                'btc_macd_zero_position': (
                    'مثبت' if hist > 0 else 'منفی' if hist < 0 else 'صفر'
                ),
            })
            if np.isfinite(previous_hist):
                result['btc_macd_hist_slope'] = hist - previous_hist
    except (KeyError, TypeError, ValueError):
        pass
    cross_index = latest_rsi_cross_index(d)
    if cross_index is not None:
        result['btc_rsi_cross_time'] = d.index[cross_index].isoformat()
        try:
            cross = d.iloc[cross_index]
            price, mid = float(cross['close']), float(cross['lr_mid'])
            if np.isfinite(price) and np.isfinite(mid):
                result['btc_rsi_cross_price'] = price
                result['btc_rsi_cross_lr_mid'] = mid
                result['btc_rsi_cross_axis_position'] = (
                    'بالای محور میانی' if price > mid
                    else 'زیر محور میانی' if price < mid
                    else 'روی محور میانی'
                )
        except (KeyError, TypeError, ValueError):
            pass
    return result


def format_btc_signal_context(btc, now=None):
    btc = btc or {}
    slope = btc.get('btc_lr_slope_pct')
    slope_text = (
        f"{float(slope):+.5f}% ({btc.get('btc_lr_slope_direction', 'نامشخص')})"
        if isinstance(slope, (int, float)) and np.isfinite(float(slope))
        else "ناموجود"
    )
    cross_position = btc.get('btc_rsi_cross_axis_position', 'نامشخص')
    cross_price = _display_number(btc.get('btc_rsi_cross_price'), 8)
    cross_mid = _display_number(btc.get('btc_rsi_cross_lr_mid'), 8)
    return (
        "━━ وضعیت بیت‌کوین | 1h ━━\n"
        f"آخرین تقاطع RSI: {elapsed_duration(btc.get('btc_rsi_cross_time'), now)} قبل"
        f" | محل تقاطع: {cross_position} (قیمت {cross_price} / محور {cross_mid})\n"
        f"وضعیت فعلی دو خط RSI: RSI {_display_number(btc.get('btc_rsi_value'), 2)} در برابر Signal {_display_number(btc.get('btc_rsi_signal'), 2)}؛ {btc.get('btc_rsi_relation', btc.get('btc_rsi_direction', 'نامشخص'))}\n"
        f"موقعیت آخرین کندل بسته‌شده 1h: قیمت {_display_number(btc.get('btc_last_close'), 8)} در برابر خط میانی LogReg {_display_number(btc.get('btc_last_close_lr_mid'), 8)}؛ {btc.get('btc_last_close_axis_position', 'نامشخص')}\n"
        f"شیب محور میانی LogReg: {slope_text}\n"
        f"━━ MACD بیت‌کوین | 1h ━━\n"
        f"MACD: {_display_number(btc.get('btc_macd_value'), 8)} | Signal: {_display_number(btc.get('btc_macd_signal'), 8)}؛ {btc.get('btc_macd_relation', 'نامشخص')}\n"
        f"هیستوگرام: {_display_number(btc.get('btc_macd_hist'), 8)} ({btc.get('btc_macd_zero_position', 'نامشخص')})"
        + (
            f" | تغییر نسبت به کندل قبل: {float(btc['btc_macd_hist_slope']):+.8g}"
            if isinstance(btc.get('btc_macd_hist_slope'), (int, float))
            and np.isfinite(float(btc['btc_macd_hist_slope'])) else ""
        )
    )

async def send_btc_status(session, state=None):
    """Send a fresh BTC 1h context report followed by the standard BTC chart."""
    btc_frame = await candles(session, "PF_XBTUSD", "1h", LOOKBACK + 35)
    btc_closed = closed_candles(btc_frame, 3600)
    btc_data = (
        indicators(btc_closed)
        if btc_closed is not None and len(btc_closed) >= LOOKBACK else None
    )
    try:
        btc_ratings = await fetch_local_technical_ratings(session, ["PF_XBTUSD"], candles, closed_candles, asyncio.Semaphore(6))
    except Exception as exc:
        logging.warning("BTC Technical Rating unavailable for manual status: %s", exc)
        btc_ratings = {}
    context = build_btc_signal_context(
        btc_data, btc_ratings.get("PF_XBTUSD", {})
    )
    message = (
        "₿ آخرین وضعیت بیت‌کوین | PF_XBTUSD\n"
        + format_btc_signal_context(context)
        + "\nTechnical Rating بیت‌کوین (5m، 15m، 30m، 1h، 4h، 1d): "
        + " ".join(
            technical_rating_dot((context.get("btc_technical_ratings_all") or {}).get(tf))
            for tf in ("5m", "15m", "30m", "1h", "4h", "1d")
        )
    )
    delivered = await telegram(
        session, message,
        report_menu_keyboard([
            item.get("symbol") for item in load_candidates().get("candidates", [])
            if item.get("symbol")
        ]),
    )
    if not delivered:
        raise RuntimeError("ارسال گزارش وضعیت بیت‌کوین در تلگرام ناموفق بود.")
    await send_chart(session, "PF_XBTUSD", state)
    return context



def build_xaut_signal_context(d, technical_rating=None):
    """Reuse the established RSI/LogReg/MACD context calculations for XAUT."""
    btc_context = build_btc_signal_context(d, technical_rating)
    return {
        key.replace("btc_", "xaut_"): value
        for key, value in btc_context.items()
        if key != "market_window"
    }


def format_xaut_signal_context(xaut):
    """Format the same 1h context fields as BTC, with XAUT labels."""
    btc_compatible = {
        key.replace("xaut_", "btc_"): value
        for key, value in (xaut or {}).items()
    }
    return (
        format_btc_signal_context(btc_compatible)
        .replace("وضعیت بیت‌کوین", "وضعیت طلا XAUT")
        .replace("MACD بیت‌کوین", "MACD طلا XAUT")
    )


async def send_xaut_status(session, state=None):
    """Send a fresh XAUT 1h status report followed by its standard chart."""
    symbol = "PF_XAUTUSD"
    xaut_frame = await candles(session, symbol, "1h", LOOKBACK + 35)
    xaut_closed = closed_candles(xaut_frame, 3600)
    xaut_data = (
        indicators(xaut_closed)
        if xaut_closed is not None and len(xaut_closed) >= LOOKBACK else None
    )
    try:
        xaut_ratings = await fetch_local_technical_ratings(
            session, [symbol], candles, closed_candles, asyncio.Semaphore(6)
        )
    except Exception as exc:
        logging.warning("XAUT Technical Rating unavailable for manual status: %s", exc)
        xaut_ratings = {}

    context = build_xaut_signal_context(
        xaut_data, xaut_ratings.get(symbol, {})
    )
    changes = _market_change_fields(xaut_closed) if xaut_closed is not None else {
        "change_24h_pct": None, "change_1h_pct": None
    }
    last_price = (
        float(xaut_closed["close"].iloc[-1])
        if xaut_closed is not None and len(xaut_closed) else None
    )

    def change_text(value):
        try:
            number = float(value)
            return f"{number:+.2f}%" if np.isfinite(number) else "ناموجود"
        except (TypeError, ValueError):
            return "ناموجود"

    message = (
        "🟡 آخرین وضعیت طلا XAUT | PF_XAUTUSD\n"
        f"قیمت آخرین کندل بسته‌شده 1h: {_display_number(last_price, 8)}\n"
        f"تغییر 1h: {change_text(changes.get('change_1h_pct'))} | "
        f"تغییر 24h: {change_text(changes.get('change_24h_pct'))}\n"
        + format_xaut_signal_context(context)
        + "\nTechnical Rating طلا XAUT (5m، 15m، 30m، 1h، 4h، 1d): "
        + " ".join(
            technical_rating_dot((context.get("xaut_technical_ratings_all") or {}).get(tf))
            for tf in ("5m", "15m", "30m", "1h", "4h", "1d")
        )
    )
    delivered = await telegram(
        session, message,
        report_menu_keyboard([
            item.get("symbol") for item in load_candidates().get("candidates", [])
            if item.get("symbol")
        ]),
    )
    if not delivered:
        raise RuntimeError("ارسال گزارش وضعیت طلا XAUT در تلگرام ناموفق بود.")
    await send_chart(session, symbol, state)
    return context


def format_signal_message(entry, btc_context=None, now=None):
    btc = btc_context or {}
    side = entry.get("side")
    side_label = "BUY" if side == "BUY" else "SELL"
    ratings = entry.get("technical_ratings_all") or {}
    rating_text = " ".join(technical_rating_dot(ratings.get(tf)) for tf in ("5m", "15m", "30m", "1h", "4h", "1d"))
    btc_ratings = btc.get("btc_technical_ratings_all") or {}
    btc_rating_text = " ".join(technical_rating_dot(btc_ratings.get(tf)) for tf in ("5m", "15m", "30m", "1h", "4h", "1d"))

    # Display-only marker for signals aligned with BTC's latest CLOSED 1h LogReg midline slope.
    try:
        btc_slope = float(btc.get("btc_lr_slope_pct"))
    except (TypeError, ValueError, OverflowError):
        btc_slope = float("nan")
    aligned_marker = (
        "🟢🟢 " if side == "BUY" and np.isfinite(btc_slope) and btc_slope > 0
        else "🔴🔴 " if side == "SELL" and np.isfinite(btc_slope) and btc_slope < 0
        else ""
    )
    asset_symbol = f"{aligned_marker}{entry.get('symbol', '?')}"

    def setup_number(value):
        rendered = _display_number(value, 8)
        return rendered.rstrip("0").rstrip(".") if "." in rendered else rendered

    price_text = setup_number(entry.get("price")) if entry.get("price") is not None else "قیمت ورود ناموجود است"
    stop_text = setup_number(entry.get("stop_loss")) if entry.get("stop_loss") is not None else entry.get("stop_status", "حد ضرر نامعتبر است")
    if entry.get("tp_24h") is not None and entry.get("tp_change_pct") is not None:
        try:
            change_pct = float(entry["tp_change_pct"])
            tp_text = f"{setup_number(entry['tp_24h'])} ({change_pct:+.2f}%)" if np.isfinite(change_pct) else entry.get("tp_status", "حد سود نامعتبر است")
        except (TypeError, ValueError, OverflowError):
            tp_text = entry.get("tp_status", "حد سود نامعتبر است")
    else:
        tp_text = entry.get("tp_status", "حد سود نامعتبر است")

    return (
        f"📣 سیگنال خودکار\n"
        f"{rating_text} | {asset_symbol} | {_market_change_text(entry)} | ستاپ {side_label}\n"
        f"📌 ستاپ معاملاتی {side_label}\n"
        f"قیمت ورود: {price_text}\n"
        f"حد ضرر: {stop_text}\n"
        f"حد سود: {tp_text}\n"
        f"موقعیت RSI 1h: RSI {_display_number(entry.get('rsi_value'), 2)} در برابر Signal {_display_number(entry.get('rsi_signal'), 2)}؛ {rsi_position_description(entry)}\n"
        f"تقاطع RSI 1h: قیمت کندل تقاطع {_display_number(entry.get('rsi_cross_price'), 8)} | محور همان کندل {_display_number(entry.get('rsi_cross_lr_mid'), 8)} | {entry.get('rsi_cross_axis_position', 'نامشخص')}\n"
        f"تقاطع MACD 1h: {elapsed_duration(entry.get('macd_cross'), now)} قبل؛ محل تقاطع {entry.get('macd_cross_zero_position', 'نامشخص')} (MACD {_display_number(entry.get('macd_cross_value'), 6)} / Signal {_display_number(entry.get('macd_cross_signal'), 6)})\n"
        f"موقعیت MACD 1h: شیب هیستوگرام {_display_number(entry.get('macd_hist_slope'), 6)}؛ {macd_position_description(entry)}\n"
        f"خستگی جهت‌دار 1h: {entry.get('hourly_fatigue_score', 'ناموجود')}/100 | وضعیت: {entry.get('hourly_fatigue_status', 'نامشخص')} | گروه شواهد: {entry.get('hourly_fatigue_evidence_groups', 'ناموجود')}\n"
        f"زمان تهران: {tehran_now()}\n"
        f"مدت گذشته از تریگر 15m: {elapsed_duration(entry.get('trigger_15m'), now)}\n"
        f"مدت گذشته از تریگر 5m: {elapsed_duration(entry.get('trigger_5m'), now)}\n"
        f"مدت گذشته از تقاطع RSI یک‌ساعته ارز: {elapsed_duration(entry.get('rsi_cross'), now)}\n"
        f"{format_btc_signal_context(btc, now)}\nشش دایره Technical Rating بیت‌کوین (5m، 15m، 30m، 1h، 4h، 1d): {btc_rating_text}"
    )
def signal_already_sent(state, symbol, key, side=None, setup_time=None):
    """Deduplicate by the original RSI-cross setup, not the changing scan candle."""
    if state.get(symbol) == key or key in state.get("sent_signal_keys", []):
        return True
    if setup_time and side:
        stable_key = f"{symbol}:{side}:{setup_time}"
        if stable_key in state.get("sent_setup_keys", []):
            return True
        if any(
            isinstance(item, dict)
            and item.get("symbol") == symbol
            and item.get("side") == side
            and (item.get("setup_time") or item.get("rsi_cross")) == setup_time
            for item in state.get("saved_signals", [])
        ):
            return True
    return any(
        isinstance(item, dict) and item.get("signal_key") == key
        for item in state.get("saved_signals", [])
    )


def archive_signal(state, entry, key, btc_context=None):
    """Store an immutable copy of the exact trade plan and BTC context delivered."""
    history = state.setdefault("saved_signals", [])
    setup_time = entry.get("setup_time") or entry.get("rsi_cross")
    stable_key = (
        f"{entry.get('symbol')}:{entry.get('side')}:{setup_time}"
        if entry.get("symbol") and entry.get("side") and setup_time else None
    )
    if any(x.get("signal_key") == key for x in history):
        return False
    if stable_key and stable_key in state.setdefault("sent_setup_keys", []):
        return False
    saved = dict(entry)
    saved["btc_context"] = dict(btc_context or {})
    saved["created_at_tehran"] = tehran_now()
    saved["created_at_utc"] = datetime.now(timezone.utc).isoformat()
    saved["signal_key"] = key
    history.append(saved)
    keys = state.setdefault("sent_signal_keys", [])
    if key not in keys:
        keys.append(key)
    if stable_key:
        stable_keys = state.setdefault("sent_setup_keys", [])
        if stable_key not in stable_keys:
            stable_keys.append(stable_key)
    return True


def _saved_checkpoint_price(signal, hours):
    """Read an archived price checkpoint without deriving or fabricating missing data."""
    checks = signal.get("price_checks") or signal.get("checkpoints") or {}
    if isinstance(checks, dict):
        for key in (f"{hours}h", str(hours), f"{hours}_hour"):
            value = checks.get(key)
            if isinstance(value, dict):
                value = value.get("price")
            if value is not None:
                return value
    for key in (
        f"price_{hours}h", f"price_after_{hours}h",
        f"price_at_{hours}h", f"price_{hours}_hours",
    ):
        if signal.get(key) is not None:
            return signal[key]
    return None


def _saved_first_touch(signal):
    value = (
        signal.get("first_touch")
        or signal.get("first_touch_result")
        or signal.get("first_hit")
        or signal.get("first_result")
    )
    if isinstance(value, dict):
        value = value.get("type") or value.get("result") or value.get("status")
    normalized = str(value or "").strip().upper()
    if normalized in ("SL", "STOP", "STOP_LOSS", "STOPLOSS", "LOSS") or "🟥 SL" in normalized or normalized.startswith("SL "):
        return "🟥 SL (حد ضرر زودتر لمس شد)"
    if normalized in ("TP", "TAKE_PROFIT", "TAKEPROFIT", "PROFIT", "TARGET") or "🟩 TP" in normalized or normalized.startswith("TP "):
        return "🟩 TP (حد سود زودتر لمس شد)"
    return "⏳ هنوز هیچ‌کدام لمس نشده"


def _saved_signal_marker(signal):
    direction = "🟢🟢" if signal.get("side") == "BUY" else "🔴🔴"
    if any(signal.get(key) is True for key in (
        "daily_top10", "is_daily_top10", "daily_top10_member",
    )):
        direction += "🟣"
    return direction


def _saved_touch_status_lines(signal):
    """Show both pending exits, then only the first exit actually touched."""
    sl_time = signal.get("stop_loss_touched_at_tehran")
    tp_time = signal.get("take_profit_touched_at_tehran")
    legacy = _saved_first_touch(signal)
    touched = None
    if sl_time and tp_time:
        if str(sl_time) < str(tp_time):
            touched = "SL"
        elif str(tp_time) < str(sl_time):
            touched = "TP"
        elif "TP" in legacy:
            touched = "TP"
        else:
            # The tracker checks SL before TP when both levels are crossed in one poll.
            touched = "SL"
    elif sl_time:
        touched = "SL"
    elif tp_time:
        touched = "TP"
    elif "SL" in legacy:
        touched = "SL"
    elif "TP" in legacy:
        touched = "TP"

    if touched == "SL":
        stamp = sl_time or signal.get("first_touch_at_tehran") or "زمان نامشخص"
        return [f"🟥 حد ضرر: لمس شد ({stamp})"]
    if touched == "TP":
        stamp = tp_time or signal.get("first_touch_at_tehran") or "زمان نامشخص"
        return [f"🟩 حد سود: لمس شد ({stamp})"]
    return ["🟥 حد ضرر: لمس نشده", "🟩 حد سود: لمس نشده"]


def format_saved_signal(x, n=None, btc_fallback=None):
    """NEXUS-style compact archived-signal line; keep missing checkpoints as dashes."""
    checkpoints = []
    for hours, label in ((1, "۱ساعت"), (6, "۶ساعت"), (12, "۱۲ساعت"), (24, "۲۴ساعت")):
        value = _saved_checkpoint_price(x, hours)
        price = "—" if value is None else _display_number(value, 8).rstrip("0").rstrip(".")
        checkpoints.append(f"{label}: {price}")
    summary = (
        f"{_saved_signal_marker(x)} {x.get('symbol', '?')} | "
        f"صدور: {_display_number(x.get('price'), 8).rstrip('0').rstrip('.')} | "
        f"SL: {_display_number(x.get('stop_loss'), 8).rstrip('0').rstrip('.')} | "
        f"TP: {_display_number(x.get('tp_24h'), 10).rstrip('0').rstrip('.')} | "
        + " | ".join(checkpoints)
    )
    return summary + "\n" + "\n".join(_saved_touch_status_lines(x))


def format_latest_saved_signal(signal):
    return (
        f"آخرین سیگنال ذخیره‌شده:\n"
        f"{_saved_signal_marker(signal)} {signal.get('symbol', '?')} | "
        f"SL: {_display_number(signal.get('stop_loss'), 8).rstrip('0').rstrip('.')} | "
        f"TP: {_display_number(signal.get('tp_24h'), 10).rstrip('0').rstrip('.')} | "
        f"نتیجه اولین برخورد: "
        f"{'🟩 TP' if '🟩 TP' in _saved_first_touch(signal) else '🟥 SL' if '🟥 SL' in _saved_first_touch(signal) else '⏳ باز'}"
    )


async def send_saved_signals(session, state):
    saved = state.get("saved_signals", [])
    snapshot = load_candidates()
    current = snapshot.get("candidates", [])
    current_symbols = [x.get("symbol") for x in current if x.get("symbol")]
    if not saved:
        delivered = await telegram(
            session, "🗂 هنوز سیگنالی ذخیره نشده است.",
            report_menu_keyboard(current_symbols),
        )
        if not delivered:
            raise RuntimeError("Saved-signal empty report was not delivered")
        return
    for start in range(0, len(saved), 12):
        batch = saved[start:start+12]
        batch_symbols = [
            item.get("symbol") for item in batch
            if isinstance(item, dict) and item.get("symbol")
        ]
        keyboard = report_menu_keyboard(list(dict.fromkeys(current_symbols + batch_symbols)))
        lines = [format_saved_signal(item) for item in batch]
        if start + len(batch) >= len(saved):
            lines.extend(["", format_latest_saved_signal(saved[-1])])
        delivered = await telegram(
            session, "\n".join(lines), keyboard,
        )
        if not delivered:
            raise RuntimeError(f"Saved-signal report batch {start//12 + 1} was not delivered")


def format_candidate_detail(candidate, snapshot):
    side = "BUY" if candidate.get("side") == "BUY" else "SELL"
    aligned = btc_alignment_marker(candidate.get("side"), snapshot.get("btc_context") or {}, candidate)
    low, high = candidate.get("zone_low"), candidate.get("zone_high")
    zone = f"{float(low):.8g} تا {float(high):.8g}" if low is not None and high is not None else "باکس حمایت/مقاومت در دسترس نیست"
    live_price = f"{float(candidate['last_price']):.8g}" if candidate.get("last_price") is not None else "در دسترس نیست"
    ratings = candidate.get("technical_ratings_all") or {}
    rating_text = " ".join(
        f"{tf} {technical_rating_dot(ratings.get(tf))}"
        for tf in ("5m", "15m", "30m", "1h", "4h", "1d")
    )
    return (
        f"📊 جزئیات {candidate.get('symbol', '?')} | {side}\n"
        f"Technical Rating: {rating_text}\n"
        f"رتبه در فهرست: {candidate.get('rank', '?')} از {snapshot.get('count', len(snapshot.get('candidates', [])))}\n"
        f"امتیاز میانگین رتبه‌بندی: {float(candidate.get('average_score', 0)):.1f}/100\n"
        f"امتیاز نزدیکی به {'کف' if candidate.get('side') == 'BUY' else 'سقف'} ۲۴ساعت: {float(candidate.get('proximity_score', 0)):.1f}/100 | فاصله: {float(candidate.get('distance_from_24h_extreme_pct', candidate.get('distance_from_day_low_pct', 0))):.3f}%\n"
        f"امتیاز شیب LogReg: {float(candidate.get('slope_score', 0)):.1f}/100 | قدرت شیب جهت‌دار: {float(candidate.get('rank_score', 0)):.5f}% (شیب علامت‌دار: {float(candidate.get('logreg_slope_pct', 0)):.5f}%)\n"
        f"کف/سقف قیمت ۲۴ساعت: {float(candidate.get('day_low_24h', 0)):.8g} / {float(candidate.get('day_high_24h', 0)):.8g}\n"
        f"قیمت آخرین کندل بسته‌شده: {float(candidate.get('price', 0)):.8g}\n"
        f"قیمت زنده بازار: {live_price}\n"
        f"محور میانی LogReg: {float(candidate.get('lr_mid', 0)):.8g}\n"
        f"موقعیت RSI 1h: RSI {_display_number(candidate.get('rsi_value'), 2)} در برابر Signal {_display_number(candidate.get('rsi_signal'), 2)}؛ {rsi_position_description(candidate)}\n"
        f"تقاطع RSI: {candidate.get('rsi_cross', '?')} | قیمت تقاطع: {_display_number(candidate.get('rsi_cross_price'), 8)} | محور میانی همان لحظه: {_display_number(candidate.get('rsi_cross_lr_mid'), 8)} ({candidate.get('rsi_cross_axis_position', 'نامشخص')})\n"
        f"RSI/Signal لحظه تقاطع: {_display_number(candidate.get('rsi_cross_rsi'), 2)} / {_display_number(candidate.get('rsi_cross_signal'), 2)}\n"
        f"تقاطع MACD 1h: {elapsed_duration(candidate.get('macd_cross'))} قبل؛ محل تقاطع {candidate.get('macd_cross_zero_position', 'نامشخص')} (MACD {_display_number(candidate.get('macd_cross_value'), 6)} / Signal {_display_number(candidate.get('macd_cross_signal'), 6)})\n"
        f"موقعیت MACD 1h: شیب هیستوگرام {_display_number(candidate.get('macd_hist_slope'), 6)}؛ {macd_position_description(candidate)}\n"
        f"باکس حمایت/مقاومت ۱۰ کندل 1h: {zone}\n"
        f"نمایش باکس تا: {candidate.get('zone_valid_until', 'نامشخص')} | اعتبار ورود تا: {candidate.get('signal_valid_until', 'نامشخص')}\n"
        f"{format_btc_signal_context(snapshot.get('btc_context') or {})}\n"
        f"آخرین ذخیره فهرست: {snapshot.get('updated_at_tehran', 'نامشخص')} تهران"
    )


async def handle_asset_callback(session, state, symbol):
    """NEXUS-style lazy detail action: read the saved top-10 row, then send its chart."""
    if not symbol.startswith("PF_") or len(symbol) > 32:
        await telegram(session, "⚠️ شناسه ارز معتبر نیست.")
        return
    snapshot = load_candidates()
    candidates = snapshot.get("candidates", [])
    candidate = next((item for item in candidates
                      if item.get("symbol") == symbol and candidate_report_eligible(item)), None)
    if candidate is not None:
        await telegram(session, format_candidate_detail(candidate, snapshot), report_menu_keyboard([symbol]))
    else:
        archived = next((
            item for item in state.get("saved_signals", [])
            if isinstance(item, dict) and item.get("symbol") == symbol
        ), None)
        if archived is None:
            await telegram(session, f"ℹ️ {symbol} از فهرست فعلی خارج شده است؛ تصویر بر اساس داده‌های جاری بازار ارسال می‌شود.")
        else:
            await telegram(session, format_saved_signal(archived, 1, snapshot.get("btc_context") or {}), report_menu_keyboard([symbol]))
    try:
        await send_chart(session, symbol, state)
    except Exception as exc:
        await telegram(session, f"⚠️ ساخت تصویر {symbol} ناموفق بود: {type(exc).__name__}: {str(exc)[:250]}")


async def handle_report_callback(session, state, action):
    if action == "basket":
        snap = load_candidates()
        basket = build_signal_basket(snap.get("candidates", []), snap.get("reserve_candidates", []))
        symbols = [x.get("symbol") for x in basket]
        await telegram(session, format_basket_report(snap), report_menu_keyboard(symbols))
    elif action == "top10":
        snap = load_candidates()
        symbols = [x.get("symbol") for x in snap.get("candidates", []) if x.get("symbol")]
        await telegram(session, format_candidate_report(snap), report_menu_keyboard(symbols))
    elif action == "filters":
        snap = load_candidates()
        symbols = [x.get("symbol") for x in snap.get("candidates", []) if x.get("symbol")]
        await telegram(session, format_filter_report(snap), report_menu_keyboard(symbols))
    elif action == "signals":
        await send_saved_signals(session, state)
    elif action == "clear":
        keyboard = {"inline_keyboard": [
            [{"text": "بله، پاک شود", "callback_data": "report|clear_yes"},
             {"text": "انصراف", "callback_data": "report|clear_no"}],
            [{"text": "🏆 ده ارز برتر", "callback_data": "report|top10"},
             {"text": "🗂 سیگنال‌های ذخیره‌شده", "callback_data": "report|signals"}],
            [{"text": "🧹 پاک کردن سیگنال‌های ذخیره‌شده", "callback_data": "report|clear"}],
        ]}
        await telegram(session, "⚠️ آیا تمام سوابق سیگنال‌های ذخیره‌شده پاک شوند؟ فهرست ده ارز و ستاپ‌های فعال حفظ می‌شوند.", keyboard)
    elif action == "clear_yes":
        removed = len(state.get("saved_signals", []))
        state["saved_signals"] = []
        await telegram(session, f"✅ سوابق {removed} سیگنال پاک شد. فهرست ده ارز و ستاپ‌های فعال حفظ شدند.", report_menu_keyboard())
    elif action == "clear_no":
        await telegram(session, "عملیات پاک کردن لغو شد.", report_menu_keyboard())


async def scan_hourly_symbol(session, sem, symbol, state, market_prices=None, technical_ratings=None):
    async with sem:
        try:
            frame = await candles(session, symbol, "1h", LOOKBACK + 35)
            if frame is None:
                return None
            closed = closed_candles(frame, 3600)
            if closed is None or len(closed) < LOOKBACK:
                return None
            d = indicators(closed)
            if d.empty or not np.isfinite(pd.to_numeric(pd.Series([d.lr_slope_pct.iloc[-1]]), errors="coerce").iloc[0]):
                return None
            rating = (technical_ratings or {}).get(symbol, {})
            state.setdefault("filter_diagnostics", {})[symbol] = hourly_filter_diagnostic(d, rating)
            # Keep the 1h close for signal math; use the live ticker only for zone eligibility.
            current_price = (
                (market_prices or {}).get(symbol)
                if market_prices is not None else float(closed.close.iloc[-1])
            )
            current_slope = float(d.lr_slope_pct.iloc[-1])
            # One-time migration of older SMC/pivot boxes to the fixed 10x1h candle box.
            prior = state.setdefault("active_setups", {}).get(symbol)
            if prior and not str(prior.get("zone_source", "")).startswith("last_10x1h_"):
                refreshed_zone = build_price_zone(closed, prior.get("side"), float(d.lr_mid.iloc[-1]))
                if refreshed_zone:
                    prior.update(refreshed_zone)
                    prior["box_created_at"] = refreshed_zone["zone_created_at"]
            detected = detect_hourly(closed, d)
            setup = update_active_setups(
                state, detected, symbol, current_price, current_slope,
                require_rsi=False, require_macd=False,
            )
            if not setup or not setup.get("eligible"):
                return None
            # Keep the RSI-cross setup for three hours even before a box touch.
            # After that, require the live box touch and the hourly box-reentry
            # guard here. As in Finder, 15m/5m triggers are checked downstream
            # only after the candidate enters the Top-10/reserve trigger pool.
            cross_age = setup_timestamp_age_hours(setup.get("setup_time"))
            if cross_age >= 3.0:
                if not setup.get("in_zone"):
                    return None
                # On the later return to the fixed 1h box, re-check the same
                # two-closed-bar histogram-tip slope and current RSI line order.
                # This is separate from, and does not alter, the 15m/5m triggers.
                if not hourly_box_reentry_matches_side(setup, d):
                    return None
            # Technical Rating is report-only: retain its value and diagnostic
            # classification, but never use it to include/exclude a candidate.
            rating_1h = rating.get("ratings", {}).get("1h")
            setup["technical_rating_1h"] = rating_1h
            setup["technical_ratings_all"] = dict(rating.get("ratings", {}))
            setup["technical_rating_source"] = rating.get("source", "Kraken OHLCV local 26-vote")
            setup["technical_rating_status"] = rating.get("status", "unavailable")
            # Backfill cross-candle values for setups created before those report
            # fields existed; recover only from the exact stored closed-candle timestamp.
            if setup.get("rsi_cross") and not setup.get("rsi_cross_price"):
                setup.update(cross_snapshot_from_indicators(
                    d, setup.get("side"), setup.get("rsi_cross")
                ))
            # Refresh live oscillator values for display only. The original
            # qualifying RSI cross and MACD histogram-tip evidence remain immutable;
            # a later oscillator wiggle must not erase the stored support/resistance box.
            live_rsi = indicator_line_snapshot(d)
            for field in ("rsi_value", "rsi_signal", "macd_value", "macd_signal"):
                if live_rsi.get(field) is not None:
                    setup[field] = live_rsi[field]
            # Compare BUYs with the 24h low and SELLs with the 24h high,
            # using the last 24 CLOSED 1h candles and the live market price.
            day_window = closed.iloc[-24:]
            day_low = float(day_window.low.astype(float).min())
            day_high = float(day_window.high.astype(float).max())
            if (current_price is None or not np.isfinite(float(current_price))
                    or float(current_price) <= 0 or day_low <= 0 or day_high <= 0):
                return None
            side = setup.get("side")
            # Report the exact NEXUS SMC 1H fatigue score for this candidate.
            # It is informational in top-10; the signal stage rechecks and blocks it.
            fatigue_report = evaluate_hourly_fatigue(
                closed.reset_index().to_dict("records"),
                "bullish" if side == "BUY" else "bearish",
            )
            setup["hourly_fatigue_score"] = fatigue_report.get("score")
            setup["hourly_fatigue_status"] = fatigue_report.get("status", "unknown")
            if not hourly_fatigue_allows_candidate(fatigue_report):
                logging.info("%s %s candidate rejected: 1h fatigue status=%s",
                             symbol, side, fatigue_report.get("status", "unknown"))
                return None
            setup["hourly_fatigue_reason"] = fatigue_report.get("reason")
            setup["hourly_fatigue_evidence_groups"] = fatigue_report.get("evidence_group_count")
            if fatigue_report.get("status") == "unknown":
                logging.warning("%s %s 1h fatigue unknown: %s (closed_candles=%d)",
                                symbol, side, fatigue_report.get("reason"), len(closed))
            # Convert signed LogReg slope into directional strength: positive BUY
            # slope, or increasingly negative SELL slope, earns a higher score.
            directional_slope = current_slope if side == "BUY" else -current_slope
            if not np.isfinite(directional_slope) or directional_slope <= 0:
                return None
            # Set the live signed LogReg slope before the final eligibility gate:
            # the fixed RSI-cross evidence is checked against this current slope.
            setup["logreg_slope_pct"] = float(current_slope)
            # Ranking uses immutable discovery RSI/MACD evidence plus the
            # still-aligned live LogReg slope; later oscillator wiggles do not erase the box.
            if not candidate_report_eligible(setup):
                return None
            setup["rank_score"] = float(directional_slope)
            reference_24h = day_low if side == "BUY" else day_high
            distance_from_extreme_pct = (
                max(0.0, (float(current_price) - day_low) / day_low * 100.0)
                if side == "BUY"
                else max(0.0, (day_high - float(current_price)) / day_high * 100.0)
            )
            setup["day_low_24h"] = day_low
            setup["day_high_24h"] = day_high
            setup["reference_24h_price"] = reference_24h
            setup["distance_from_24h_extreme_pct"] = distance_from_extreme_pct
            # Keep the legacy field populated for older report consumers.
            setup["distance_from_day_low_pct"] = distance_from_extreme_pct
            return {**setup, "symbol": symbol}
        except Exception as exc:
            logging.warning("1h %s: %s", symbol, exc)
            return None


def logreg_channel_bounds(frame, length=LOOKBACK, width=1.5):
    """Return the 300-candle OLS LogReg upper/lower bands, matching charts.log_channel."""
    if frame is None or len(frame) < length or "close" not in frame:
        return None, None
    try:
        closes = pd.to_numeric(frame["close"].iloc[-length:], errors="coerce").to_numpy(dtype=float)
        if len(closes) != length or not np.isfinite(closes).all() or np.any(closes <= 0):
            return None, None
        logs = np.log(closes)
        x = np.arange(length, dtype=float)
        centered_x = x - float(x.mean())
        denominator = float(np.dot(centered_x, centered_x))
        if denominator <= 0:
            return None, None
        slope = float(np.dot(centered_x, logs - float(logs.mean())) / denominator)
        intercept = float(logs.mean()) - slope * float(x.mean())
        fitted = intercept + slope * x
        residual_std = float(np.sqrt(np.mean((logs - fitted) ** 2)))
        upper = np.exp(fitted + float(width) * residual_std)
        lower = np.exp(fitted - float(width) * residual_std)
        if not (np.isfinite(upper).all() and np.isfinite(lower).all()):
            return None, None
        return upper, lower
    except (KeyError, TypeError, ValueError, OverflowError, FloatingPointError):
        return None, None


def calculate_trade_plan(side, entry, hourly_last10, logreg_upper=None, logreg_lower=None):
    """Calculate SL, 24h directional channel-slope TP and 30%-margin-loss leverage independently."""
    result = {
        "stop_loss": None, "stop_status": "حد ضرر نامعتبر است",
        "tp_24h": None, "tp_change_pct": None, "tp_status": "حد سود نامعتبر است",
        "leverage": None, "leverage_status": "اهرم قابل محاسبه نیست",
        "stop_distance_pct": None, "risk_reward": None,
        "stop_reference": "lowest_10x1h" if side == "BUY" else "highest_10x1h",
    }
    try:
        entry_value = float(entry)
    except (TypeError, ValueError, OverflowError):
        entry_value = float("nan")

    risk = None
    if side in ("BUY", "SELL") and np.isfinite(entry_value) and entry_value > 0:
        try:
            if hourly_last10 is None or len(hourly_last10) != 10:
                raise ValueError("ten closed 1h candles unavailable")
            levels = [
                float(row["low"] if side == "BUY" else row["high"])
                for row in hourly_last10
            ]
            if not all(np.isfinite(level) and level > 0 for level in levels):
                raise ValueError("invalid 1h high/low")
            stop = min(levels) if side == "BUY" else max(levels)
            risk_value = entry_value - stop if side == "BUY" else stop - entry_value
            if not np.isfinite(risk_value) or risk_value <= 0:
                raise ValueError("stop is not beyond entry")
            risk = risk_value
            risk_fraction = risk / entry_value
            result.update({
                "stop_loss": stop, "stop_status": "معتبر",
                "stop_distance_pct": risk_fraction * 100.0,
                "leverage": 0.30 / risk_fraction,
                "leverage_status": "محاسبه شد؛ زیان نظری مارجین در استاپ ≈ ۳۰٪",
            })
        except (KeyError, TypeError, ValueError, OverflowError):
            pass

    try:
        if side not in ("BUY", "SELL") or not np.isfinite(entry_value) or entry_value <= 0:
            raise ValueError("invalid signal direction or entry")
        upper = np.asarray(logreg_upper, dtype=float)
        lower = np.asarray(logreg_lower, dtype=float)
        if upper.ndim != 1 or lower.ndim != 1 or len(upper) != len(lower) or len(upper) < 25:
            raise ValueError("300-candle LogReg channel unavailable")
        if not (np.isfinite(upper).all() and np.isfinite(lower).all()):
            raise ValueError("invalid LogReg channel values")
        if np.any(upper <= 0) or np.any(lower <= 0) or np.any(upper <= lower):
            raise ValueError("invalid LogReg upper/lower channel")
        best_distance = None
        best_change_pct = None
        # Exactly 24 one-hour candle intervals. First select the pair with
        # the greatest absolute price distance, then express that pair's slope
        # as a percentage of its starting boundary price.
        for start_index in range(len(upper) - 24):
            first = float(lower[start_index] if side == "BUY" else upper[start_index])
            second = float(upper[start_index + 24] if side == "BUY" else lower[start_index + 24])
            if first <= 0 or second <= 0:
                continue
            distance = second - first if side == "BUY" else first - second
            change_pct = (
                (second / first - 1.0) * 100.0
                if side == "BUY"
                else (second / first - 1.0) * 100.0
            )
            if np.isfinite(distance) and distance > 0 and np.isfinite(change_pct):
                if best_distance is None or distance > best_distance:
                    best_distance = float(distance)
                    best_change_pct = float(change_pct)
        if best_change_pct is None:
            raise ValueError("no valid 24h directional channel slope")
        signed_change_pct = best_change_pct if side == "BUY" else -best_change_pct
        target = entry_value * (1.0 + signed_change_pct / 100.0)
        if not np.isfinite(target) or target <= 0:
            raise ValueError("invalid target price")
        result.update({
            "tp_24h": float(target),
            "tp_change_pct": float(signed_change_pct),
            "tp_status": "معتبر",
        })
        if risk is not None and risk > 0:
            reward = target - entry_value if side == "BUY" else entry_value - target
            result["risk_reward"] = reward / risk
    except (TypeError, ValueError, OverflowError, FloatingPointError):
        pass
    return result

async def check_entry(session, sem, candidate, market_prices=None):
    symbol, side = candidate["symbol"], candidate["side"]
    async with sem:
        try:
            frame1, frame15 = await asyncio.gather(
                candles(session, symbol, "1h", LOOKBACK + 35),
                candles(session, symbol, "15m", 100),
            )
            now = pd.Timestamp.now(tz="UTC")
            frame1 = closed_candles(frame1, 60 * 60, now)
            if frame1 is None or len(frame1) < 10:
                return None
            # Preserve the actual latest CLOSED candle. Dropping NaN rows here
            # would silently backfill RSI/MACD confirmation from an older candle.
            latest_lr = indicators(frame1)
            if latest_lr.empty:
                return None
            latest_row = latest_lr.iloc[-1]
            required_latest = ("lr_mid", "lr_slope_pct", "rsi_sig", "macd_sig")
            if any(
                col not in latest_row or not np.isfinite(float(latest_row[col]))
                for col in required_latest
            ):
                return None
            # NEXUS SMC directional fatigue guard: closed 1h candles only.
            # Unknown fatigue data fails closed so no unchecked signal is emitted.
            fatigue = evaluate_hourly_fatigue(
                frame1.reset_index().to_dict("records"),
                "bullish" if side == "BUY" else "bearish",
            )
            if not hourly_fatigue_allows_candidate(fatigue):
                logging.info("%s %s entry rejected: 1h fatigue status=%s (%s)",
                             symbol, side, fatigue.get("status", "unknown"), fatigue.get("reason"))
                return None
            # Recheck the original 1h RSI crossover candle against its own LogReg
            # midline. BUY must have crossed below it; SELL must have crossed above it.
            if not rsi_cross_axis_matches_side(candidate):
                logging.info(
                    "%s %s entry rejected: 1h RSI crossover candle is missing or on the wrong LogReg side",
                    symbol, side,
                )
                return None
            # Recheck the signed 1h LogReg slope at signal time. The stored
            # RSI-cross/MACD discovery event remains valid while its fixed box lives;
            # a later oscillator-line recross does not erase a return-to-box setup.
            signal_indicators = indicator_line_snapshot(latest_lr)
            latest_slope = float(latest_lr.lr_slope_pct.iloc[-1])
            if not np.isfinite(latest_slope) or (
                latest_slope <= 0 if side == "BUY" else latest_slope >= 0
            ):
                logging.info("%s %s entry rejected: 1h LogReg slope no longer aligned", symbol, side)
                return None
            t15 = trigger_15m(frame15, side, rsi_cross_time=candidate.get("rsi_cross"))
            if not t15:
                return None
            frame5 = await candles(session, symbol, "5m", 100)
            frame5 = closed_candles(frame5, 5 * 60, pd.Timestamp.now(tz="UTC"))
            t5 = trigger_5m(frame5, side)
            if not t5:
                return None
            # Entry and zone eligibility use the fresh live Kraken ticker snapshot,
            # never the last completed 10m candle close.
            live_entry = (market_prices or {}).get(symbol)
            if live_entry is None or not np.isfinite(float(live_entry)) or float(live_entry) <= 0:
                logging.info("%s %s entry rejected: live market price unavailable", symbol, side)
                return None
            entry = float(live_entry)
            # The live price must have touched the stored 10x1h support/resistance box;
            # both touch and entry trigger must occur within 24h of box creation.
            if not entry_zone_allowed(candidate, entry, now):
                return None
            signal_lr_mid = float(latest_lr.lr_mid.iloc[-1])
            last10 = frame1.iloc[-10:].to_dict("records")
            logreg_upper, logreg_lower = logreg_channel_bounds(frame1)
            # TP uses the steepest 24h connector between opposite LogReg channel
            # boundaries; the middle regression line is not part of this calculation.
            plan = calculate_trade_plan(side, entry, last10, logreg_upper, logreg_lower)
            if plan.get("stop_status") != "معتبر":
                logging.info("%s: signal continues with invalid stop metadata", symbol)
            if plan.get("tp_status") != "معتبر":
                logging.info("%s: signal continues with invalid 24h LogReg target metadata", symbol)
            if plan.get("leverage") is None:
                logging.info("%s: signal continues without a calculable leverage", symbol)
            return {
                "symbol": symbol, "side": side, "hour_candle": candidate["hour_candle"],
                "rank_score": candidate["rank_score"], "logreg_slope_pct": latest_slope,
                "price": entry, **signal_indicators,
                "hourly_fatigue_score": fatigue.get("score"),
                "hourly_fatigue_status": fatigue.get("status"),
                "hourly_fatigue_reason": fatigue.get("reason"),
                "hourly_fatigue_evidence_groups": fatigue.get("evidence_group_count"),
                "technical_ratings_all": candidate.get("technical_ratings_all", {}),
                "macd_setup_value": candidate.get("macd_setup_value", candidate.get("macd_value")),
                "macd_setup_signal": candidate.get("macd_setup_signal", candidate.get("macd_signal")),
                "macd_setup_hist_slope": candidate.get("macd_setup_hist_slope", candidate.get("macd_hist_slope")),
                "macd_cross": candidate.get("macd_cross"),
                "macd_cross_value": candidate.get("macd_cross_value"),
                "macd_cross_signal": candidate.get("macd_cross_signal"),
                "macd_cross_zero_position": candidate.get("macd_cross_zero_position"),
                "lr_mid": signal_lr_mid, "trigger_15m": t15, "trigger_5m": t5,
                "rsi_cross": candidate.get("rsi_cross"),
                "rsi_cross_price": candidate.get("rsi_cross_price"),
                "rsi_cross_lr_mid": candidate.get("rsi_cross_lr_mid"),
                "rsi_cross_axis_position": candidate.get("rsi_cross_axis_position"),
                "zone_low": candidate.get("zone_low"), "zone_high": candidate.get("zone_high"),
                "zone_source": candidate.get("zone_source", "unavailable_during_grace"),                "setup_time": candidate.get("setup_time"), "margin_loss_pct": 30.0, **plan,
            }
        except Exception as exc:
            logging.warning("Entry trigger %s: %s", symbol, exc)
            return None


def chart_keyboard(symbols):
    rows = []
    for i in range(0, len(symbols), 2):
        rows.append([{"text": f"📊 {s.replace('PF_', '')}", "callback_data": f"chart|{s}"} for s in symbols[i:i+2]])
    return {"inline_keyboard": rows}


async def send_chart(session, symbol, state=None):
    h1, m30, m15, btc = await asyncio.gather(
        candles(session, symbol, "1h", 480), candles(session, symbol, "30m", 480),
        candles(session, symbol, "15m", 480), candles(session, "PF_XBTUSD", "1h", 480))
    now = pd.Timestamp.now(tz="UTC")
    def rows(frame, seconds):
        frame = closed_candles(frame, seconds, now)
        if frame is None: return []
        data = frame.reset_index()
        data["time"] = data["time"].astype("int64") // 10**6
        return data.to_dict("records")
    active = (state if state is not None else load_state()).get("active_setups", {}).get(symbol, {})
    zone = None
    if active.get("zone_low") is not None and active.get("zone_high") is not None:
        zone = {
            "side": active.get("side"), "low": float(active["zone_low"]),
            "high": float(active["zone_high"]), "source": active.get("zone_source", "last_10x1h"),
            "created_at": active.get("box_created_at") or active.get("zone_created_at"),
            "valid_until": active.get("zone_valid_until", "34h from box creation"),
        }
    png = render_chart(symbol, rows(h1,3600), rows(m30,1800), rows(m15,900), rows(btc,3600), zone=zone)
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    form = aiohttp.FormData()
    form.add_field("chat_id", chat); form.add_field("caption", f"نمودار درخواستی | {symbol}")
    form.add_field("photo", png, filename=f"{symbol}.png", content_type="image/png")
    current_symbols = [x.get("symbol") for x in load_candidates().get("candidates", []) if x.get("symbol")]
    form.add_field("reply_markup", json.dumps(report_menu_keyboard(current_symbols), ensure_ascii=False))
    async with session.post(f"https://api.telegram.org/bot{token}/sendPhoto", data=form,
                            timeout=aiohttp.ClientTimeout(total=90)) as response:
        response.raise_for_status()
        result = await response.json()
        if not result.get("ok"): raise RuntimeError(f"Telegram sendPhoto failed: {result}")


async def process_telegram_callbacks(session, state):
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), str(os.getenv("TELEGRAM_CHAT_ID", ""))
    if not token or not chat:
        return
    try:
        data = await get_json(
            session, f"https://api.telegram.org/bot{token}/getUpdates",
            {"offset": int(state.get("telegram_offset", 0)), "timeout": 0,
             "allowed_updates": '["message","callback_query"]'}
        )
        for update in sorted(data.get("result", []), key=lambda x: x.get("update_id", 0)):
            state["telegram_offset"] = int(update["update_id"]) + 1
            callback = update.get("callback_query")
            if callback:
                message = callback.get("message") or {}
                if str((message.get("chat") or {}).get("id", "")) != chat:
                    continue
                async with session.post(
                    f"https://api.telegram.org/bot{token}/answerCallbackQuery",
                    json={"callback_query_id": callback.get("id"), "text": "درخواست دریافت شد."},
                    timeout=20
                ) as response:
                    response.raise_for_status()
                action = str(callback.get("data") or "")
                if action.startswith("asset|"):
                    symbol = action.split("|", 1)[1]
                    await handle_asset_callback(session, state, symbol)
                elif action.startswith("chart|"):
                    # Backward compatibility for already-delivered chart buttons.
                    symbol = action.split("|", 1)[1]
                    if symbol.startswith("PF_"):
                        try:
                            await send_chart(session, symbol, state)
                        except Exception as exc:
                            await telegram(session, f"⚠️ ساخت تصویر {symbol} ناموفق بود: {type(exc).__name__}: {str(exc)[:250]}")
                elif action.startswith("report|"):
                    await handle_report_callback(session, state, action.split("|", 1)[1])
                continue

    except Exception as exc:
        logging.warning("Telegram update polling failed: %s", exc)

async def dispatch_scanner_successor(session):
    token = os.getenv("GITHUB_TOKEN")
    repository = os.getenv("GITHUB_REPOSITORY")
    if not token or not repository:
        logging.error("Cannot chain scanner run: GITHUB_TOKEN or GITHUB_REPOSITORY is missing.")
        return False
    url = f"https://api.github.com/repos/{repository}/actions/workflows/scanner.yml/dispatches"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    for attempt in range(5):
        try:
            async with session.post(
                url, json={"ref": "main"}, headers=headers,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as response:
                if response.status in (201, 204):
                    logging.info("Next continuous scanner run dispatched.")
                    return True
                body = await response.text()
                raise RuntimeError(f"GitHub dispatch HTTP {response.status}: {body[:300]}")
        except Exception as exc:
            logging.warning("Scanner successor dispatch attempt %d/5 failed: %s", attempt + 1, exc)
            if attempt < 4:
                await asyncio.sleep(min(30, 2 ** (attempt + 1)))
    logging.error("Scanner successor was not dispatched; guardian will recover it.")
    return False


def tehran_now():
    return datetime.now(timezone.utc).astimezone(TEHRAN).strftime("%Y-%m-%d %H:%M:%S")


async def main():
    connector = aiohttp.TCPConnector(limit=WORKERS)
    runtime = max(60, int(os.getenv("SCAN_RUNTIME_SECONDS", "210")))
    deadline = time.monotonic() + runtime
    async with aiohttp.ClientSession(connector=connector) as session:
        symbols = await instruments(session)
        logging.info("Loaded %d active PF futures contracts", len(symbols))
        state = load_state()
        # Telegram polling is owned by the independent long-poll listener workflow.
        # The scanner only publishes snapshots and signal reports; it never competes for getUpdates.
        sem = asyncio.Semaphore(WORKERS)
        cycle = 0
        last_top10_publish = 0.0
        last_state_publish = 0.0
        last_top10_signature = None
        while time.monotonic() < deadline:
            cycle += 1
            # The active PF futures universe is loaded once above; every symbol is scanned each cycle.
            logging.info("Cycle %d: scanning all %d active PF futures contracts for 1h crosses", cycle, len(symbols))
            market_prices = await current_market_prices(session)
            logging.info("Received live prices for %d/%d PF contracts", len(market_prices), len(symbols))
            rating_symbols = list(dict.fromkeys([*symbols, "PF_XBTUSD"]))
            ratings = await fetch_local_technical_ratings(session, rating_symbols, candles, closed_candles, sem, timeframes=("1h",))
            rating_ok = sum(1 for x in ratings.values() if x.get("ratings", {}).get("1h") is not None)
            logging.info("Kraken local Technical Rating 1h available: %d/%d", rating_ok, len(rating_symbols))
            btc_rating = ratings.get("PF_XBTUSD", {})
            logging.info("BTC Technical Rating status=%s ticker=%s", btc_rating.get("status", "missing"), btc_rating.get("ticker", "missing"))
            btc_hourly = None
            try:
                btc_frame = await candles(session, 'PF_XBTUSD', '1h', LOOKBACK + 35)
                btc_closed = closed_candles(btc_frame, 3600)
                btc_data = indicators(btc_closed) if btc_closed is not None and len(btc_closed) >= LOOKBACK else None
                btc_hourly = build_btc_signal_context(btc_data, ratings.get('PF_XBTUSD', {}))
            except Exception as exc:
                logging.warning('BTC 1h signal context unavailable: %s', exc)
                btc_hourly = build_btc_signal_context(None, ratings.get('PF_XBTUSD', {}))
            state["filter_diagnostics"] = {}
            hourly = await asyncio.gather(*(
                scan_hourly_symbol(session, sem, s, state, market_prices, ratings) for s in symbols
            ))
            filter_summary = summarize_filter_diagnostics(state.get("filter_diagnostics", {}))
            for side in ("BUY", "SELL"):
                logging.info("1h FILTER %s: %s", side, json.dumps(filter_summary[side], ensure_ascii=False))
            # Rank the complete eligible universe once; only the first ten are displayed.
            # Former Top-10 members displaced by ranking may enter a separate signal-only reserve.
            ranked_all = rank_candidates(hourly, limit=max(1, len(hourly)))
            candidates = ranked_all[:TOP_N]
            reserve_candidates = update_top10_reserve(
                state, ranked_all, candidates
            )
            candidates = await refresh_candidate_triggers(session, sem, candidates)
            save_candidates._diagnostics = filter_summary
            save_candidates(candidates, btc_hourly, reserve_candidates=reserve_candidates)
            snapshot = load_candidates()
            snapshot_signature = "|".join(
                f"{c.get('symbol')}:{c.get('side')}:{c.get('setup_time')}:{c.get('zone_low')}:{c.get('zone_high')}"
                for c in candidates
            )
            publish_clock = time.monotonic()
            if snapshot_signature != last_top10_signature or publish_clock - last_top10_publish >= 300:
                try:
                    published = await publish_repo_json(
                        session, "top10.json", snapshot, "Refresh live top-10 scanner snapshot"
                    )
                    if published is not None:
                        last_top10_signature = snapshot_signature
                        last_top10_publish = time.monotonic()
                except Exception as exc:
                    logging.warning("Top-10 snapshot publish failed: %s", exc)
            # The latest top-10 snapshot is stored silently; the user requests its report from the Telegram button.
            signal_pool = list(candidates)
            signal_symbols = {item.get("symbol") for item in signal_pool}
            signal_pool.extend(
                item for item in reserve_candidates
                if item.get("symbol") not in signal_symbols
            )
            entries = await asyncio.gather(
                *(check_entry(session, sem, c, market_prices) for c in signal_pool)
            )
            daily_top10_symbols = {
                item.get("symbol") for item in candidates if item.get("symbol")
            }
            for entry in entries:
                if not entry:
                    continue
                # Preserve the daily Top-10 marker in the archived report metadata.
                entry["daily_top10"] = entry.get("symbol") in daily_top10_symbols
                setup_identity = entry.get("setup_time") or entry.get("rsi_cross") or entry["hour_candle"]
                key = f"{entry['symbol']}:{entry['side']}:{setup_identity}"
                if signal_already_sent(
                    state, entry["symbol"], key, entry["side"], setup_identity
                ):
                    continue
                message = format_signal_message(entry, btc_hourly)
                logging.info(message.replace("\n", " | "))
                signal_symbols = list(dict.fromkeys(
                    [x.get("symbol") for x in candidates if x.get("symbol")]
                    + [entry.get("symbol")]
                ))
                delivered = await telegram(session, message, report_menu_keyboard(signal_symbols))
                if delivered:
                    archive_signal(state, entry, key, btc_hourly)
                    state[entry["symbol"]] = key
                    save_state(state)
                    try:
                        published_state = await publish_repo_json(
                            session, "state.json", state, "Persist newly delivered scanner signal"
                        )
                        if published_state is not None:
                            state = published_state
                            save_state(state)
                            last_state_publish = time.monotonic()
                    except Exception as exc:
                        logging.warning("Signal state publish failed: %s", exc)
                    # Images are sent only when the user presses that asset's Telegram button.
            save_state(state)
            state_clock = time.monotonic()
            if state_clock - last_state_publish >= 300:
                try:
                    published_state = await publish_repo_json(
                        session, "state.json", state, "Refresh active scanner state and signal archive"
                    )
                    if published_state is not None:
                        state = published_state
                        save_state(state)
                        last_state_publish = time.monotonic()
                except Exception as exc:
                    logging.warning("Scanner state publish failed: %s", exc)
            remaining = deadline - time.monotonic()
            if remaining > 0:
                await asyncio.sleep(min(POLL_SECONDS, remaining))
        # Queue the next bounded GitHub Actions run before this runner exits.
        await dispatch_scanner_successor(session)



def aggregate_10m_candles(frame5, now=None):
    """Build complete 10m OHLCV bars from closed 5m Kraken candles."""
    if frame5 is None or frame5.empty:
        return None
    now = now or pd.Timestamp.now(tz="UTC")
    closed5 = closed_candles(frame5, 5 * 60, now)
    if closed5 is None or closed5.empty:
        return None
    grouped = closed5.resample("10min", label="left", closed="left", origin="epoch").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"),
        close_count=("close", "count"),
    )
    grouped = grouped[grouped["close_count"] == 2].drop(columns=["close_count"])
    grouped = closed_candles(grouped, 10 * 60, now)
    return grouped if grouped is not None and not grouped.empty else None


def trigger_10m(frame, side):
    """10m entry: close breaks the previous three-bar range with elevated volume and EMA alignment."""
    if frame is None or len(frame) < 30:
        return None
    d = indicators(frame).dropna(subset=["ema20", "ema9", "ema21"])
    if len(d) < 22:
        return None
    i = len(d) - 1
    prior = d.iloc[i - 3:i]
    baseline = float(d.volume.iloc[i - 20:i].mean())
    volume_ok = baseline <= 0 or d.volume.iloc[i] >= 1.2 * baseline
    if side == "BUY":
        breakout = d.close.iloc[i] > prior.high.max()
        trend = d.close.iloc[i] > d.ema20.iloc[i] and d.ema9.iloc[i] > d.ema21.iloc[i]
    else:
        breakout = d.close.iloc[i] < prior.low.min()
        trend = d.close.iloc[i] < d.ema20.iloc[i] and d.ema9.iloc[i] < d.ema21.iloc[i]
    if breakout and trend and volume_ok:
        return d.index[i].isoformat()
    return None



def trigger_mark(value):
    return "✓" if value else "✗"


def _percentile_scores(values, higher_is_better):
    """Map a metric to 0..100 percentile scores; tied values share their average rank."""
    count = len(values)
    if count <= 1:
        return [100.0] * count
    order = sorted(range(count), key=lambda i: values[i], reverse=higher_is_better)
    scores = [0.0] * count
    position = 0
    while position < count:
        end = position + 1
        value = values[order[position]]
        while end < count and values[order[end]] == value:
            end += 1
        average_rank = (position + end - 1) / 2.0
        score = 100.0 - 100.0 * average_rank / (count - 1)
        for offset in range(position, end):
            scores[order[offset]] = score
        position = end
    return scores



def rsi_position_matches_side(item):
    """Fail closed unless the latest closed 1h RSI lines agree with the setup side."""
    try:
        value = float(item["rsi_value"])
        signal = float(item["rsi_signal"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return False
    if not (np.isfinite(value) and np.isfinite(signal)):
        return False
    if side == "BUY":
        return value > signal
    if side == "SELL":
        return value < signal
    return False


def macd_position_matches_side(item):
    """Require only the connected last-two histogram-tip slope to match BUY/SELL."""
    side = item.get("side")
    try:
        slope = float(item.get("macd_setup_hist_slope", item.get("macd_hist_slope")))
    except (KeyError, TypeError, ValueError):
        return False
    if not np.isfinite(slope) or slope == 0:
        return False
    return slope > 0 if side == "BUY" else slope < 0 if side == "SELL" else False


def hourly_fatigue_allows_candidate(report):
    """Only a positively confirmed healthy 1h fatigue state may pass selection or signal checks."""
    return isinstance(report, dict) and report.get("status") == "healthy"


def hourly_box_reentry_matches_side(setup, hourly):
    """At the 1h box revisit, require live RSI ordering and the latest two histogram tips to align."""
    if not isinstance(setup, dict) or hourly is None or len(hourly) < 2:
        return False
    side = setup.get("side")
    if side not in ("BUY", "SELL") or "macd_hist" not in hourly:
        return False
    if not histogram_tip_slope_matches_side(hourly["macd_hist"].iloc[-2:].to_numpy(), side):
        return False
    live = indicator_line_snapshot(hourly)
    return rsi_position_matches_side({**setup, **live})


def rsi_cross_axis_matches_side(item):
    """Validate RSI at the exact RSI/Signal intersection against RSI 50 and signed LogReg slope."""
    try:
        rsi = float(item["rsi_cross_rsi"])
        slope = float(item["logreg_slope_pct"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return False
    if not np.isfinite(slope):
        return False
    rsi_ok = np.isfinite(rsi) and (
        rsi < 50 if side == "BUY" else rsi > 50 if side == "SELL" else False
    )
    candle_ok = False
    try:
        latest_close = float(item["price"])
        latest_mid = float(item["lr_mid"])
        if np.isfinite(latest_close) and np.isfinite(latest_mid):
            candle_ok = latest_close < latest_mid if side == "BUY" else latest_close > latest_mid if side == "SELL" else False
    except (KeyError, TypeError, ValueError):
        pass
    direction_ok = rsi_ok or candle_ok
    if side == "BUY":
        return direction_ok and slope > 0
    if side == "SELL":
        return direction_ok and slope < 0
    return False


def macd_cross_matches_side(item):
    """Validate the immutable MACD cross direction and its location relative to zero."""
    try:
        value = float(item["macd_cross_value"])
        signal = float(item["macd_cross_signal"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return False
    if not item.get("macd_cross") or not (np.isfinite(value) and np.isfinite(signal)):
        return False
    if side == "BUY":
        return value > signal and value < 0 and signal < 0
    if side == "SELL":
        return value < signal and value > 0 and signal > 0
    return False


def oscillator_positions_match_side(item):
    return rsi_position_matches_side(item) and macd_position_matches_side(item)


def candidate_report_eligible(item):
    """Keep a setup eligible from its confirmed RSI cross + 1h histogram-tip slope.
    Current oscillator movement does not erase the fixed box; the return-to-box
    stage separately rechecks live RSI ordering and the current two-tip slope.
    """
    if not isinstance(item, dict):
        return False
    if item.get("side") not in ("BUY", "SELL"):
        return False
    # Legacy snapshots have no immutable RSI-cross candle fields; keep their
    # previous strict live-oscillator validation during migration.
    rsi_discovery_fields = (
        "rsi_cross_price", "rsi_cross_lr_mid", "rsi_cross_rsi",
        "rsi_cross_signal", "logreg_slope_pct", "zone_low", "zone_high",
    )
    if any(item.get(field) is None for field in rsi_discovery_fields):
        return oscillator_positions_match_side(item)
    try:
        slope = float(item.get("logreg_slope_pct"))
        low, high = float(item.get("zone_low")), float(item.get("zone_high"))
    except (TypeError, ValueError):
        return False
    if not (np.isfinite(slope) and np.isfinite(low) and np.isfinite(high)
            and low > 0 and high > low):
        return False
    if item["side"] == "BUY" and slope <= 0:
        return False
    if item["side"] == "SELL" and slope >= 0:
        return False
    return (
        rsi_cross_axis_matches_side(item)
        and macd_position_matches_side(item)
    )


def macd_position_description(item):
    side = item.get("side")
    try:
        slope = float(item.get("macd_setup_hist_slope", item.get("macd_hist_slope")))
    except (KeyError, TypeError, ValueError):
        return "تأیید MACD نامشخص"
    if not np.isfinite(slope) or slope == 0:
        return "شیب خط اتصال دو نوک آخر هیستوگرام نامشخص یا صفر"
    histogram_text = "صعودی" if slope > 0 else "نزولی"
    aligned = (slope > 0 if side == "BUY" else slope < 0 if side == "SELL" else False)
    return f"شیب خط اتصال دو نوک آخر هیستوگرام {histogram_text} ({'همسو' if aligned else 'خلاف جهت'} {side})"


def rsi_position_description(item):
    """Build the displayed RSI relationship from numeric values, never stale text fields."""
    try:
        value = float(item["rsi_value"])
        signal = float(item["rsi_signal"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return "موقعیت RSI نامشخص"
    if not np.isfinite(value) or not np.isfinite(signal):
        return "موقعیت RSI نامشخص"
    relation = "RSI بالاتر از Signal" if value > signal else (
        "RSI پایین‌تر از Signal" if value < signal else "RSI برابر Signal"
    )
    if side in ("BUY", "SELL"):
        aligned = (value > signal) if side == "BUY" else (value < signal)
        return f"{relation} ({'همسو' if aligned else 'خلاف جهت'} {side})"
    return relation


def update_top10_reserve(state, ranked_all, current_top10, now=None):
    """Preserve displaced setups and their original three-hour / stage-two clocks."""
    now_value = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if now_value.tzinfo is None:
        now_value = now_value.tz_localize("UTC")
    now_value = now_value.tz_convert("UTC")
    now_text = now_value.isoformat()

    def same_setup(left, right):
        return (
            isinstance(left, dict) and isinstance(right, dict)
            and left.get("symbol") == right.get("symbol")
            and left.get("side") == right.get("side")
            and left.get("setup_time") == right.get("setup_time")
        )

    def timestamp(value):
        try:
            if value is None:
                return None
            parsed = pd.Timestamp(value)
            if pd.isna(parsed):
                return None
            if parsed.tzinfo is None:
                parsed = parsed.tz_localize("UTC")
            return parsed.tz_convert("UTC")
        except (TypeError, ValueError, OverflowError):
            return None

    def first_valid_timestamp(*values):
        for value in values:
            parsed = timestamp(value)
            if parsed is not None:
                return parsed
        return None

    def attach_lifecycle(item, previous=None):
        previous = previous if isinstance(previous, dict) else {}
        first_top10 = first_valid_timestamp(
            previous.get("last_top10_at"), item.get("last_top10_at")
        )
        if first_top10 is None:
            first_top10 = now_value
        reentry_at = first_valid_timestamp(
            previous.get("reentry_at"), item.get("reentry_at")
        )
        if reentry_at is not None and (now_value - reentry_at).total_seconds() >= 3 * 3600:
            reentry_at = None
        initial_active = (now_value - first_top10).total_seconds() < 3 * 3600
        stage2_active = (
            not initial_active and reentry_at is not None
            and (now_value - reentry_at).total_seconds() < 3 * 3600
        )
        phase = "initial" if initial_active else "stage2" if stage2_active else "stage2_waiting"
        item.update({
            "last_top10_at": first_top10.isoformat(),
            "reentry_at": reentry_at.isoformat() if reentry_at is not None else None,
            "stage2_last_in_zone": previous.get(
                "stage2_last_in_zone", item.get("stage2_last_in_zone", item.get("in_zone"))
            ),
            "stage2_return_seen": bool(previous.get(
                "stage2_return_seen", item.get("stage2_return_seen", False)
            )),
            "lifecycle_phase": phase,
            "signal_window_active": initial_active or stage2_active,
            "signal_window_start_at": (
                reentry_at.isoformat() if stage2_active
                else first_top10.isoformat() if initial_active else None
            ),
        })
        return item

    ranked_by_symbol = {
        item.get("symbol"): item for item in ranked_all
        if isinstance(item, dict) and item.get("symbol")
    }
    current_by_symbol = {
        item.get("symbol"): item for item in current_top10
        if isinstance(item, dict) and item.get("symbol")
    }
    previous_main = state.get("top10_members", [])
    previous_reserve = state.get("top10_reserve", [])
    previous_by_symbol = {
        item.get("symbol"): item for item in list(previous_main) + list(previous_reserve)
        if isinstance(item, dict) and item.get("symbol")
    }

    reserve_by_symbol = {}
    active_setups = state.get("active_setups", {})
    for previous in list(previous_main) + list(previous_reserve):
        if not isinstance(previous, dict):
            continue
        symbol = previous.get("symbol")
        if not symbol or symbol in current_by_symbol:
            continue
        latest = ranked_by_symbol.get(symbol)
        if latest is None:
            active = active_setups.get(symbol) if isinstance(active_setups, dict) else None
            if (
                isinstance(active, dict) and active.get("eligible")
                and same_setup(previous, active)
            ):
                latest = {**previous, **active, "symbol": symbol}
        if not latest or not same_setup(previous, latest):
            continue
        first_top10 = first_valid_timestamp(
            previous.get("last_top10_at"), latest.get("last_top10_at")
        )
        if first_top10 is None:
            continue
        reserve_item = attach_lifecycle(
            {**latest, "displaced_at": previous.get("displaced_at") or now_text},
            previous,
        )
        reserve_by_symbol[symbol] = reserve_item

    next_members = []
    for item in current_top10:
        symbol = item.get("symbol")
        previous = previous_by_symbol.get(symbol, {})
        if not same_setup(previous, item):
            previous = {}
        attach_lifecycle(item, previous)
        next_members.append({
            "symbol": symbol,
            "side": item.get("side"),
            "setup_time": item.get("setup_time"),
            "last_top10_at": item.get("last_top10_at"),
            "reentry_at": item.get("reentry_at"),
            "stage2_last_in_zone": item.get("stage2_last_in_zone"),
            "stage2_return_seen": item.get("stage2_return_seen", False),
        })

    reserve = sorted(
        reserve_by_symbol.values(),
        key=lambda item: item.get("last_top10_at") or "",
    )
    state["top10_members"] = next_members
    state["top10_reserve"] = reserve
    return reserve


def rank_candidates(items, limit=TOP_N):
    """Equal-weight ranking: BUY proximity to 24h low / SELL proximity to 24h high, plus directional slope."""
    valid = []
    for item in items:
        if not item:
            continue
        # The original RSI cross and MACD histogram-tip confirmation establish
        # the setup. Do not discard its fixed box when live oscillator lines move.
        if not candidate_report_eligible(item):
            continue
        distance = item.get("distance_from_24h_extreme_pct")
        if distance is None:
            # Backward compatibility for existing BUY-only snapshots/tests.
            distance = item.get("distance_from_day_low_pct")
        try:
            distance = float(distance)
            slope_strength = float(item.get("rank_score", 0) or 0)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(distance) or distance < 0 or not np.isfinite(slope_strength) or slope_strength <= 0:
            continue
        item["distance_from_24h_extreme_pct"] = distance
        valid.append(item)
    if not valid:
        return []
    proximity_scores = _percentile_scores(
        [float(x["distance_from_24h_extreme_pct"]) for x in valid],
        higher_is_better=False,
    )
    slope_scores = _percentile_scores(
        [float(x["rank_score"]) for x in valid],
        higher_is_better=True,
    )
    for item, proximity, slope in zip(valid, proximity_scores, slope_scores):
        item["proximity_score"] = proximity
        item["slope_score"] = slope
        item["average_score"] = (proximity + slope) / 2.0
    ranked = sorted(valid, key=lambda x: x["average_score"], reverse=True)[:limit]
    for rank, item in enumerate(ranked, 1):
        item["rank"] = rank
    return ranked


async def get_json(session, url, params=None):
    async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=20)) as response:
        response.raise_for_status()
        return await response.json()


async def instruments(session):
    data = await get_json(session, BASE + "/derivatives/api/v3/instruments")
    return sorted({
        item.get("symbol") for item in data.get("instruments", [])
        if item.get("symbol", "").startswith("PF_")
        and item.get("tradeable", True)
        and item.get("suspended", False) is False
    })


def ticker_market_price(ticker, now=None):
    """Use a fresh last fill; fall back to the live bid/ask midpoint or mark price."""
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    last = pd.to_numeric(ticker.get("last"), errors="coerce")
    stamp = pd.to_datetime(ticker.get("lastTime"), utc=True, errors="coerce")
    if pd.notna(last) and float(last) > 0 and pd.notna(stamp):
        age = (now.tz_convert("UTC") - stamp).total_seconds()
        if -30 <= age <= 120:
            return float(last)
    bid = pd.to_numeric(ticker.get("bid"), errors="coerce")
    ask = pd.to_numeric(ticker.get("ask"), errors="coerce")
    if pd.notna(bid) and pd.notna(ask) and 0 < float(bid) <= float(ask):
        return (float(bid) + float(ask)) / 2.0
    mark = pd.to_numeric(ticker.get("markPrice"), errors="coerce")
    return float(mark) if pd.notna(mark) and float(mark) > 0 else None


async def current_market_prices(session):
    """Fetch one batch of live Kraken Futures prices for all PF contracts."""
    try:
        data = await get_json(session, BASE + "/derivatives/api/v3/tickers")
    except Exception as exc:
        logging.warning("Live ticker snapshot unavailable: %s", exc)
        return {}
    prices = {}
    for ticker in data.get("tickers", []):
        symbol = str(ticker.get("symbol") or "").upper()
        if not symbol.startswith("PF_"):
            continue
        price = ticker_market_price(ticker)
        if price is not None:
            prices[symbol] = price
    return prices


async def candles(session, symbol, timeframe, count):
    data = await get_json(
        session, f"{BASE}/api/charts/v1/trade/{symbol}/{timeframe}", {"count": count}
    )
    rows = data.get("candles", [])
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    df = df.set_index("time").sort_index()
    for col in ("open", "high", "low", "close", "volume"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["close"])


async def telegram(session, message, reply_markup=None):
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:
        logging.warning("Telegram secrets are not configured; message not delivered.")
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": chat, "text": message}
    # Inline controls are attached to this message, so the latest bot message owns the buttons.
    payload["reply_markup"] = reply_markup or report_menu_keyboard()
    # Telegram can reset transient connections; never let a report outage stop Kraken scanning.
    for attempt in range(1, 4):
        try:
            async with session.post(url, json=payload, timeout=20) as response:
                response.raise_for_status()
                result = await response.json()
                if not result.get("ok"):
                    logging.warning("Telegram rejected message: %s", result)
                    return False
                return True
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            logging.warning("Telegram send attempt %d/3 failed: %s", attempt, exc)
            if attempt < 3:
                await asyncio.sleep(attempt)
    return False


def load_state():
    try:
        state = json.loads(STATE.read_text())
        if not isinstance(state, dict):
            return {}
    except (OSError, ValueError):
        return {}
    # Migrate historical delivered-signal identities to the original 1h setup
    # timestamp. This keeps deduplication intact even after the archive is cleared.
    stable_keys = set(state.get("sent_setup_keys", []))
    for item in state.get("saved_signals", []):
        if not isinstance(item, dict):
            continue
        stamp = item.get("setup_time") or item.get("rsi_cross")
        if item.get("symbol") and item.get("side") and stamp:
            stable_keys.add(f"{item['symbol']}:{item['side']}:{stamp}")
    state["sent_setup_keys"] = sorted(stable_keys)
    return state


def save_state(state):
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2))


def save_candidates(candidates, btc_context=None, market_window=None, reserve_candidates=None):
    valid = [item for item in candidates if isinstance(item, dict) and candidate_report_eligible(item)]
    reserve = [item for item in (reserve_candidates or []) if isinstance(item, dict) and candidate_report_eligible(item)]
    snapshot = {"updated_at_tehran": tehran_now(), "count": len(valid), "candidates": valid,
                "reserve_count": len(reserve), "reserve_candidates": reserve,
                "filter_diagnostics": getattr(save_candidates, "_diagnostics", {}),
                "btc_context": btc_context or {},
                "market_window": market_window or (btc_context or {}).get("market_window", {})}
    CANDIDATES_FILE.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2))


def load_candidates():
    try:
        data = json.loads(CANDIDATES_FILE.read_text())
        if isinstance(data, list):
            snapshot = {"updated_at_tehran": "نامشخص", "candidates": data}
        else:
            snapshot = data if isinstance(data, dict) else {"candidates": []}
        # Telegram reports must never expose stale/legacy rows whose RSI ordering
        # is missing or now conflicts with their BUY/SELL direction.
        snapshot["candidates"] = [
            item for item in snapshot.get("candidates", [])
            if isinstance(item, dict) and candidate_report_eligible(item)
        ]
        snapshot["count"] = len(snapshot["candidates"])
        snapshot["reserve_candidates"] = [
            item for item in snapshot.get("reserve_candidates", [])
            if isinstance(item, dict) and candidate_report_eligible(item)
        ]
        snapshot["reserve_count"] = len(snapshot["reserve_candidates"])
        return snapshot
    except (OSError, ValueError):
        return {"candidates": []}


def merge_persisted_state(local, remote):
    """Merge scanner state with listener updates without undoing a user archive clear."""
    merged = {**remote, **local}
    local_clear = local.get("saved_signals_cleared_at")
    remote_clear = remote.get("saved_signals_cleared_at")
    clear_at = max((x for x in (local_clear, remote_clear) if x), default=None)
    local_was_cleared = bool(remote_clear and (not local_clear or remote_clear > local_clear))

    if local_was_cleared:
        signals = list(remote.get("saved_signals", [])) + [
            item for item in local.get("saved_signals", [])
            if item.get("created_at_utc") and item["created_at_utc"] > remote_clear
        ]
    else:
        signals = list(remote.get("saved_signals", [])) + list(local.get("saved_signals", []))
        if clear_at:            signals = [
                item for item in signals
                if item.get("created_at_utc") and item["created_at_utc"] > clear_at
            ]
    unique = {}
    for item in signals:
        key = item.get("signal_key")
        if key:
            unique[key] = item
    merged["saved_signals"] = list(unique.values())
    merged["saved_signals_cleared_at"] = clear_at
    merged["sent_signal_keys"] = sorted(
        set(remote.get("sent_signal_keys", [])) | set(local.get("sent_signal_keys", []))
    )
    stable_keys = set(remote.get("sent_setup_keys", [])) | set(local.get("sent_setup_keys", []))
    for item in merged.get("saved_signals", []):
        if isinstance(item, dict):
            stamp = item.get("setup_time") or item.get("rsi_cross")
            if item.get("symbol") and item.get("side") and stamp:
                stable_keys.add(f"{item['symbol']}:{item['side']}:{stamp}")
    merged["sent_setup_keys"] = sorted(stable_keys)
    if remote.get("telegram_offset") is not None or local.get("telegram_offset") is not None:
        merged["telegram_offset"] = max(            int(remote.get("telegram_offset", 0) or 0),
            int(local.get("telegram_offset", 0) or 0),
        )
    return merged


async def publish_repo_json(session, path, value, message):
    """Persist live snapshots/state to main through the GitHub contents API."""
    token = os.getenv("GITHUB_TOKEN")
    repository = os.getenv("GITHUB_REPOSITORY")
    if not token or not repository:
        logging.warning("Cannot publish %s: GitHub token/repository is missing", path)
        return None
    url = f"https://api.github.com/repos/{repository}/contents/{path}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    for attempt in range(4):
        async with session.get(url, headers=headers, params={"ref": "main"},
                               timeout=aiohttp.ClientTimeout(total=30)) as response:
            if response.status == 404:
                current = None
            else:
                response.raise_for_status()
                current = await response.json()

        outgoing = value
        if path == "state.json" and current:
            try:
                remote_raw = base64.b64decode(current.get("content", "")).decode("utf-8")
                remote_state = json.loads(remote_raw) if remote_raw else {}
            except (ValueError, json.JSONDecodeError):
                remote_state = {}
            outgoing = merge_persisted_state(value, remote_state)

        encoded = base64.b64encode(
            json.dumps(outgoing, ensure_ascii=False, indent=2).encode("utf-8")
        ).decode("ascii")
        payload = {"message": message, "content": encoded, "branch": "main"}
        if current and current.get("sha"):
            payload["sha"] = current["sha"]
        async with session.put(url, headers=headers, json=payload,
                               timeout=aiohttp.ClientTimeout(total=30)) as response:
            if response.status in (409, 422):
                if attempt < 3:
                    await asyncio.sleep(1 + attempt)
                    continue
                raise RuntimeError(f"GitHub write conflict for {path}")
            response.raise_for_status()
            await response.json()
            return outgoing
    return None


def report_menu_keyboard(symbols=None):
    """NEXUS-style inline controls: each asset opens its saved details and chart on demand."""
    symbols = list(dict.fromkeys(str(s) for s in (symbols or []) if str(s).startswith("PF_")))
    rows = []
    for i in range(0, len(symbols), 2):
        rows.append([
            {"text": f"📈 ارز | {s.replace('PF_', '')}", "callback_data": f"asset|{s}"}
            for s in symbols[i:i+2]
        ])
    rows.append([
        {"text": "₿ آخرین وضعیت بیت‌کوین", "callback_data": "report|btc"},
        {"text": "🟡 آخرین وضعیت طلا XAUT", "callback_data": "report|xaut"},
    ])
    rows.append([
        {"text": "🏆 ده ارز برتر", "callback_data": "report|top10"},
        {"text": "🧪 گزارش فیلترهای اسکن", "callback_data": "report|filters"},
    ])
    rows.append([{"text": "🧺 ارزهای سبد (برتر + رزرو)", "callback_data": "report|basket"}])
    rows.append([{"text": "🗂 سیگنال‌های ذخیره‌شده", "callback_data": "report|signals"}])
    rows.append([{"text": "🧹 پاک کردن سیگنال‌های ذخیره‌شده", "callback_data": "report|clear"}])
    return {"inline_keyboard": rows}


def format_filter_report(snapshot):
    """Show the latest scan's independent filter counts for BUY and SELL."""
    diagnostics = snapshot.get("filter_diagnostics", {})
    lines = [
        "🧪 گزارش فیلترهای اسکن یک‌ساعته",
        f"آخرین چرخه: {snapshot.get('updated_at_tehran', 'نامشخص')} تهران",
        f"تعداد ارزهای دارای جهت LogReg: {sum(int(v.get('logreg_direction', 0)) for v in diagnostics.values() if isinstance(v, dict))}",
        "اعداد هر جهت مستقل هستند؛ هر مرحله تعداد عبور/رد/داده نامشخص را نشان می‌دهد.",
    ]
    for side, title in (("BUY", "🟢 BUY | شیب مثبت LogReg"), ("SELL", "🔴 SELL | شیب منفی LogReg")):
        x = diagnostics.get(side, {})
        lines.extend([
            "",
            f"{title}",
            f"ارزهای دارای این جهت: {x.get('logreg_direction', 0)}",
            f"RSI آخرین کندل همسو: {x.get('rsi_position_aligned', 0)} | مخالف: {x.get('rsi_position_opposed', 0)} | نامشخص: {x.get('rsi_position_unknown', 0)}",
            f"شرط دو موقعیت RSI در چهار کندل و وضعیت نهایی: قبول {x.get('rsi_cross_formed', 0)} | رد {x.get('rsi_cross_not_formed', 0)} | نامشخص {x.get('rsi_cross_unknown', 0)}",
            f"عبور از مرحله RSI: {x.get('rsi_passed', 0)}",
            f"مرحله دوم MACD (فقط روی قبول‌شده‌های RSI) — همسو: {x.get('macd_aligned', 0)} | مخالف: {x.get('macd_opposed', 0)} | نامشخص: {x.get('macd_unknown', 0)}",
            f"Technical Rating همسو: {x.get('technical_rating_aligned', 0)} | مخالف: {x.get('technical_rating_opposed', 0)} | نامشخص: {x.get('technical_rating_unknown', 0)}",
            f"عبور از تمام فیلترهای 1h: {x.get('all_oscillator_filters_pass', 0)}",
        ])
    if not diagnostics:
        lines.append("\n⚠️ هنوز گزارش تشخیصی معتبری در snapshot ذخیره نشده است.")
    return "\n".join(lines)


def technical_rating_dot(value):
    """Match NEXUS SMC: green bullish, red bearish, yellow neutral, white unavailable."""
    return {"BULLISH": "🟢", "BEARISH": "🔴", "NEUTRAL": "🟡"}.get(value, "⚪")


def format_candidate_report(snapshot, now=None):
    candidates = [
        item for item in snapshot.get("candidates", [])
        if isinstance(item, dict) and candidate_report_eligible(item)
    ]
    lines = [f"🏆 ده ارز برتر | آخرین به‌روزرسانی: {snapshot.get('updated_at_tehran', 'نامشخص')} تهران",
             f"تعداد واجد شرایط: {len(candidates)}",
             "راهنمای دایره‌ها: 🟢 صعودی | 🔴 نزولی | 🟡 خنثی | ⚪ داده ناموجود",
             format_btc_signal_context(snapshot.get("btc_context") or {}, now)]
    for n, x in enumerate(candidates, 1):
        side = "🟢 BUY" if x.get("side") == "BUY" else "🔴 SELL"
        fatigue = x.get("hourly_fatigue_score")
        fatigue_text = f"{fatigue}/100" if fatigue is not None else (
            f"نامشخص ({x.get('hourly_fatigue_reason') or 'علت ثبت نشده'})"
        )
        ratings = x.get("technical_ratings_all") or {}
        rating_text = " | ".join(
            f"{tf} {technical_rating_dot(ratings.get(tf))}"
            for tf in ("5m", "15m", "30m", "1h", "4h", "1d")
        )
        lines.append(
            f"{n}. {side} {x.get('symbol', '?')} | امتیاز میانگین: {_display_number(x.get('average_score'), 1)}/100\n"
            f"خستگی 1h: {fatigue_text}\n"
            f"Technical Rating: {rating_text}\n"
            f"تریگر 15m: {trigger_mark(x.get('trigger_15m_pass', bool(x.get('trigger_15m'))))} | "
            f"تریگر 5m: {trigger_mark(x.get('trigger_5m_pass', bool(x.get('trigger_5m'))))}"
        )
    if not candidates:
        lines.append("در آخرین چرخه ارز واجد شرایطی پیدا نشد.")
    return "\n".join(lines)


def elapsed_duration(timestamp, now=None):
    if not timestamp: return 'نامشخص'
    try:
        event = pd.Timestamp(timestamp)
        event = event.tz_localize('UTC') if event.tzinfo is None else event.tz_convert('UTC')
        current = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz='UTC')
        current = current.tz_localize('UTC') if current.tzinfo is None else current.tz_convert('UTC')
        seconds = max(0, int((current - event).total_seconds()))
    except (TypeError, ValueError, OverflowError): return 'نامشخص'
    hours, remainder = divmod(seconds, 3600)
    minutes = remainder // 60
    return f'{hours} ساعت و {minutes} دقیقه' if hours else f'{minutes} دقیقه'

def latest_rsi_cross_index(d):
    """Return the positional index of the latest adjacent, valid RSI/Signal cross."""
    if d is None or len(d) < 2 or not {'rsi', 'rsi_sig'}.issubset(d.columns):
        return None
    diff = (
        pd.to_numeric(d['rsi'], errors='coerce')
        - pd.to_numeric(d['rsi_sig'], errors='coerce')
    ).to_numpy(dtype=float)
    for i in range(len(diff) - 1, 0, -1):
        previous, current = diff[i - 1], diff[i]
        if not (np.isfinite(previous) and np.isfinite(current)):
            continue
        if previous == 0 or current == 0:
            continue
        if (previous < 0 < current) or (previous > 0 > current):
            return i
    return None


def latest_rsi_cross_time(d):
    index = latest_rsi_cross_index(d)
    return d.index[index].isoformat() if index is not None else None


def build_btc_signal_context(d, technical_rating=None):
    result = {
        'btc_rsi_direction': 'نامشخص',
        'btc_rsi_relation': 'نامشخص',
        'btc_rsi_value': None,
        'btc_rsi_signal': None,
        'btc_rsi_cross_time': None,
        'btc_rsi_cross_axis_position': 'نامشخص',
        'btc_rsi_cross_price': None,
        'btc_rsi_cross_lr_mid': None,
        'btc_lr_mid': None,
        'btc_lr_slope_pct': None,
        'btc_lr_slope_direction': 'نامشخص',
        'btc_last_close': None,
        'btc_last_close_lr_mid': None,
        'btc_last_close_axis_position': 'نامشخص',
        'btc_macd_value': None,
        'btc_macd_signal': None,
        'btc_macd_relation': 'نامشخص',
        'btc_macd_hist': None,
        'btc_macd_hist_slope': None,
        'btc_macd_zero_position': 'نامشخص',
        'btc_technical_ratings_all': (technical_rating or {}).get('ratings', {}) or {},
    }
    if d is None or d.empty:
        return result
    try:
        latest = d.iloc[-1]
        rsi, signal = float(latest['rsi']), float(latest['rsi_sig'])
        if np.isfinite(rsi) and np.isfinite(signal):
            result['btc_rsi_value'] = rsi
            result['btc_rsi_signal'] = signal
            result['btc_rsi_relation'] = (
                'RSI بالاتر از Signal' if rsi > signal
                else 'RSI پایین‌تر از Signal' if rsi < signal
                else 'RSI برابر Signal'
            )
            if rsi != signal:
                result['btc_rsi_direction'] = 'صعودی' if rsi > signal else 'نزولی'
    except (KeyError, TypeError, ValueError):
        pass
    try:
        mid, slope = float(latest['lr_mid']), float(latest['lr_slope_pct'])
        if np.isfinite(mid):
            result['btc_lr_mid'] = mid
        if np.isfinite(slope):
            result['btc_lr_slope_pct'] = slope
            result['btc_lr_slope_direction'] = (
                'مثبت و رو به بالا' if slope > 0
                else 'منفی و رو به پایین' if slope < 0
                else 'تقریباً افقی'
            )
    except (KeyError, TypeError, ValueError):
        pass
    # Latest closed 1h candle position versus the current LogReg midline.
    try:
        last_close, last_mid = float(latest['close']), float(latest['lr_mid'])
        if np.isfinite(last_close) and np.isfinite(last_mid):
            result['btc_last_close'] = last_close
            result['btc_last_close_lr_mid'] = last_mid
            result['btc_last_close_axis_position'] = (
                'بالاتر از خط میانی' if last_close > last_mid
                else 'پایین‌تر از خط میانی' if last_close < last_mid
                else 'روی خط میانی'
            )
    except (KeyError, TypeError, ValueError):
        pass
    try:
        macd_value, macd_signal = float(latest['macd']), float(latest['macd_sig'])
        hist = float(latest['macd_hist'])
        previous_hist = float(d['macd_hist'].iloc[-2]) if len(d) >= 2 else float('nan')
        if all(np.isfinite(v) for v in (macd_value, macd_signal, hist)):
            result.update({
                'btc_macd_value': macd_value,
                'btc_macd_signal': macd_signal,
                'btc_macd_relation': (
                    'MACD بالاتر از Signal' if macd_value > macd_signal
                    else 'MACD پایین‌تر از Signal' if macd_value < macd_signal
                    else 'MACD برابر Signal'
                ),
                'btc_macd_hist': hist,
                'btc_macd_zero_position': (
                    'مثبت' if hist > 0 else 'منفی' if hist < 0 else 'صفر'
                ),
            })
            if np.isfinite(previous_hist):
                result['btc_macd_hist_slope'] = hist - previous_hist
    except (KeyError, TypeError, ValueError):
        pass
    cross_index = latest_rsi_cross_index(d)
    if cross_index is not None:
        result['btc_rsi_cross_time'] = d.index[cross_index].isoformat()
        try:
            cross = d.iloc[cross_index]
            price, mid = float(cross['close']), float(cross['lr_mid'])
            if np.isfinite(price) and np.isfinite(mid):
                result['btc_rsi_cross_price'] = price
                result['btc_rsi_cross_lr_mid'] = mid
                result['btc_rsi_cross_axis_position'] = (
                    'بالای محور میانی' if price > mid
                    else 'زیر محور میانی' if price < mid
                    else 'روی محور میانی'
                )
        except (KeyError, TypeError, ValueError):
            pass
    return result


def format_btc_signal_context(btc, now=None):
    btc = btc or {}
    slope = btc.get('btc_lr_slope_pct')
    slope_text = (
        f"{float(slope):+.5f}% ({btc.get('btc_lr_slope_direction', 'نامشخص')})"
        if isinstance(slope, (int, float)) and np.isfinite(float(slope))
        else "ناموجود"
    )
    cross_position = btc.get('btc_rsi_cross_axis_position', 'نامشخص')
    cross_price = _display_number(btc.get('btc_rsi_cross_price'), 8)
    cross_mid = _display_number(btc.get('btc_rsi_cross_lr_mid'), 8)
    return (
        "━━ وضعیت بیت‌کوین | 1h ━━\n"
        f"آخرین تقاطع RSI: {elapsed_duration(btc.get('btc_rsi_cross_time'), now)} قبل"
        f" | محل تقاطع: {cross_position} (قیمت {cross_price} / محور {cross_mid})\n"
        f"وضعیت فعلی دو خط RSI: RSI {_display_number(btc.get('btc_rsi_value'), 2)} در برابر Signal {_display_number(btc.get('btc_rsi_signal'), 2)}؛ {btc.get('btc_rsi_relation', btc.get('btc_rsi_direction', 'نامشخص'))}\n"
        f"موقعیت آخرین کندل بسته‌شده 1h: قیمت {_display_number(btc.get('btc_last_close'), 8)} در برابر خط میانی LogReg {_display_number(btc.get('btc_last_close_lr_mid'), 8)}؛ {btc.get('btc_last_close_axis_position', 'نامشخص')}\n"
        f"شیب محور میانی LogReg: {slope_text}\n"
        f"━━ MACD بیت‌کوین | 1h ━━\n"
        f"MACD: {_display_number(btc.get('btc_macd_value'), 8)} | Signal: {_display_number(btc.get('btc_macd_signal'), 8)}؛ {btc.get('btc_macd_relation', 'نامشخص')}\n"
        f"هیستوگرام: {_display_number(btc.get('btc_macd_hist'), 8)} ({btc.get('btc_macd_zero_position', 'نامشخص')})"
        + (
            f" | تغییر نسبت به کندل قبل: {float(btc['btc_macd_hist_slope']):+.8g}"
            if isinstance(btc.get('btc_macd_hist_slope'), (int, float))
            and np.isfinite(float(btc['btc_macd_hist_slope'])) else ""
        )
    )

async def send_btc_status(session, state=None):
    """Send a fresh BTC 1h context report followed by the standard BTC chart."""
    btc_frame = await candles(session, "PF_XBTUSD", "1h", LOOKBACK + 35)
    btc_closed = closed_candles(btc_frame, 3600)
    btc_data = (
        indicators(btc_closed)
        if btc_closed is not None and len(btc_closed) >= LOOKBACK else None
    )
    try:
        btc_ratings = await fetch_local_technical_ratings(session, ["PF_XBTUSD"], candles, closed_candles, asyncio.Semaphore(6))
    except Exception as exc:
        logging.warning("BTC Technical Rating unavailable for manual status: %s", exc)
        btc_ratings = {}
    context = build_btc_signal_context(
        btc_data, btc_ratings.get("PF_XBTUSD", {})
    )
    message = (
        "₿ آخرین وضعیت بیت‌کوین | PF_XBTUSD\n"
        + format_btc_signal_context(context)
        + "\nTechnical Rating بیت‌کوین (5m، 15m، 30m، 1h، 4h، 1d): "
        + " ".join(
            technical_rating_dot((context.get("btc_technical_ratings_all") or {}).get(tf))
            for tf in ("5m", "15m", "30m", "1h", "4h", "1d")
        )
    )
    delivered = await telegram(
        session, message,
        report_menu_keyboard([
            item.get("symbol") for item in load_candidates().get("candidates", [])
            if item.get("symbol")
        ]),
    )
    if not delivered:
        raise RuntimeError("ارسال گزارش وضعیت بیت‌کوین در تلگرام ناموفق بود.")
    await send_chart(session, "PF_XBTUSD", state)
    return context


def format_signal_message(entry, btc_context=None, now=None):
    btc = btc_context or {}
    side = entry.get('side')
    side_label = 'BUY' if side == 'BUY' else 'SELL'
    ratings = entry.get('technical_ratings_all') or {}
    rating_text = ' '.join(technical_rating_dot(ratings.get(tf)) for tf in ('5m', '15m', '30m', '1h', '4h', '1d'))
    btc_ratings = btc.get('btc_technical_ratings_all') or {}
    btc_rating_text = ' '.join(technical_rating_dot(btc_ratings.get(tf)) for tf in ('5m', '15m', '30m', '1h', '4h', '1d'))
    zone_text = (f"{float(entry['zone_low']):.8g} تا {float(entry['zone_high']):.8g}"
                 if entry.get('zone_low') is not None and entry.get('zone_high') is not None else 'باکس حمایت/مقاومت در دسترس نیست')
    return (
        f'📣 سیگنال خودکار\n'
        f'{rating_text} | {entry.get("symbol", "?")} | ستاپ {side_label}\n'
        f'قیمت ورود: {float(entry["price"]):.8g}\n'
        f'حد ضرر: {float(entry["stop_loss"]):.8g}\n'
        f'فاصله استاپ: {float(entry["stop_distance_pct"]):.3f}%\n'
        f'اهرم محاسباتی: {float(entry["leverage"]):.2f}x (زیان مارجین در استاپ ≈ 30%)\n'
        f'حد سود تخمینی 24h: {float(entry["tp_24h"]):.8g}\n'
        f'نسبت سود به زیان: 1:{float(entry["risk_reward"]):.2f}\n'
        f'شیب علامت‌دار محور میانی LogReg یک‌ساعته: {float(entry["logreg_slope_pct"]):+.5f}%\n'
        f'باکس حمایت/مقاومت ۱۰ کندل 1h: {zone_text}\n'
        f'محور میانی LogReg: {float(entry["lr_mid"]):.8g}\n'
        f'موقعیت RSI 1h: RSI {float(entry["rsi_value"]):.2f} در برابر Signal {float(entry["rsi_signal"]):.2f}؛ {rsi_position_description(entry)}\n'
        f'تقاطع RSI 1h: قیمت کندل تقاطع {float(entry["rsi_cross_price"]):.8g} | محور همان کندل {float(entry["rsi_cross_lr_mid"]):.8g} | {entry["rsi_cross_axis_position"]}\n'
        f'تقاطع MACD 1h: {elapsed_duration(entry.get("macd_cross"), now)} قبل؛ محل تقاطع {entry.get("macd_cross_zero_position", "نامشخص")} (MACD { _display_number(entry.get("macd_cross_value"), 6)} / Signal {_display_number(entry.get("macd_cross_signal"), 6)})\n'
        f'موقعیت MACD 1h: شیب هیستوگرام {float(entry.get("macd_hist_slope", float("nan"))):+.6g}؛ {macd_position_description(entry)}\n'
        f'خستگی جهت‌دار 1h: {entry.get("hourly_fatigue_score", "ناموجود")}/100 | وضعیت: {entry.get("hourly_fatigue_status", "نامشخص")} | گروه شواهد: {entry.get("hourly_fatigue_evidence_groups", "ناموجود")}\n'
        f'زمان تهران: {tehran_now()}\n'
        'اهرم نظری است؛ کارمزد، فاندینگ، لغزش و سقف اهرم صرافی لحاظ نشده است.\n'
        f'مدت گذشته از تریگر 15m: {elapsed_duration(entry.get("trigger_15m"), now)}\n'
        f'مدت گذشته از تریگر 5m: {elapsed_duration(entry.get("trigger_5m"), now)}\n'
        f'مدت گذشته از تقاطع RSI یک‌ساعته ارز: {elapsed_duration(entry.get("rsi_cross"), now)}\n'
        f'{format_btc_signal_context(btc, now)}\nشش دایره Technical Rating بیت‌کوین (5m، 15m، 30m، 1h، 4h، 1d): {btc_rating_text}'
    )

def signal_already_sent(state, symbol, key, side=None, setup_time=None):
    """Deduplicate by the original RSI-cross setup, not the changing scan candle."""
    if state.get(symbol) == key or key in state.get("sent_signal_keys", []):
        return True
    if setup_time and side:
        stable_key = f"{symbol}:{side}:{setup_time}"
        if stable_key in state.get("sent_setup_keys", []):
            return True
        if any(
            isinstance(item, dict)
            and item.get("symbol") == symbol
            and item.get("side") == side
            and (item.get("setup_time") or item.get("rsi_cross")) == setup_time
            for item in state.get("saved_signals", [])
        ):
            return True
    return any(
        isinstance(item, dict) and item.get("signal_key") == key
        for item in state.get("saved_signals", [])
    )


def archive_signal(state, entry, key, btc_context=None):
    """Store an immutable copy of the exact trade plan and BTC context delivered."""
    history = state.setdefault("saved_signals", [])
    setup_time = entry.get("setup_time") or entry.get("rsi_cross")
    stable_key = (
        f"{entry.get('symbol')}:{entry.get('side')}:{setup_time}"
        if entry.get("symbol") and entry.get("side") and setup_time else None
    )
    if any(x.get("signal_key") == key for x in history):
        return False
    if stable_key and stable_key in state.setdefault("sent_setup_keys", []):
        return False
    saved = dict(entry)
    saved["btc_context"] = dict(btc_context or {})
    saved["created_at_tehran"] = tehran_now()
    saved["created_at_utc"] = datetime.now(timezone.utc).isoformat()
    saved["signal_key"] = key
    history.append(saved)
    keys = state.setdefault("sent_signal_keys", [])
    if key not in keys:
        keys.append(key)
    if stable_key:
        stable_keys = state.setdefault("sent_setup_keys", [])
        if stable_key not in stable_keys:
            stable_keys.append(stable_key)
    return True


def _saved_checkpoint_price(signal, hours):
    """Read an archived price checkpoint without deriving or fabricating missing data."""
    checks = signal.get("price_checks") or signal.get("checkpoints") or {}
    if isinstance(checks, dict):
        for key in (f"{hours}h", str(hours), f"{hours}_hour"):
            value = checks.get(key)
            if isinstance(value, dict):
                value = value.get("price")
            if value is not None:
                return value
    for key in (
        f"price_{hours}h", f"price_after_{hours}h",
        f"price_at_{hours}h", f"price_{hours}_hours",
    ):
        if signal.get(key) is not None:
            return signal[key]
    return None


def _saved_first_touch(signal):
    value = (
        signal.get("first_touch")
        or signal.get("first_touch_result")
        or signal.get("first_hit")
        or signal.get("first_result")
    )
    if isinstance(value, dict):
        value = value.get("type") or value.get("result") or value.get("status")
    normalized = str(value or "").strip().upper()
    if normalized in ("SL", "STOP", "STOP_LOSS", "STOPLOSS", "LOSS") or "🟥 SL" in normalized or normalized.startswith("SL "):
        return "🟥 SL (حد ضرر زودتر لمس شد)"
    if normalized in ("TP", "TAKE_PROFIT", "TAKEPROFIT", "PROFIT", "TARGET") or "🟩 TP" in normalized or normalized.startswith("TP "):
        return "🟩 TP (حد سود زودتر لمس شد)"
    return "⏳ هنوز هیچ‌کدام لمس نشده"


def _saved_signal_marker(signal):
    direction = "🟢🟢" if signal.get("side") == "BUY" else "🔴🔴"
    if any(signal.get(key) is True for key in (
        "daily_top10", "is_daily_top10", "daily_top10_member",
    )):
        direction += "🟣"
    return direction


def format_saved_signal(x, n=None, btc_fallback=None):
    """NEXUS-style compact archived-signal line; keep missing checkpoints as dashes."""
    checkpoints = []
    for hours, label in ((1, "۱ساعت"), (6, "۶ساعت"), (12, "۱۲ساعت"), (24, "۲۴ساعت")):
        value = _saved_checkpoint_price(x, hours)
        price = "—" if value is None else _display_number(value, 8).rstrip("0").rstrip(".")
        checkpoints.append(f"{label}: {price}")
    return (
        f"{_saved_signal_marker(x)} {x.get('symbol', '?')} | "
        f"صدور: {_display_number(x.get('price'), 8).rstrip('0').rstrip('.')} | "
        f"SL: {_display_number(x.get('stop_loss'), 8).rstrip('0').rstrip('.')} | "
        f"TP: {_display_number(x.get('tp_24h'), 10).rstrip('0').rstrip('.')} | "
        + " | ".join(checkpoints)
        + f" | اولین برخورد: {_saved_first_touch(x)}"
    )


def format_latest_saved_signal(signal):
    return (
        f"آخرین سیگنال ذخیره‌شده:\n"
        f"{_saved_signal_marker(signal)} {signal.get('symbol', '?')} | "
        f"SL: {_display_number(signal.get('stop_loss'), 8).rstrip('0').rstrip('.')} | "
        f"TP: {_display_number(signal.get('tp_24h'), 10).rstrip('0').rstrip('.')} | "
        f"نتیجه اولین برخورد: "
        f"{'🟩 TP' if '🟩 TP' in _saved_first_touch(signal) else '🟥 SL' if '🟥 SL' in _saved_first_touch(signal) else '⏳ باز'}"
    )


async def send_saved_signals(session, state):
    saved = state.get("saved_signals", [])
    snapshot = load_candidates()
    current = snapshot.get("candidates", [])
    current_symbols = [x.get("symbol") for x in current if x.get("symbol")]
    if not saved:
        delivered = await telegram(
            session, "🗂 هنوز سیگنالی ذخیره نشده است.",
            report_menu_keyboard(current_symbols),
        )
        if not delivered:
            raise RuntimeError("Saved-signal empty report was not delivered")
        return
    for start in range(0, len(saved), 12):
        batch = saved[start:start+12]
        batch_symbols = [
            item.get("symbol") for item in batch
            if isinstance(item, dict) and item.get("symbol")
        ]
        keyboard = report_menu_keyboard(list(dict.fromkeys(current_symbols + batch_symbols)))
        lines = [format_saved_signal(item) for item in batch]
        if start + len(batch) >= len(saved):
            lines.extend(["", format_latest_saved_signal(saved[-1])])
        delivered = await telegram(
            session, "\n".join(lines), keyboard,
        )
        if not delivered:
            raise RuntimeError(f"Saved-signal report batch {start//12 + 1} was not delivered")


def format_candidate_detail(candidate, snapshot):
    side = "🟢 BUY" if candidate.get("side") == "BUY" else "🔴 SELL"
    low, high = candidate.get("zone_low"), candidate.get("zone_high")
    zone = f"{float(low):.8g} تا {float(high):.8g}" if low is not None and high is not None else "باکس حمایت/مقاومت در دسترس نیست"
    live_price = f"{float(candidate['last_price']):.8g}" if candidate.get("last_price") is not None else "در دسترس نیست"
    ratings = candidate.get("technical_ratings_all") or {}
    rating_text = " ".join(
        f"{tf} {technical_rating_dot(ratings.get(tf))}"
        for tf in ("5m", "15m", "30m", "1h", "4h", "1d")
    )
    return (
        f"📊 جزئیات {candidate.get('symbol', '?')} | {side}\n"
        f"Technical Rating: {rating_text}\n"
        f"رتبه در فهرست: {candidate.get('rank', '?')} از {snapshot.get('count', len(snapshot.get('candidates', [])))}\n"
        f"امتیاز میانگین رتبه‌بندی: {float(candidate.get('average_score', 0)):.1f}/100\n"
        f"امتیاز نزدیکی به {'کف' if candidate.get('side') == 'BUY' else 'سقف'} ۲۴ساعت: {float(candidate.get('proximity_score', 0)):.1f}/100 | فاصله: {float(candidate.get('distance_from_24h_extreme_pct', candidate.get('distance_from_day_low_pct', 0))):.3f}%\n"
        f"امتیاز شیب LogReg: {float(candidate.get('slope_score', 0)):.1f}/100 | قدرت شیب جهت‌دار: {float(candidate.get('rank_score', 0)):.5f}% (شیب علامت‌دار: {float(candidate.get('logreg_slope_pct', 0)):.5f}%)\n"
        f"کف/سقف قیمت ۲۴ساعت: {float(candidate.get('day_low_24h', 0)):.8g} / {float(candidate.get('day_high_24h', 0)):.8g}\n"
        f"قیمت آخرین کندل بسته‌شده: {float(candidate.get('price', 0)):.8g}\n"
        f"قیمت زنده بازار: {live_price}\n"
        f"محور میانی LogReg: {float(candidate.get('lr_mid', 0)):.8g}\n"
        f"موقعیت RSI 1h: RSI {_display_number(candidate.get('rsi_value'), 2)} در برابر Signal {_display_number(candidate.get('rsi_signal'), 2)}؛ {rsi_position_description(candidate)}\n"
        f"تقاطع RSI: {candidate.get('rsi_cross', '?')} | قیمت تقاطع: {_display_number(candidate.get('rsi_cross_price'), 8)} | محور میانی همان لحظه: {_display_number(candidate.get('rsi_cross_lr_mid'), 8)} ({candidate.get('rsi_cross_axis_position', 'نامشخص')})\n"
        f"RSI/Signal لحظه تقاطع: {_display_number(candidate.get('rsi_cross_rsi'), 2)} / {_display_number(candidate.get('rsi_cross_signal'), 2)}\n"
        f"تقاطع MACD 1h: {elapsed_duration(candidate.get('macd_cross'))} قبل؛ محل تقاطع {candidate.get('macd_cross_zero_position', 'نامشخص')} (MACD {_display_number(candidate.get('macd_cross_value'), 6)} / Signal {_display_number(candidate.get('macd_cross_signal'), 6)})\n"
        f"موقعیت MACD 1h: شیب هیستوگرام {_display_number(candidate.get('macd_hist_slope'), 6)}؛ {macd_position_description(candidate)}\n"
        f"باکس حمایت/مقاومت ۱۰ کندل 1h: {zone}\n"
        f"نمایش باکس تا: {candidate.get('zone_valid_until', 'نامشخص')} | اعتبار ورود تا: {candidate.get('signal_valid_until', 'نامشخص')}\n"
        f"{format_btc_signal_context(snapshot.get('btc_context') or {})}\n"
        f"آخرین ذخیره فهرست: {snapshot.get('updated_at_tehran', 'نامشخص')} تهران"
    )


async def handle_asset_callback(session, state, symbol):
    """NEXUS-style lazy detail action: read the saved top-10 row, then send its chart."""
    if not symbol.startswith("PF_") or len(symbol) > 32:
        await telegram(session, "⚠️ شناسه ارز معتبر نیست.")
        return
    snapshot = load_candidates()
    candidates = snapshot.get("candidates", [])
    candidate = next((item for item in candidates
                      if item.get("symbol") == symbol and candidate_report_eligible(item)), None)
    if candidate is not None:
        await telegram(session, format_candidate_detail(candidate, snapshot), report_menu_keyboard([symbol]))
    else:
        archived = next((
            item for item in state.get("saved_signals", [])
            if isinstance(item, dict) and item.get("symbol") == symbol
        ), None)
        if archived is None:
            await telegram(session, f"ℹ️ {symbol} از فهرست فعلی خارج شده است؛ تصویر بر اساس داده‌های جاری بازار ارسال می‌شود.")
        else:
            await telegram(session, format_saved_signal(archived, 1, snapshot.get("btc_context") or {}), report_menu_keyboard([symbol]))
    try:
        await send_chart(session, symbol, state)
    except Exception as exc:
        await telegram(session, f"⚠️ ساخت تصویر {symbol} ناموفق بود: {type(exc).__name__}: {str(exc)[:250]}")


async def handle_report_callback(session, state, action):
    if action == "basket":
        snap = load_candidates()
        basket = build_signal_basket(snap.get("candidates", []), snap.get("reserve_candidates", []))
        symbols = [x.get("symbol") for x in basket]
        await telegram(session, format_basket_report(snap), report_menu_keyboard(symbols))
    elif action == "top10":
        snap = load_candidates()
        symbols = [x.get("symbol") for x in snap.get("candidates", []) if x.get("symbol")]
        await telegram(session, format_candidate_report(snap), report_menu_keyboard(symbols))
    elif action == "filters":
        snap = load_candidates()
        symbols = [x.get("symbol") for x in snap.get("candidates", []) if x.get("symbol")]
        await telegram(session, format_filter_report(snap), report_menu_keyboard(symbols))
    elif action == "signals":
        await send_saved_signals(session, state)
    elif action == "clear":
        keyboard = {"inline_keyboard": [
            [{"text": "بله، پاک شود", "callback_data": "report|clear_yes"},
             {"text": "انصراف", "callback_data": "report|clear_no"}],
            [{"text": "🏆 ده ارز برتر", "callback_data": "report|top10"},
             {"text": "🗂 سیگنال‌های ذخیره‌شده", "callback_data": "report|signals"}],
            [{"text": "🧹 پاک کردن سیگنال‌های ذخیره‌شده", "callback_data": "report|clear"}],
        ]}
        await telegram(session, "⚠️ آیا تمام سوابق سیگنال‌های ذخیره‌شده پاک شوند؟ فهرست ده ارز و ستاپ‌های فعال حفظ می‌شوند.", keyboard)
    elif action == "clear_yes":
        removed = len(state.get("saved_signals", []))
        state["saved_signals"] = []
        await telegram(session, f"✅ سوابق {removed} سیگنال پاک شد. فهرست ده ارز و ستاپ‌های فعال حفظ شدند.", report_menu_keyboard())
    elif action == "clear_no":
        await telegram(session, "عملیات پاک کردن لغو شد.", report_menu_keyboard())


async def scan_hourly_symbol(session, sem, symbol, state, market_prices=None, technical_ratings=None):
    async with sem:
        try:
            frame = await candles(session, symbol, "1h", LOOKBACK + 35)
            if frame is None:
                return None
            closed = closed_candles(frame, 3600)
            if closed is None or len(closed) < LOOKBACK:
                return None
            d = indicators(closed)
            if d.empty or not np.isfinite(pd.to_numeric(pd.Series([d.lr_slope_pct.iloc[-1]]), errors="coerce").iloc[0]):
                return None
            rating = (technical_ratings or {}).get(symbol, {})
            state.setdefault("filter_diagnostics", {})[symbol] = hourly_filter_diagnostic(d, rating)
            # Keep the 1h close for signal math; use the live ticker only for zone eligibility.
            current_price = (
                (market_prices or {}).get(symbol)
                if market_prices is not None else float(closed.close.iloc[-1])
            )
            current_slope = float(d.lr_slope_pct.iloc[-1])
            # One-time migration of older SMC/pivot boxes to the fixed 10x1h candle box.
            prior = state.setdefault("active_setups", {}).get(symbol)
            if prior and not str(prior.get("zone_source", "")).startswith("last_10x1h_"):
                refreshed_zone = build_price_zone(closed, prior.get("side"), float(d.lr_mid.iloc[-1]))
                if refreshed_zone:
                    prior.update(refreshed_zone)
                    prior["box_created_at"] = refreshed_zone["zone_created_at"]
            detected = detect_hourly(closed, d)
            setup = update_active_setups(
                state, detected, symbol, current_price, current_slope,
                require_rsi=False, require_macd=False,
            )
            if not setup or not setup.get("eligible"):
                return None
            # Keep the RSI-cross setup for three hours even before a box touch.
            # Afterwards require a live box touch and both directional triggers
            # on closed 15m/5m candles before it can remain in the ranked universe.
            cross_age = setup_timestamp_age_hours(setup.get("setup_time"))
            if cross_age >= 3.0:
                if not setup.get("in_zone"):
                    return None
                # On the later return to the fixed 1h box, re-check the same
                # two-closed-bar histogram-tip slope and current RSI line order.
                # This is separate from, and does not alter, the 15m/5m triggers.
                if not hourly_box_reentry_matches_side(setup, d):
                    return None
                try:
                    frame15 = await candles(session, symbol, "15m", 100)
                    trigger_now = pd.Timestamp.now(tz="UTC")
                    if not trigger_15m(frame15, setup.get("side"), rsi_cross_time=setup.get("rsi_cross")):
                        return None
                    frame5 = await candles(session, symbol, "5m", 100)
                    frame5 = closed_candles(frame5, 5 * 60, pd.Timestamp.now(tz="UTC"))
                    if not trigger_5m(frame5, setup.get("side")):
                        return None
                except Exception as exc:
                    logging.warning("%s retained setup box-trigger check failed: %s", symbol, exc)
                    return None
            # Technical Rating is report-only: retain its value and diagnostic
            # classification, but never use it to include/exclude a candidate.
            rating_1h = rating.get("ratings", {}).get("1h")
            setup["technical_rating_1h"] = rating_1h
            setup["technical_ratings_all"] = dict(rating.get("ratings", {}))
            setup["technical_rating_source"] = rating.get("source", "Kraken OHLCV local 26-vote")
            setup["technical_rating_status"] = rating.get("status", "unavailable")
            # Backfill cross-candle values for setups created before those report
            # fields existed; recover only from the exact stored closed-candle timestamp.
            if setup.get("rsi_cross") and not setup.get("rsi_cross_price"):
                setup.update(cross_snapshot_from_indicators(
                    d, setup.get("side"), setup.get("rsi_cross")
                ))
            # Refresh live oscillator values for display only. The original
            # qualifying RSI cross and MACD histogram-tip evidence remain immutable;
            # a later oscillator wiggle must not erase the stored support/resistance box.
            live_rsi = indicator_line_snapshot(d)
            for field in ("rsi_value", "rsi_signal", "macd_value", "macd_signal"):
                if live_rsi.get(field) is not None:
                    setup[field] = live_rsi[field]
            # Compare BUYs with the 24h low and SELLs with the 24h high,
            # using the last 24 CLOSED 1h candles and the live market price.
            day_window = closed.iloc[-24:]
            day_low = float(day_window.low.astype(float).min())
            day_high = float(day_window.high.astype(float).max())
            if (current_price is None or not np.isfinite(float(current_price))
                    or float(current_price) <= 0 or day_low <= 0 or day_high <= 0):
                return None
            side = setup.get("side")
            # Report the exact NEXUS SMC 1H fatigue score for this candidate.
            # It is informational in top-10; the signal stage rechecks and blocks it.
            fatigue_report = evaluate_hourly_fatigue(
                closed.reset_index().to_dict("records"),
                "bullish" if side == "BUY" else "bearish",
            )
            setup["hourly_fatigue_score"] = fatigue_report.get("score")
            setup["hourly_fatigue_status"] = fatigue_report.get("status", "unknown")
            if not hourly_fatigue_allows_candidate(fatigue_report):
                logging.info("%s %s candidate rejected: 1h fatigue status=%s",
                             symbol, side, fatigue_report.get("status", "unknown"))
                return None
            setup["hourly_fatigue_reason"] = fatigue_report.get("reason")
            setup["hourly_fatigue_evidence_groups"] = fatigue_report.get("evidence_group_count")
            if fatigue_report.get("status") == "unknown":
                logging.warning("%s %s 1h fatigue unknown: %s (closed_candles=%d)",
                                symbol, side, fatigue_report.get("reason"), len(closed))
            # Convert signed LogReg slope into directional strength: positive BUY
            # slope, or increasingly negative SELL slope, earns a higher score.
            directional_slope = current_slope if side == "BUY" else -current_slope
            if not np.isfinite(directional_slope) or directional_slope <= 0:
                return None
            # Set the live signed LogReg slope before the final eligibility gate:
            # the fixed RSI-cross evidence is checked against this current slope.
            setup["logreg_slope_pct"] = float(current_slope)
            # Ranking uses immutable discovery RSI/MACD evidence plus the
            # still-aligned live LogReg slope; later oscillator wiggles do not erase the box.
            if not candidate_report_eligible(setup):
                return None
            setup["rank_score"] = float(directional_slope)
            reference_24h = day_low if side == "BUY" else day_high
            distance_from_extreme_pct = (
                max(0.0, (float(current_price) - day_low) / day_low * 100.0)
                if side == "BUY"
                else max(0.0, (day_high - float(current_price)) / day_high * 100.0)
            )
            setup["day_low_24h"] = day_low
            setup["day_high_24h"] = day_high
            setup["reference_24h_price"] = reference_24h
            setup["distance_from_24h_extreme_pct"] = distance_from_extreme_pct
            # Keep the legacy field populated for older report consumers.
            setup["distance_from_day_low_pct"] = distance_from_extreme_pct
            return {**setup, "symbol": symbol}
        except Exception as exc:
            logging.warning("1h %s: %s", symbol, exc)
            return None


def calculate_trade_plan(side, entry, hourly_last10, logreg_upper=None, logreg_lower=None):
    """Calculate SL, 24h directional channel-slope TP and 30%-margin-loss leverage independently."""
    result = {
        "stop_loss": None, "stop_status": "حد ضرر نامعتبر است",
        "tp_24h": None, "tp_change_pct": None, "tp_status": "حد سود نامعتبر است",
        "leverage": None, "leverage_status": "اهرم قابل محاسبه نیست",
        "stop_distance_pct": None, "risk_reward": None,
        "stop_reference": "lowest_10x1h" if side == "BUY" else "highest_10x1h",
    }
    try:
        entry_value = float(entry)
    except (TypeError, ValueError, OverflowError):
        entry_value = float("nan")

    risk = None
    if side in ("BUY", "SELL") and np.isfinite(entry_value) and entry_value > 0:
        try:
            if hourly_last10 is None or len(hourly_last10) != 10:
                raise ValueError("ten closed 1h candles unavailable")
            levels = [
                float(row["low"] if side == "BUY" else row["high"])
                for row in hourly_last10
            ]
            if not all(np.isfinite(level) and level > 0 for level in levels):
                raise ValueError("invalid 1h high/low")
            stop = min(levels) if side == "BUY" else max(levels)
            risk_value = entry_value - stop if side == "BUY" else stop - entry_value
            if not np.isfinite(risk_value) or risk_value <= 0:
                raise ValueError("stop is not beyond entry")
            risk = risk_value
            risk_fraction = risk / entry_value
            result.update({
                "stop_loss": stop, "stop_status": "معتبر",
                "stop_distance_pct": risk_fraction * 100.0,
                "leverage": 0.30 / risk_fraction,
                "leverage_status": "محاسبه شد؛ زیان نظری مارجین در استاپ ≈ ۳۰٪",
            })
        except (KeyError, TypeError, ValueError, OverflowError):
            pass

    try:
        if side not in ("BUY", "SELL") or not np.isfinite(entry_value) or entry_value <= 0:
            raise ValueError("invalid signal direction or entry")
        upper = np.asarray(logreg_upper, dtype=float)
        lower = np.asarray(logreg_lower, dtype=float)
        if upper.ndim != 1 or lower.ndim != 1 or len(upper) != len(lower) or len(upper) < 25:
            raise ValueError("300-candle LogReg channel unavailable")
        if not (np.isfinite(upper).all() and np.isfinite(lower).all()):
            raise ValueError("invalid LogReg channel values")
        if np.any(upper <= 0) or np.any(lower <= 0) or np.any(upper <= lower):
            raise ValueError("invalid LogReg upper/lower channel")
        best_distance = None
        best_change_pct = None
        # Exactly 24 one-hour candle intervals. First select the pair with
        # the greatest absolute price distance, then express that pair's slope
        # as a percentage of its starting boundary price.
        for start_index in range(len(upper) - 24):
            first = float(lower[start_index] if side == "BUY" else upper[start_index])
            second = float(upper[start_index + 24] if side == "BUY" else lower[start_index + 24])
            if first <= 0 or second <= 0:
                continue
            distance = second - first if side == "BUY" else first - second
            change_pct = (
                (second / first - 1.0) * 100.0
                if side == "BUY"
                else (second / first - 1.0) * 100.0
            )
            if np.isfinite(distance) and distance > 0 and np.isfinite(change_pct):
                if best_distance is None or distance > best_distance:
                    best_distance = float(distance)
                    best_change_pct = float(change_pct)
        if best_change_pct is None:
            raise ValueError("no valid 24h directional channel slope")
        signed_change_pct = best_change_pct if side == "BUY" else -best_change_pct
        target = entry_value * (1.0 + signed_change_pct / 100.0)
        if not np.isfinite(target) or target <= 0:
            raise ValueError("invalid target price")
        result.update({
            "tp_24h": float(target),
            "tp_change_pct": float(signed_change_pct),
            "tp_status": "معتبر",
        })
        if risk is not None and risk > 0:
            reward = target - entry_value if side == "BUY" else entry_value - target
            result["risk_reward"] = reward / risk
    except (TypeError, ValueError, OverflowError, FloatingPointError):
        pass
    return result


async def check_entry(session, sem, candidate, market_prices=None):
    symbol, side = candidate["symbol"], candidate["side"]
    async with sem:
        try:
            frame1, frame15 = await asyncio.gather(
                candles(session, symbol, "1h", LOOKBACK + 35),
                candles(session, symbol, "15m", 100),
            )
            now = pd.Timestamp.now(tz="UTC")
            frame1 = closed_candles(frame1, 60 * 60, now)
            if frame1 is None or len(frame1) < 10:
                return None
            # Preserve the actual latest CLOSED candle. Dropping NaN rows here
            # would silently backfill RSI/MACD confirmation from an older candle.
            latest_lr = indicators(frame1)
            if latest_lr.empty:
                return None
            latest_row = latest_lr.iloc[-1]
            required_latest = ("lr_mid", "lr_slope_pct", "rsi_sig", "macd_sig")
            if any(
                col not in latest_row or not np.isfinite(float(latest_row[col]))
                for col in required_latest
            ):
                return None
            # NEXUS SMC directional fatigue guard: closed 1h candles only.
            # Unknown fatigue data fails closed so no unchecked signal is emitted.
            fatigue = evaluate_hourly_fatigue(
                frame1.reset_index().to_dict("records"),
                "bullish" if side == "BUY" else "bearish",
            )
            if not hourly_fatigue_allows_candidate(fatigue):
                logging.info("%s %s entry rejected: 1h fatigue status=%s (%s)",
                             symbol, side, fatigue.get("status", "unknown"), fatigue.get("reason"))
                return None
            # Recheck the original 1h RSI crossover candle against its own LogReg
            # midline. BUY must have crossed below it; SELL must have crossed above it.
            if not rsi_cross_axis_matches_side(candidate):
                logging.info(
                    "%s %s entry rejected: 1h RSI crossover candle is missing or on the wrong LogReg side",
                    symbol, side,
                )
                return None
            # Recheck the signed 1h LogReg slope at signal time. The stored
            # RSI-cross/MACD discovery event remains valid while its fixed box lives;
            # a later oscillator-line recross does not erase a return-to-box setup.
            signal_indicators = indicator_line_snapshot(latest_lr)
            latest_slope = float(latest_lr.lr_slope_pct.iloc[-1])
            if not np.isfinite(latest_slope) or (
                latest_slope <= 0 if side == "BUY" else latest_slope >= 0
            ):
                logging.info("%s %s entry rejected: 1h LogReg slope no longer aligned", symbol, side)
                return None
            t15 = trigger_15m(frame15, side, rsi_cross_time=candidate.get("rsi_cross"))
            if not t15:
                return None
            frame5 = await candles(session, symbol, "5m", 100)
            frame5 = closed_candles(frame5, 5 * 60, pd.Timestamp.now(tz="UTC"))
            t5 = trigger_5m(frame5, side)
            if not t5:
                return None
            # Entry and zone eligibility use the fresh live Kraken ticker snapshot,
            # never the last completed 10m candle close.
            live_entry = (market_prices or {}).get(symbol)
            if live_entry is None or not np.isfinite(float(live_entry)) or float(live_entry) <= 0:
                logging.info("%s %s entry rejected: live market price unavailable", symbol, side)
                return None
            entry = float(live_entry)
            # The live price must have touched the stored 10x1h support/resistance box;
            # both touch and entry trigger must occur within 24h of box creation.
            if not entry_zone_allowed(candidate, entry, now):
                return None
            signal_lr_mid = float(latest_lr.lr_mid.iloc[-1])
            last10 = frame1.iloc[-10:].to_dict("records")
            logreg_upper, logreg_lower = logreg_channel_bounds(frame1)
            # TP is based only on the steepest 24h connector between opposite
            # LogReg channel boundaries; the middle line is not used.
            plan = calculate_trade_plan(side, entry, last10, logreg_upper, logreg_lower)
            if plan.get("stop_status") != "معتبر":
                logging.info("%s: signal continues with invalid stop metadata", symbol)
            if plan.get("tp_status") != "معتبر":
                logging.info("%s: signal continues with invalid 24h LogReg target metadata", symbol)
            if plan.get("leverage") is None:
                logging.info("%s: signal continues without a calculable leverage", symbol)
            return {
                "symbol": symbol, "side": side, "hour_candle": candidate["hour_candle"],
                "rank_score": candidate["rank_score"], "logreg_slope_pct": latest_slope,
                "price": entry, **signal_indicators,
                "hourly_fatigue_score": fatigue.get("score"),
                "hourly_fatigue_status": fatigue.get("status"),
                "hourly_fatigue_reason": fatigue.get("reason"),
                "hourly_fatigue_evidence_groups": fatigue.get("evidence_group_count"),
                "technical_ratings_all": candidate.get("technical_ratings_all", {}),
                "macd_setup_value": candidate.get("macd_setup_value", candidate.get("macd_value")),
                "macd_setup_signal": candidate.get("macd_setup_signal", candidate.get("macd_signal")),
                "macd_setup_hist_slope": candidate.get("macd_setup_hist_slope", candidate.get("macd_hist_slope")),
                "macd_cross": candidate.get("macd_cross"),
                "macd_cross_value": candidate.get("macd_cross_value"),
                "macd_cross_signal": candidate.get("macd_cross_signal"),
                "macd_cross_zero_position": candidate.get("macd_cross_zero_position"),
                "lr_mid": signal_lr_mid, "trigger_15m": t15, "trigger_5m": t5,
                "rsi_cross": candidate.get("rsi_cross"),
                "rsi_cross_price": candidate.get("rsi_cross_price"),
                "rsi_cross_lr_mid": candidate.get("rsi_cross_lr_mid"),
                "rsi_cross_axis_position": candidate.get("rsi_cross_axis_position"),
                "zone_low": candidate.get("zone_low"), "zone_high": candidate.get("zone_high"),
                "zone_source": candidate.get("zone_source", "unavailable_during_grace"),                "setup_time": candidate.get("setup_time"), "margin_loss_pct": 30.0, **plan,
            }
        except Exception as exc:
            logging.warning("Entry trigger %s: %s", symbol, exc)
            return None


def chart_keyboard(symbols):
    rows = []
    for i in range(0, len(symbols), 2):
        rows.append([{"text": f"📊 {s.replace('PF_', '')}", "callback_data": f"chart|{s}"} for s in symbols[i:i+2]])
    return {"inline_keyboard": rows}


async def send_chart(session, symbol, state=None):
    h1, m30, m15, btc = await asyncio.gather(
        candles(session, symbol, "1h", 480), candles(session, symbol, "30m", 480),
        candles(session, symbol, "15m", 480), candles(session, "PF_XBTUSD", "1h", 480))
    now = pd.Timestamp.now(tz="UTC")
    def rows(frame, seconds):
        frame = closed_candles(frame, seconds, now)
        if frame is None: return []
        data = frame.reset_index()
        data["time"] = data["time"].astype("int64") // 10**6
        return data.to_dict("records")
    active = (state if state is not None else load_state()).get("active_setups", {}).get(symbol, {})
    zone = None
    if active.get("zone_low") is not None and active.get("zone_high") is not None:
        zone = {
            "side": active.get("side"), "low": float(active["zone_low"]),
            "high": float(active["zone_high"]), "source": active.get("zone_source", "last_10x1h"),
            "created_at": active.get("box_created_at") or active.get("zone_created_at"),
            "valid_until": active.get("zone_valid_until", "34h from box creation"),
        }
    png = render_chart(symbol, rows(h1,3600), rows(m30,1800), rows(m15,900), rows(btc,3600), zone=zone)
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    form = aiohttp.FormData()
    form.add_field("chat_id", chat); form.add_field("caption", f"نمودار درخواستی | {symbol}")
    form.add_field("photo", png, filename=f"{symbol}.png", content_type="image/png")
    current_symbols = [x.get("symbol") for x in load_candidates().get("candidates", []) if x.get("symbol")]
    form.add_field("reply_markup", json.dumps(report_menu_keyboard(current_symbols), ensure_ascii=False))
    async with session.post(f"https://api.telegram.org/bot{token}/sendPhoto", data=form,
                            timeout=aiohttp.ClientTimeout(total=90)) as response:
        response.raise_for_status()
        result = await response.json()
        if not result.get("ok"): raise RuntimeError(f"Telegram sendPhoto failed: {result}")


async def process_telegram_callbacks(session, state):
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), str(os.getenv("TELEGRAM_CHAT_ID", ""))
    if not token or not chat:
        return
    try:
        data = await get_json(
            session, f"https://api.telegram.org/bot{token}/getUpdates",
            {"offset": int(state.get("telegram_offset", 0)), "timeout": 0,
             "allowed_updates": '["message","callback_query"]'}
        )
        for update in sorted(data.get("result", []), key=lambda x: x.get("update_id", 0)):
            state["telegram_offset"] = int(update["update_id"]) + 1
            callback = update.get("callback_query")
            if callback:
                message = callback.get("message") or {}
                if str((message.get("chat") or {}).get("id", "")) != chat:
                    continue
                async with session.post(
                    f"https://api.telegram.org/bot{token}/answerCallbackQuery",
                    json={"callback_query_id": callback.get("id"), "text": "درخواست دریافت شد."},
                    timeout=20
                ) as response:
                    response.raise_for_status()
                action = str(callback.get("data") or "")
                if action.startswith("asset|"):
                    symbol = action.split("|", 1)[1]
                    await handle_asset_callback(session, state, symbol)
                elif action.startswith("chart|"):
                    # Backward compatibility for already-delivered chart buttons.
                    symbol = action.split("|", 1)[1]
                    if symbol.startswith("PF_"):
                        try:
                            await send_chart(session, symbol, state)
                        except Exception as exc:
                            await telegram(session, f"⚠️ ساخت تصویر {symbol} ناموفق بود: {type(exc).__name__}: {str(exc)[:250]}")
                elif action.startswith("report|"):
                    await handle_report_callback(session, state, action.split("|", 1)[1])
                continue

    except Exception as exc:
        logging.warning("Telegram update polling failed: %s", exc)

async def dispatch_scanner_successor(session):
    token = os.getenv("GITHUB_TOKEN")
    repository = os.getenv("GITHUB_REPOSITORY")
    if not token or not repository:
        logging.error("Cannot chain scanner run: GITHUB_TOKEN or GITHUB_REPOSITORY is missing.")
        return False
    url = f"https://api.github.com/repos/{repository}/actions/workflows/scanner.yml/dispatches"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    for attempt in range(5):
        try:
            async with session.post(
                url, json={"ref": "main"}, headers=headers,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as response:
                if response.status in (201, 204):
                    logging.info("Next continuous scanner run dispatched.")
                    return True
                body = await response.text()
                raise RuntimeError(f"GitHub dispatch HTTP {response.status}: {body[:300]}")
        except Exception as exc:
            logging.warning("Scanner successor dispatch attempt %d/5 failed: %s", attempt + 1, exc)
            if attempt < 4:
                await asyncio.sleep(min(30, 2 ** (attempt + 1)))
    logging.error("Scanner successor was not dispatched; guardian will recover it.")
    return False


def tehran_now():
    return datetime.now(timezone.utc).astimezone(TEHRAN).strftime("%Y-%m-%d %H:%M:%S")


async def main():
    connector = aiohttp.TCPConnector(limit=WORKERS)
    runtime = max(60, int(os.getenv("SCAN_RUNTIME_SECONDS", "210")))
    deadline = time.monotonic() + runtime
    async with aiohttp.ClientSession(connector=connector) as session:
        symbols = await instruments(session)
        logging.info("Loaded %d active PF futures contracts", len(symbols))
        state = load_state()
        # Telegram polling is owned by the independent long-poll listener workflow.
        # The scanner only publishes snapshots and signal reports; it never competes for getUpdates.
        sem = asyncio.Semaphore(WORKERS)
        cycle = 0
        last_top10_publish = 0.0
        last_state_publish = 0.0
        last_top10_signature = None
        while time.monotonic() < deadline:
            cycle += 1
            # The active PF futures universe is loaded once above; every symbol is scanned each cycle.
            logging.info("Cycle %d: scanning all %d active PF futures contracts for 1h crosses", cycle, len(symbols))
            market_prices = await current_market_prices(session)
            logging.info("Received live prices for %d/%d PF contracts", len(market_prices), len(symbols))
            ratings = await fetch_local_technical_ratings(session, symbols, candles, closed_candles, sem, timeframes=("1h",))
            rating_ok = sum(1 for x in ratings.values() if x.get("ratings", {}).get("1h") is not None)
            logging.info("Kraken local Technical Rating 1h available: %d/%d", rating_ok, len(symbols))
            btc_hourly = None
            try:
                btc_frame = await candles(session, 'PF_XBTUSD', '1h', LOOKBACK + 35)
                btc_closed = closed_candles(btc_frame, 3600)
                btc_data = indicators(btc_closed) if btc_closed is not None and len(btc_closed) >= LOOKBACK else None
                btc_hourly = build_btc_signal_context(btc_data, ratings.get('PF_XBTUSD', {}))
            except Exception as exc:
                logging.warning('BTC 1h signal context unavailable: %s', exc)
                btc_hourly = build_btc_signal_context(None, ratings.get('PF_XBTUSD', {}))
            state["filter_diagnostics"] = {}
            hourly = await asyncio.gather(*(
                scan_hourly_symbol(session, sem, s, state, market_prices, ratings) for s in symbols
            ))
            filter_summary = summarize_filter_diagnostics(state.get("filter_diagnostics", {}))
            for side in ("BUY", "SELL"):
                logging.info("1h FILTER %s: %s", side, json.dumps(filter_summary[side], ensure_ascii=False))
            # Rank the complete eligible universe once; only the first ten are displayed.
            # Former Top-10 members displaced by ranking may enter a separate signal-only reserve.
            ranked_all = rank_candidates(hourly, limit=max(1, len(hourly)))
            candidates = ranked_all[:TOP_N]
            reserve_candidates = update_top10_reserve(
                state, ranked_all, candidates
            )
            candidates = await refresh_candidate_triggers(session, sem, candidates)
            save_candidates._diagnostics = filter_summary
            save_candidates(candidates, btc_hourly, reserve_candidates=reserve_candidates)
            snapshot = load_candidates()
            snapshot_signature = "|".join(
                f"{c.get('symbol')}:{c.get('side')}:{c.get('setup_time')}:{c.get('zone_low')}:{c.get('zone_high')}"
                for c in candidates
            )
            publish_clock = time.monotonic()
            if snapshot_signature != last_top10_signature or publish_clock - last_top10_publish >= 300:
                try:
                    published = await publish_repo_json(
                        session, "top10.json", snapshot, "Refresh live top-10 scanner snapshot"
                    )
                    if published is not None:
                        last_top10_signature = snapshot_signature
                        last_top10_publish = time.monotonic()
                except Exception as exc:
                    logging.warning("Top-10 snapshot publish failed: %s", exc)
            # The latest top-10 snapshot is stored silently; the user requests its report from the Telegram button.
            signal_pool = list(candidates)
            signal_symbols = {item.get("symbol") for item in signal_pool}
            signal_pool.extend(
                item for item in reserve_candidates
                if item.get("symbol") not in signal_symbols
            )
            entries = await asyncio.gather(
                *(check_entry(session, sem, c, market_prices) for c in signal_pool)
            )
            daily_top10_symbols = {
                item.get("symbol") for item in candidates if item.get("symbol")
            }
            for entry in entries:
                if not entry:
                    continue
                # Preserve the daily Top-10 marker in the archived report metadata.
                entry["daily_top10"] = entry.get("symbol") in daily_top10_symbols
                setup_identity = entry.get("setup_time") or entry.get("rsi_cross") or entry["hour_candle"]
                key = f"{entry['symbol']}:{entry['side']}:{setup_identity}"
                if signal_already_sent(
                    state, entry["symbol"], key, entry["side"], setup_identity
                ):
                    continue
                message = format_signal_message(entry, btc_hourly)
                logging.info(message.replace("\n", " | "))
                signal_symbols = list(dict.fromkeys(
                    [x.get("symbol") for x in candidates if x.get("symbol")]
                    + [entry.get("symbol")]
                ))
                delivered = await telegram(session, message, report_menu_keyboard(signal_symbols))
                if delivered:
                    archive_signal(state, entry, key, btc_hourly)
                    state[entry["symbol"]] = key
                    save_state(state)
                    try:
                        published_state = await publish_repo_json(
                            session, "state.json", state, "Persist newly delivered scanner signal"
                        )
                        if published_state is not None:
                            state = published_state
                            save_state(state)
                            last_state_publish = time.monotonic()
                    except Exception as exc:
                        logging.warning("Signal state publish failed: %s", exc)
                    # Images are sent only when the user presses that asset's Telegram button.
            save_state(state)
            state_clock = time.monotonic()
            if state_clock - last_state_publish >= 300:
                try:
                    published_state = await publish_repo_json(
                        session, "state.json", state, "Refresh active scanner state and signal archive"
                    )
                    if published_state is not None:
                        state = published_state
                        save_state(state)
                        last_state_publish = time.monotonic()
                except Exception as exc:
                    logging.warning("Scanner state publish failed: %s", exc)
            remaining = deadline - time.monotonic()
            if remaining > 0:
                await asyncio.sleep(min(POLL_SECONDS, remaining))
        # Queue the next bounded GitHub Actions run before this runner exits.
        await dispatch_scanner_successor(session)



def trigger_mark(value):
    return "✓" if value else "✗"


def _percentile_scores(values, higher_is_better):
    """Map a metric to 0..100 percentile scores; tied values share their average rank."""
    count = len(values)
    if count <= 1:
        return [100.0] * count
    order = sorted(range(count), key=lambda i: values[i], reverse=higher_is_better)
    scores = [0.0] * count
    position = 0
    while position < count:
        end = position + 1
        value = values[order[position]]
        while end < count and values[order[end]] == value:
            end += 1
        average_rank = (position + end - 1) / 2.0
        score = 100.0 - 100.0 * average_rank / (count - 1)
        for offset in range(position, end):
            scores[order[offset]] = score
        position = end
    return scores



def rsi_position_matches_side(item):
    """Fail closed unless the latest closed 1h RSI lines agree with the setup side."""
    try:
        value = float(item["rsi_value"])
        signal = float(item["rsi_signal"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return False
    if not (np.isfinite(value) and np.isfinite(signal)):
        return False
    if side == "BUY":
        return value > signal
    if side == "SELL":
        return value < signal
    return False


def macd_position_matches_side(item):
    """Require only the connected last-two histogram-tip slope to match BUY/SELL."""
    side = item.get("side")
    try:
        slope = float(item.get("macd_setup_hist_slope", item.get("macd_hist_slope")))
    except (KeyError, TypeError, ValueError):
        return False
    if not np.isfinite(slope) or slope == 0:
        return False
    return slope > 0 if side == "BUY" else slope < 0 if side == "SELL" else False


def hourly_fatigue_allows_candidate(report):
    """Only a positively confirmed healthy 1h fatigue state may pass selection or signal checks."""
    return isinstance(report, dict) and report.get("status") == "healthy"


def hourly_box_reentry_matches_side(setup, hourly):
    """At the 1h box revisit, require live RSI ordering and the latest two histogram tips to align."""
    if not isinstance(setup, dict) or hourly is None or len(hourly) < 2:
        return False
    side = setup.get("side")
    if side not in ("BUY", "SELL") or "macd_hist" not in hourly:
        return False
    if not histogram_tip_slope_matches_side(hourly["macd_hist"].iloc[-2:].to_numpy(), side):
        return False
    live = indicator_line_snapshot(hourly)
    return rsi_position_matches_side({**setup, **live})


def rsi_cross_axis_matches_side(item):
    """Validate RSI at the exact RSI/Signal intersection against RSI 50 and signed LogReg slope."""
    try:
        rsi = float(item["rsi_cross_rsi"])
        slope = float(item["logreg_slope_pct"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return False
    if not np.isfinite(slope):
        return False
    rsi_ok = np.isfinite(rsi) and (
        rsi < 50 if side == "BUY" else rsi > 50 if side == "SELL" else False
    )
    candle_ok = False
    try:
        latest_close = float(item["price"])
        latest_mid = float(item["lr_mid"])
        if np.isfinite(latest_close) and np.isfinite(latest_mid):
            candle_ok = latest_close < latest_mid if side == "BUY" else latest_close > latest_mid if side == "SELL" else False
    except (KeyError, TypeError, ValueError):
        pass
    direction_ok = rsi_ok or candle_ok
    if side == "BUY":
        return direction_ok and slope > 0
    if side == "SELL":
        return direction_ok and slope < 0
    return False


def macd_cross_matches_side(item):
    """Validate the immutable MACD cross direction and its location relative to zero."""
    try:
        value = float(item["macd_cross_value"])
        signal = float(item["macd_cross_signal"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return False
    if not item.get("macd_cross") or not (np.isfinite(value) and np.isfinite(signal)):
        return False
    if side == "BUY":
        return value > signal and value < 0 and signal < 0
    if side == "SELL":
        return value < signal and value > 0 and signal > 0
    return False


def oscillator_positions_match_side(item):
    return rsi_position_matches_side(item) and macd_position_matches_side(item)


def candidate_report_eligible(item):
    """Keep a setup eligible from its confirmed RSI cross + 1h histogram-tip slope.
    Current oscillator movement does not erase the fixed box; the return-to-box
    stage separately rechecks live RSI ordering and the current two-tip slope.
    """
    if not isinstance(item, dict):
        return False
    if item.get("side") not in ("BUY", "SELL"):
        return False
    # Legacy snapshots have no immutable RSI-cross candle fields; keep their
    # previous strict live-oscillator validation during migration.
    rsi_discovery_fields = (
        "rsi_cross_price", "rsi_cross_lr_mid", "rsi_cross_rsi",
        "rsi_cross_signal", "logreg_slope_pct", "zone_low", "zone_high",
    )
    if any(item.get(field) is None for field in rsi_discovery_fields):
        return oscillator_positions_match_side(item)
    try:
        slope = float(item.get("logreg_slope_pct"))
        low, high = float(item.get("zone_low")), float(item.get("zone_high"))
    except (TypeError, ValueError):
        return False
    if not (np.isfinite(slope) and np.isfinite(low) and np.isfinite(high)
            and low > 0 and high > low):
        return False
    if item["side"] == "BUY" and slope <= 0:
        return False
    if item["side"] == "SELL" and slope >= 0:
        return False
    return (
        rsi_cross_axis_matches_side(item)
        and macd_position_matches_side(item)
    )


def macd_position_description(item):
    side = item.get("side")
    try:
        slope = float(item.get("macd_setup_hist_slope", item.get("macd_hist_slope")))
    except (KeyError, TypeError, ValueError):
        return "تأیید MACD نامشخص"
    if not np.isfinite(slope) or slope == 0:
        return "شیب خط اتصال دو نوک آخر هیستوگرام نامشخص یا صفر"
    histogram_text = "صعودی" if slope > 0 else "نزولی"
    aligned = (slope > 0 if side == "BUY" else slope < 0 if side == "SELL" else False)
    return f"شیب خط اتصال دو نوک آخر هیستوگرام {histogram_text} ({'همسو' if aligned else 'خلاف جهت'} {side})"


def rsi_position_description(item):
    """Build the displayed RSI relationship from numeric values, never stale text fields."""
    try:
        value = float(item["rsi_value"])
        signal = float(item["rsi_signal"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return "موقعیت RSI نامشخص"
    if not np.isfinite(value) or not np.isfinite(signal):
        return "موقعیت RSI نامشخص"
    relation = "RSI بالاتر از Signal" if value > signal else (
        "RSI پایین‌تر از Signal" if value < signal else "RSI برابر Signal"
    )
    if side in ("BUY", "SELL"):
        aligned = (value > signal) if side == "BUY" else (value < signal)
        return f"{relation} ({'همسو' if aligned else 'خلاف جهت'} {side})"
    return relation


def update_top10_reserve(state, ranked_all, current_top10, now=None):
    """Preserve displaced setups and their original three-hour / stage-two clocks."""
    now_value = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if now_value.tzinfo is None:
        now_value = now_value.tz_localize("UTC")
    now_value = now_value.tz_convert("UTC")
    now_text = now_value.isoformat()

    def same_setup(left, right):
        return (
            isinstance(left, dict) and isinstance(right, dict)
            and left.get("symbol") == right.get("symbol")
            and left.get("side") == right.get("side")
            and left.get("setup_time") == right.get("setup_time")
        )

    def timestamp(value):
        try:
            if value is None:
                return None
            parsed = pd.Timestamp(value)
            if pd.isna(parsed):
                return None
            if parsed.tzinfo is None:
                parsed = parsed.tz_localize("UTC")
            return parsed.tz_convert("UTC")
        except (TypeError, ValueError, OverflowError):
            return None

    def first_valid_timestamp(*values):
        for value in values:
            parsed = timestamp(value)
            if parsed is not None:
                return parsed
        return None

    def attach_lifecycle(item, previous=None):
        previous = previous if isinstance(previous, dict) else {}
        first_top10 = first_valid_timestamp(
            previous.get("last_top10_at"), item.get("last_top10_at")
        )
        if first_top10 is None:
            first_top10 = now_value
        reentry_at = first_valid_timestamp(
            previous.get("reentry_at"), item.get("reentry_at")
        )
        if reentry_at is not None and (now_value - reentry_at).total_seconds() >= 3 * 3600:
            reentry_at = None
        initial_active = (now_value - first_top10).total_seconds() < 3 * 3600
        stage2_active = (
            not initial_active and reentry_at is not None
            and (now_value - reentry_at).total_seconds() < 3 * 3600
        )
        phase = "initial" if initial_active else "stage2" if stage2_active else "stage2_waiting"
        item.update({
            "last_top10_at": first_top10.isoformat(),
            "reentry_at": reentry_at.isoformat() if reentry_at is not None else None,
            "stage2_last_in_zone": previous.get(
                "stage2_last_in_zone", item.get("stage2_last_in_zone", item.get("in_zone"))
            ),
            "stage2_return_seen": bool(previous.get(
                "stage2_return_seen", item.get("stage2_return_seen", False)
            )),
            "lifecycle_phase": phase,
            "signal_window_active": initial_active or stage2_active,
            "signal_window_start_at": (
                reentry_at.isoformat() if stage2_active
                else first_top10.isoformat() if initial_active else None
            ),
        })
        return item

    ranked_by_symbol = {
        item.get("symbol"): item for item in ranked_all
        if isinstance(item, dict) and item.get("symbol")
    }
    current_by_symbol = {
        item.get("symbol"): item for item in current_top10
        if isinstance(item, dict) and item.get("symbol")
    }
    previous_main = state.get("top10_members", [])
    previous_reserve = state.get("top10_reserve", [])
    previous_by_symbol = {
        item.get("symbol"): item for item in list(previous_main) + list(previous_reserve)
        if isinstance(item, dict) and item.get("symbol")
    }

    reserve_by_symbol = {}
    active_setups = state.get("active_setups", {})
    for previous in list(previous_main) + list(previous_reserve):
        if not isinstance(previous, dict):
            continue
        symbol = previous.get("symbol")
        if not symbol or symbol in current_by_symbol:
            continue
        latest = ranked_by_symbol.get(symbol)
        if latest is None:
            active = active_setups.get(symbol) if isinstance(active_setups, dict) else None
            if (
                isinstance(active, dict) and active.get("eligible")
                and same_setup(previous, active)
            ):
                latest = {**previous, **active, "symbol": symbol}
        if not latest or not same_setup(previous, latest):
            continue
        first_top10 = first_valid_timestamp(
            previous.get("last_top10_at"), latest.get("last_top10_at")
        )
        if first_top10 is None:
            continue
        reserve_item = attach_lifecycle(
            {**latest, "displaced_at": previous.get("displaced_at") or now_text},
            previous,
        )
        reserve_by_symbol[symbol] = reserve_item

    next_members = []
    for item in current_top10:
        symbol = item.get("symbol")
        previous = previous_by_symbol.get(symbol, {})
        if not same_setup(previous, item):
            previous = {}
        attach_lifecycle(item, previous)
        next_members.append({
            "symbol": symbol,
            "side": item.get("side"),
            "setup_time": item.get("setup_time"),
            "last_top10_at": item.get("last_top10_at"),
            "reentry_at": item.get("reentry_at"),
            "stage2_last_in_zone": item.get("stage2_last_in_zone"),
            "stage2_return_seen": item.get("stage2_return_seen", False),
        })

    reserve = sorted(
        reserve_by_symbol.values(),
        key=lambda item: item.get("last_top10_at") or "",
    )
    state["top10_members"] = next_members
    state["top10_reserve"] = reserve
    return reserve


def rank_candidates(items, limit=TOP_N):
    """Equal-weight ranking: BUY proximity to 24h low / SELL proximity to 24h high, plus directional slope."""
    valid = []
    for item in items:
        if not item:
            continue
        # The original RSI cross and MACD histogram-tip confirmation establish
        # the setup. Do not discard its fixed box when live oscillator lines move.
        if not candidate_report_eligible(item):
            continue
        distance = item.get("distance_from_24h_extreme_pct")
        if distance is None:
            # Backward compatibility for existing BUY-only snapshots/tests.
            distance = item.get("distance_from_day_low_pct")
        try:
            distance = float(distance)
            slope_strength = float(item.get("rank_score", 0) or 0)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(distance) or distance < 0 or not np.isfinite(slope_strength) or slope_strength <= 0:
            continue
        item["distance_from_24h_extreme_pct"] = distance
        valid.append(item)
    if not valid:
        return []
    proximity_scores = _percentile_scores(
        [float(x["distance_from_24h_extreme_pct"]) for x in valid],
        higher_is_better=False,
    )
    slope_scores = _percentile_scores(
        [float(x["rank_score"]) for x in valid],
        higher_is_better=True,
    )
    for item, proximity, slope in zip(valid, proximity_scores, slope_scores):
        item["proximity_score"] = proximity
        item["slope_score"] = slope
        item["average_score"] = (proximity + slope) / 2.0
    ranked = sorted(valid, key=lambda x: x["average_score"], reverse=True)[:limit]
    for rank, item in enumerate(ranked, 1):
        item["rank"] = rank
    return ranked


async def get_json(session, url, params=None):
    async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=20)) as response:
        response.raise_for_status()
        return await response.json()


async def instruments(session):
    data = await get_json(session, BASE + "/derivatives/api/v3/instruments")
    return sorted({
        item.get("symbol") for item in data.get("instruments", [])
        if item.get("symbol", "").startswith("PF_")
        and item.get("tradeable", True)
        and item.get("suspended", False) is False
    })


def ticker_market_price(ticker, now=None):
    """Use a fresh last fill; fall back to the live bid/ask midpoint or mark price."""
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    last = pd.to_numeric(ticker.get("last"), errors="coerce")
    stamp = pd.to_datetime(ticker.get("lastTime"), utc=True, errors="coerce")
    if pd.notna(last) and float(last) > 0 and pd.notna(stamp):
        age = (now.tz_convert("UTC") - stamp).total_seconds()
        if -30 <= age <= 120:
            return float(last)
    bid = pd.to_numeric(ticker.get("bid"), errors="coerce")
    ask = pd.to_numeric(ticker.get("ask"), errors="coerce")
    if pd.notna(bid) and pd.notna(ask) and 0 < float(bid) <= float(ask):
        return (float(bid) + float(ask)) / 2.0
    mark = pd.to_numeric(ticker.get("markPrice"), errors="coerce")
    return float(mark) if pd.notna(mark) and float(mark) > 0 else None


async def current_market_prices(session):
    """Fetch one batch of live Kraken Futures prices for all PF contracts."""
    try:
        data = await get_json(session, BASE + "/derivatives/api/v3/tickers")
    except Exception as exc:
        logging.warning("Live ticker snapshot unavailable: %s", exc)
        return {}
    prices = {}
    for ticker in data.get("tickers", []):
        symbol = str(ticker.get("symbol") or "").upper()
        if not symbol.startswith("PF_"):
            continue
        price = ticker_market_price(ticker)
        if price is not None:
            prices[symbol] = price
    return prices


async def candles(session, symbol, timeframe, count):
    data = await get_json(
        session, f"{BASE}/api/charts/v1/trade/{symbol}/{timeframe}", {"count": count}
    )
    rows = data.get("candles", [])
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    df = df.set_index("time").sort_index()
    for col in ("open", "high", "low", "close", "volume"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["close"])


async def telegram(session, message, reply_markup=None):
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:
        logging.warning("Telegram secrets are not configured; message not delivered.")
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": chat, "text": message}
    # Inline controls are attached to this message, so the latest bot message owns the buttons.
    payload["reply_markup"] = reply_markup or report_menu_keyboard()
    # Telegram can reset transient connections; never let a report outage stop Kraken scanning.
    for attempt in range(1, 4):
        try:
            async with session.post(url, json=payload, timeout=20) as response:
                response.raise_for_status()
                result = await response.json()
                if not result.get("ok"):
                    logging.warning("Telegram rejected message: %s", result)
                    return False
                return True
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            logging.warning("Telegram send attempt %d/3 failed: %s", attempt, exc)
            if attempt < 3:
                await asyncio.sleep(attempt)
    return False


def load_state():
    try:
        state = json.loads(STATE.read_text())
        if not isinstance(state, dict):
            return {}
    except (OSError, ValueError):
        return {}
    # Migrate historical delivered-signal identities to the original 1h setup
    # timestamp. This keeps deduplication intact even after the archive is cleared.
    stable_keys = set(state.get("sent_setup_keys", []))
    for item in state.get("saved_signals", []):
        if not isinstance(item, dict):
            continue
        stamp = item.get("setup_time") or item.get("rsi_cross")
        if item.get("symbol") and item.get("side") and stamp:
            stable_keys.add(f"{item['symbol']}:{item['side']}:{stamp}")
    state["sent_setup_keys"] = sorted(stable_keys)
    return state


def save_state(state):
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2))


def save_candidates(candidates, btc_context=None, market_window=None, reserve_candidates=None):
    valid = [item for item in candidates if isinstance(item, dict) and candidate_report_eligible(item)]
    reserve = [item for item in (reserve_candidates or []) if isinstance(item, dict) and candidate_report_eligible(item)]
    snapshot = {"updated_at_tehran": tehran_now(), "count": len(valid), "candidates": valid,
                "reserve_count": len(reserve), "reserve_candidates": reserve,
                "filter_diagnostics": getattr(save_candidates, "_diagnostics", {}),
                "btc_context": btc_context or {},
                "market_window": market_window or (btc_context or {}).get("market_window", {})}
    CANDIDATES_FILE.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2))


def load_candidates():
    try:
        data = json.loads(CANDIDATES_FILE.read_text())
        if isinstance(data, list):
            snapshot = {"updated_at_tehran": "نامشخص", "candidates": data}
        else:
            snapshot = data if isinstance(data, dict) else {"candidates": []}
        # Telegram reports must never expose stale/legacy rows whose RSI ordering
        # is missing or now conflicts with their BUY/SELL direction.
        snapshot["candidates"] = [
            item for item in snapshot.get("candidates", [])
            if isinstance(item, dict) and candidate_report_eligible(item)
        ]
        snapshot["count"] = len(snapshot["candidates"])
        snapshot["reserve_candidates"] = [
            item for item in snapshot.get("reserve_candidates", [])
            if isinstance(item, dict) and candidate_report_eligible(item)
        ]
        snapshot["reserve_count"] = len(snapshot["reserve_candidates"])
        return snapshot
    except (OSError, ValueError):
        return {"candidates": []}


def merge_persisted_state(local, remote):
    """Merge scanner state with listener updates without undoing a user archive clear."""
    merged = {**remote, **local}
    local_clear = local.get("saved_signals_cleared_at")
    remote_clear = remote.get("saved_signals_cleared_at")
    clear_at = max((x for x in (local_clear, remote_clear) if x), default=None)
    local_was_cleared = bool(remote_clear and (not local_clear or remote_clear > local_clear))

    if local_was_cleared:
        signals = list(remote.get("saved_signals", [])) + [
            item for item in local.get("saved_signals", [])
            if item.get("created_at_utc") and item["created_at_utc"] > remote_clear
        ]
    else:
        signals = list(remote.get("saved_signals", [])) + list(local.get("saved_signals", []))
        if clear_at:            signals = [
                item for item in signals
                if item.get("created_at_utc") and item["created_at_utc"] > clear_at
            ]
    unique = {}
    for item in signals:
        key = item.get("signal_key")
        if key:
            unique[key] = item
    merged["saved_signals"] = list(unique.values())
    merged["saved_signals_cleared_at"] = clear_at
    merged["sent_signal_keys"] = sorted(
        set(remote.get("sent_signal_keys", [])) | set(local.get("sent_signal_keys", []))
    )
    stable_keys = set(remote.get("sent_setup_keys", [])) | set(local.get("sent_setup_keys", []))
    for item in merged.get("saved_signals", []):
        if isinstance(item, dict):
            stamp = item.get("setup_time") or item.get("rsi_cross")
            if item.get("symbol") and item.get("side") and stamp:
                stable_keys.add(f"{item['symbol']}:{item['side']}:{stamp}")
    merged["sent_setup_keys"] = sorted(stable_keys)
    if remote.get("telegram_offset") is not None or local.get("telegram_offset") is not None:
        merged["telegram_offset"] = max(            int(remote.get("telegram_offset", 0) or 0),
            int(local.get("telegram_offset", 0) or 0),
        )
    return merged


async def publish_repo_json(session, path, value, message):
    """Persist live snapshots/state to main through the GitHub contents API."""
    token = os.getenv("GITHUB_TOKEN")
    repository = os.getenv("GITHUB_REPOSITORY")
    if not token or not repository:
        logging.warning("Cannot publish %s: GitHub token/repository is missing", path)
        return None
    url = f"https://api.github.com/repos/{repository}/contents/{path}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    for attempt in range(4):
        async with session.get(url, headers=headers, params={"ref": "main"},
                               timeout=aiohttp.ClientTimeout(total=30)) as response:
            if response.status == 404:
                current = None
            else:
                response.raise_for_status()
                current = await response.json()

        outgoing = value
        if path == "state.json" and current:
            try:
                remote_raw = base64.b64decode(current.get("content", "")).decode("utf-8")
                remote_state = json.loads(remote_raw) if remote_raw else {}
            except (ValueError, json.JSONDecodeError):
                remote_state = {}
            outgoing = merge_persisted_state(value, remote_state)

        encoded = base64.b64encode(
            json.dumps(outgoing, ensure_ascii=False, indent=2).encode("utf-8")
        ).decode("ascii")
        payload = {"message": message, "content": encoded, "branch": "main"}
        if current and current.get("sha"):
            payload["sha"] = current["sha"]
        async with session.put(url, headers=headers, json=payload,
                               timeout=aiohttp.ClientTimeout(total=30)) as response:
            if response.status in (409, 422):
                if attempt < 3:
                    await asyncio.sleep(1 + attempt)
                    continue
                raise RuntimeError(f"GitHub write conflict for {path}")
            response.raise_for_status()
            await response.json()
            return outgoing
    return None


def report_menu_keyboard(symbols=None):
    """NEXUS-style inline controls: each asset opens its saved details and chart on demand."""
    symbols = list(dict.fromkeys(str(s) for s in (symbols or []) if str(s).startswith("PF_")))
    rows = []
    for i in range(0, len(symbols), 2):
        rows.append([
            {"text": f"📈 ارز | {s.replace('PF_', '')}", "callback_data": f"asset|{s}"}
            for s in symbols[i:i+2]
        ])
    rows.append([
        {"text": "₿ آخرین وضعیت بیت‌کوین", "callback_data": "report|btc"},
        {"text": "🟡 آخرین وضعیت طلا XAUT", "callback_data": "report|xaut"},
    ])
    rows.append([
        {"text": "🏆 ده ارز برتر", "callback_data": "report|top10"},
        {"text": "🧪 گزارش فیلترهای اسکن", "callback_data": "report|filters"},
    ])
    rows.append([{"text": "🧺 ارزهای سبد (برتر + رزرو)", "callback_data": "report|basket"}])
    rows.append([{"text": "🗂 سیگنال‌های ذخیره‌شده", "callback_data": "report|signals"}])
    rows.append([{"text": "🧹 پاک کردن سیگنال‌های ذخیره‌شده", "callback_data": "report|clear"}])
    return {"inline_keyboard": rows}


def format_filter_report(snapshot):
    """Show the latest scan's independent filter counts for BUY and SELL."""
    diagnostics = snapshot.get("filter_diagnostics", {})
    lines = [
        "🧪 گزارش فیلترهای اسکن یک‌ساعته",
        f"آخرین چرخه: {snapshot.get('updated_at_tehran', 'نامشخص')} تهران",
        f"تعداد ارزهای دارای جهت LogReg: {sum(int(v.get('logreg_direction', 0)) for v in diagnostics.values() if isinstance(v, dict))}",
        "اعداد هر جهت مستقل هستند؛ هر مرحله تعداد عبور/رد/داده نامشخص را نشان می‌دهد.",
    ]
    for side, title in (("BUY", "🟢 BUY | شیب مثبت LogReg"), ("SELL", "🔴 SELL | شیب منفی LogReg")):
        x = diagnostics.get(side, {})
        lines.extend([
            "",
            f"{title}",
            f"ارزهای دارای این جهت: {x.get('logreg_direction', 0)}",
            f"RSI آخرین کندل همسو: {x.get('rsi_position_aligned', 0)} | مخالف: {x.get('rsi_position_opposed', 0)} | نامشخص: {x.get('rsi_position_unknown', 0)}",
            f"شرط دو موقعیت RSI در چهار کندل و وضعیت نهایی: قبول {x.get('rsi_cross_formed', 0)} | رد {x.get('rsi_cross_not_formed', 0)} | نامشخص {x.get('rsi_cross_unknown', 0)}",
            f"عبور از مرحله RSI: {x.get('rsi_passed', 0)}",
            f"مرحله دوم MACD (فقط روی قبول‌شده‌های RSI) — همسو: {x.get('macd_aligned', 0)} | مخالف: {x.get('macd_opposed', 0)} | نامشخص: {x.get('macd_unknown', 0)}",
            f"Technical Rating همسو: {x.get('technical_rating_aligned', 0)} | مخالف: {x.get('technical_rating_opposed', 0)} | نامشخص: {x.get('technical_rating_unknown', 0)}",
            f"عبور از تمام فیلترهای 1h: {x.get('all_oscillator_filters_pass', 0)}",
        ])
    if not diagnostics:
        lines.append("\n⚠️ هنوز گزارش تشخیصی معتبری در snapshot ذخیره نشده است.")
    return "\n".join(lines)


def technical_rating_dot(value):
    """Match NEXUS SMC: green bullish, red bearish, yellow neutral, white unavailable."""
    return {"BULLISH": "🟢", "BEARISH": "🔴", "NEUTRAL": "🟡"}.get(value, "⚪")


def format_candidate_report(snapshot, now=None):
    candidates = [
        item for item in snapshot.get("candidates", [])
        if isinstance(item, dict) and candidate_report_eligible(item)
    ]
    lines = [f"🏆 ده ارز برتر | آخرین به‌روزرسانی: {snapshot.get('updated_at_tehran', 'نامشخص')} تهران",
             f"تعداد واجد شرایط: {len(candidates)}",
             "راهنمای دایره‌ها: 🟢 صعودی | 🔴 نزولی | 🟡 خنثی | ⚪ داده ناموجود",
             format_btc_signal_context(snapshot.get("btc_context") or {}, now)]
    for n, x in enumerate(candidates, 1):
        side = "🟢 BUY" if x.get("side") == "BUY" else "🔴 SELL"
        fatigue = x.get("hourly_fatigue_score")
        fatigue_text = f"{fatigue}/100" if fatigue is not None else (
            f"نامشخص ({x.get('hourly_fatigue_reason') or 'علت ثبت نشده'})"
        )
        ratings = x.get("technical_ratings_all") or {}
        rating_text = " | ".join(
            f"{tf} {technical_rating_dot(ratings.get(tf))}"
            for tf in ("5m", "15m", "30m", "1h", "4h", "1d")
        )
        lines.append(
            f"{n}. {side} {x.get('symbol', '?')} | امتیاز میانگین: {_display_number(x.get('average_score'), 1)}/100\n"
            f"خستگی 1h: {fatigue_text}\n"
            f"Technical Rating: {rating_text}\n"
            f"تریگر 15m: {trigger_mark(x.get('trigger_15m_pass', bool(x.get('trigger_15m'))))} | "
            f"تریگر 5m: {trigger_mark(x.get('trigger_5m_pass', bool(x.get('trigger_5m'))))}"
        )
    if not candidates:
        lines.append("در آخرین چرخه ارز واجد شرایطی پیدا نشد.")
    return "\n".join(lines)


def elapsed_duration(timestamp, now=None):
    if not timestamp: return 'نامشخص'
    try:
        event = pd.Timestamp(timestamp)
        event = event.tz_localize('UTC') if event.tzinfo is None else event.tz_convert('UTC')
        current = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz='UTC')
        current = current.tz_localize('UTC') if current.tzinfo is None else current.tz_convert('UTC')
        seconds = max(0, int((current - event).total_seconds()))
    except (TypeError, ValueError, OverflowError): return 'نامشخص'
    hours, remainder = divmod(seconds, 3600)
    minutes = remainder // 60
    return f'{hours} ساعت و {minutes} دقیقه' if hours else f'{minutes} دقیقه'

def latest_rsi_cross_index(d):
    """Return the positional index of the latest adjacent, valid RSI/Signal cross."""
    if d is None or len(d) < 2 or not {'rsi', 'rsi_sig'}.issubset(d.columns):
        return None
    diff = (
        pd.to_numeric(d['rsi'], errors='coerce')
        - pd.to_numeric(d['rsi_sig'], errors='coerce')
    ).to_numpy(dtype=float)
    for i in range(len(diff) - 1, 0, -1):
        previous, current = diff[i - 1], diff[i]
        if not (np.isfinite(previous) and np.isfinite(current)):
            continue
        if previous == 0 or current == 0:
            continue
        if (previous < 0 < current) or (previous > 0 > current):
            return i
    return None


def latest_rsi_cross_time(d):
    index = latest_rsi_cross_index(d)
    return d.index[index].isoformat() if index is not None else None


def build_btc_signal_context(d, technical_rating=None):
    result = {
        'btc_rsi_direction': 'نامشخص',
        'btc_rsi_relation': 'نامشخص',
        'btc_rsi_value': None,
        'btc_rsi_signal': None,
        'btc_rsi_cross_time': None,
        'btc_rsi_cross_axis_position': 'نامشخص',
        'btc_rsi_cross_price': None,
        'btc_rsi_cross_lr_mid': None,
        'btc_lr_mid': None,
        'btc_lr_slope_pct': None,
        'btc_lr_slope_direction': 'نامشخص',
        'btc_last_close': None,
        'btc_last_close_lr_mid': None,
        'btc_last_close_axis_position': 'نامشخص',
        'btc_macd_value': None,
        'btc_macd_signal': None,
        'btc_macd_relation': 'نامشخص',
        'btc_macd_hist': None,
        'btc_macd_hist_slope': None,
        'btc_macd_zero_position': 'نامشخص',
        'btc_technical_ratings_all': (technical_rating or {}).get('ratings', {}) or {},
    }
    if d is None or d.empty:
        return result
    try:
        latest = d.iloc[-1]
        rsi, signal = float(latest['rsi']), float(latest['rsi_sig'])
        if np.isfinite(rsi) and np.isfinite(signal):
            result['btc_rsi_value'] = rsi
            result['btc_rsi_signal'] = signal
            result['btc_rsi_relation'] = (
                'RSI بالاتر از Signal' if rsi > signal
                else 'RSI پایین‌تر از Signal' if rsi < signal
                else 'RSI برابر Signal'
            )
            if rsi != signal:
                result['btc_rsi_direction'] = 'صعودی' if rsi > signal else 'نزولی'
    except (KeyError, TypeError, ValueError):
        pass
    try:
        mid, slope = float(latest['lr_mid']), float(latest['lr_slope_pct'])
        if np.isfinite(mid):
            result['btc_lr_mid'] = mid
        if np.isfinite(slope):
            result['btc_lr_slope_pct'] = slope
            result['btc_lr_slope_direction'] = (
                'مثبت و رو به بالا' if slope > 0
                else 'منفی و رو به پایین' if slope < 0
                else 'تقریباً افقی'
            )
    except (KeyError, TypeError, ValueError):
        pass
    # Latest closed 1h candle position versus the current LogReg midline.
    try:
        last_close, last_mid = float(latest['close']), float(latest['lr_mid'])
        if np.isfinite(last_close) and np.isfinite(last_mid):
            result['btc_last_close'] = last_close
            result['btc_last_close_lr_mid'] = last_mid
            result['btc_last_close_axis_position'] = (
                'بالاتر از خط میانی' if last_close > last_mid
                else 'پایین‌تر از خط میانی' if last_close < last_mid
                else 'روی خط میانی'
            )
    except (KeyError, TypeError, ValueError):
        pass
    try:
        macd_value, macd_signal = float(latest['macd']), float(latest['macd_sig'])
        hist = float(latest['macd_hist'])
        previous_hist = float(d['macd_hist'].iloc[-2]) if len(d) >= 2 else float('nan')
        if all(np.isfinite(v) for v in (macd_value, macd_signal, hist)):
            result.update({
                'btc_macd_value': macd_value,
                'btc_macd_signal': macd_signal,
                'btc_macd_relation': (
                    'MACD بالاتر از Signal' if macd_value > macd_signal
                    else 'MACD پایین‌تر از Signal' if macd_value < macd_signal
                    else 'MACD برابر Signal'
                ),
                'btc_macd_hist': hist,
                'btc_macd_zero_position': (
                    'مثبت' if hist > 0 else 'منفی' if hist < 0 else 'صفر'
                ),
            })
            if np.isfinite(previous_hist):
                result['btc_macd_hist_slope'] = hist - previous_hist
    except (KeyError, TypeError, ValueError):
        pass
    cross_index = latest_rsi_cross_index(d)
    if cross_index is not None:
        result['btc_rsi_cross_time'] = d.index[cross_index].isoformat()
        try:
            cross = d.iloc[cross_index]
            price, mid = float(cross['close']), float(cross['lr_mid'])
            if np.isfinite(price) and np.isfinite(mid):
                result['btc_rsi_cross_price'] = price
                result['btc_rsi_cross_lr_mid'] = mid
                result['btc_rsi_cross_axis_position'] = (
                    'بالای محور میانی' if price > mid
                    else 'زیر محور میانی' if price < mid
                    else 'روی محور میانی'
                )
        except (KeyError, TypeError, ValueError):
            pass
    return result


def format_btc_signal_context(btc, now=None):
    btc = btc or {}
    slope = btc.get('btc_lr_slope_pct')
    slope_text = (
        f"{float(slope):+.5f}% ({btc.get('btc_lr_slope_direction', 'نامشخص')})"
        if isinstance(slope, (int, float)) and np.isfinite(float(slope))
        else "ناموجود"
    )
    cross_position = btc.get('btc_rsi_cross_axis_position', 'نامشخص')
    cross_price = _display_number(btc.get('btc_rsi_cross_price'), 8)
    cross_mid = _display_number(btc.get('btc_rsi_cross_lr_mid'), 8)
    return (
        "━━ وضعیت بیت‌کوین | 1h ━━\n"
        f"آخرین تقاطع RSI: {elapsed_duration(btc.get('btc_rsi_cross_time'), now)} قبل"
        f" | محل تقاطع: {cross_position} (قیمت {cross_price} / محور {cross_mid})\n"
        f"وضعیت فعلی دو خط RSI: RSI {_display_number(btc.get('btc_rsi_value'), 2)} در برابر Signal {_display_number(btc.get('btc_rsi_signal'), 2)}؛ {btc.get('btc_rsi_relation', btc.get('btc_rsi_direction', 'نامشخص'))}\n"
        f"موقعیت آخرین کندل بسته‌شده 1h: قیمت {_display_number(btc.get('btc_last_close'), 8)} در برابر خط میانی LogReg {_display_number(btc.get('btc_last_close_lr_mid'), 8)}؛ {btc.get('btc_last_close_axis_position', 'نامشخص')}\n"
        f"شیب محور میانی LogReg: {slope_text}\n"
        f"━━ MACD بیت‌کوین | 1h ━━\n"
        f"MACD: {_display_number(btc.get('btc_macd_value'), 8)} | Signal: {_display_number(btc.get('btc_macd_signal'), 8)}؛ {btc.get('btc_macd_relation', 'نامشخص')}\n"
        f"هیستوگرام: {_display_number(btc.get('btc_macd_hist'), 8)} ({btc.get('btc_macd_zero_position', 'نامشخص')})"
        + (
            f" | تغییر نسبت به کندل قبل: {float(btc['btc_macd_hist_slope']):+.8g}"
            if isinstance(btc.get('btc_macd_hist_slope'), (int, float))
            and np.isfinite(float(btc['btc_macd_hist_slope'])) else ""
        )
    )

async def send_btc_status(session, state=None):
    """Send a fresh BTC 1h context report followed by the standard BTC chart."""
    btc_frame = await candles(session, "PF_XBTUSD", "1h", LOOKBACK + 35)
    btc_closed = closed_candles(btc_frame, 3600)
    btc_data = (
        indicators(btc_closed)
        if btc_closed is not None and len(btc_closed) >= LOOKBACK else None
    )
    try:
        btc_ratings = await fetch_local_technical_ratings(session, ["PF_XBTUSD"], candles, closed_candles, asyncio.Semaphore(6))
    except Exception as exc:
        logging.warning("BTC Technical Rating unavailable for manual status: %s", exc)
        btc_ratings = {}
    context = build_btc_signal_context(
        btc_data, btc_ratings.get("PF_XBTUSD", {})
    )
    message = (
        "₿ آخرین وضعیت بیت‌کوین | PF_XBTUSD\n"
        + format_btc_signal_context(context)
        + "\nTechnical Rating بیت‌کوین (5m، 15m، 30m، 1h، 4h، 1d): "
        + " ".join(
            technical_rating_dot((context.get("btc_technical_ratings_all") or {}).get(tf))
            for tf in ("5m", "15m", "30m", "1h", "4h", "1d")
        )
    )
    delivered = await telegram(
        session, message,
        report_menu_keyboard([
            item.get("symbol") for item in load_candidates().get("candidates", [])
            if item.get("symbol")
        ]),
    )
    if not delivered:
        raise RuntimeError("ارسال گزارش وضعیت بیت‌کوین در تلگرام ناموفق بود.")
    await send_chart(session, "PF_XBTUSD", state)
    return context


def format_signal_message(entry, btc_context=None, now=None):
    btc = btc_context or {}
    side = entry.get('side')
    side_label = 'BUY' if side == 'BUY' else 'SELL'
    ratings = entry.get('technical_ratings_all') or {}
    rating_text = ' '.join(technical_rating_dot(ratings.get(tf)) for tf in ('5m', '15m', '30m', '1h', '4h', '1d'))
    btc_ratings = btc.get('btc_technical_ratings_all') or {}
    btc_rating_text = ' '.join(technical_rating_dot(btc_ratings.get(tf)) for tf in ('5m', '15m', '30m', '1h', '4h', '1d'))
    zone_text = (f"{float(entry['zone_low']):.8g} تا {float(entry['zone_high']):.8g}"
                 if entry.get('zone_low') is not None and entry.get('zone_high') is not None else 'باکس حمایت/مقاومت در دسترس نیست')
    return (
        f'📣 سیگنال خودکار\n'
        f'{rating_text} | {entry.get("symbol", "?")} | ستاپ {side_label}\n'
        f'قیمت ورود: {float(entry["price"]):.8g}\n'
        f'حد ضرر: {float(entry["stop_loss"]):.8g}\n'
        f'فاصله استاپ: {float(entry["stop_distance_pct"]):.3f}%\n'
        f'اهرم محاسباتی: {float(entry["leverage"]):.2f}x (زیان مارجین در استاپ ≈ 30%)\n'
        f'حد سود تخمینی 24h: {float(entry["tp_24h"]):.8g}\n'
        f'نسبت سود به زیان: 1:{float(entry["risk_reward"]):.2f}\n'
        f'شیب علامت‌دار محور میانی LogReg یک‌ساعته: {float(entry["logreg_slope_pct"]):+.5f}%\n'
        f'باکس حمایت/مقاومت ۱۰ کندل 1h: {zone_text}\n'
        f'محور میانی LogReg: {float(entry["lr_mid"]):.8g}\n'
        f'موقعیت RSI 1h: RSI {float(entry["rsi_value"]):.2f} در برابر Signal {float(entry["rsi_signal"]):.2f}؛ {rsi_position_description(entry)}\n'
        f'تقاطع RSI 1h: قیمت کندل تقاطع {float(entry["rsi_cross_price"]):.8g} | محور همان کندل {float(entry["rsi_cross_lr_mid"]):.8g} | {entry["rsi_cross_axis_position"]}\n'
        f'تقاطع MACD 1h: {elapsed_duration(entry.get("macd_cross"), now)} قبل؛ محل تقاطع {entry.get("macd_cross_zero_position", "نامشخص")} (MACD { _display_number(entry.get("macd_cross_value"), 6)} / Signal {_display_number(entry.get("macd_cross_signal"), 6)})\n'
        f'موقعیت MACD 1h: شیب هیستوگرام {float(entry.get("macd_hist_slope", float("nan"))):+.6g}؛ {macd_position_description(entry)}\n'
        f'خستگی جهت‌دار 1h: {entry.get("hourly_fatigue_score", "ناموجود")}/100 | وضعیت: {entry.get("hourly_fatigue_status", "نامشخص")} | گروه شواهد: {entry.get("hourly_fatigue_evidence_groups", "ناموجود")}\n'
        f'زمان تهران: {tehran_now()}\n'
        'اهرم نظری است؛ کارمزد، فاندینگ، لغزش و سقف اهرم صرافی لحاظ نشده است.\n'
        f'مدت گذشته از تریگر 15m: {elapsed_duration(entry.get("trigger_15m"), now)}\n'
        f'مدت گذشته از تریگر 5m: {elapsed_duration(entry.get("trigger_5m"), now)}\n'
        f'مدت گذشته از تقاطع RSI یک‌ساعته ارز: {elapsed_duration(entry.get("rsi_cross"), now)}\n'
        f'{format_btc_signal_context(btc, now)}\nشش دایره Technical Rating بیت‌کوین (5m، 15m، 30m، 1h، 4h، 1d): {btc_rating_text}'
    )

def signal_already_sent(state, symbol, key, side=None, setup_time=None):
    """Deduplicate by the original RSI-cross setup, not the changing scan candle."""
    if state.get(symbol) == key or key in state.get("sent_signal_keys", []):
        return True
    if setup_time and side:
        stable_key = f"{symbol}:{side}:{setup_time}"
        if stable_key in state.get("sent_setup_keys", []):
            return True
        if any(
            isinstance(item, dict)
            and item.get("symbol") == symbol
            and item.get("side") == side
            and (item.get("setup_time") or item.get("rsi_cross")) == setup_time
            for item in state.get("saved_signals", [])
        ):
            return True
    return any(
        isinstance(item, dict) and item.get("signal_key") == key
        for item in state.get("saved_signals", [])
    )


def archive_signal(state, entry, key, btc_context=None):
    """Store an immutable copy of the exact trade plan and BTC context delivered."""
    history = state.setdefault("saved_signals", [])
    setup_time = entry.get("setup_time") or entry.get("rsi_cross")
    stable_key = (
        f"{entry.get('symbol')}:{entry.get('side')}:{setup_time}"
        if entry.get("symbol") and entry.get("side") and setup_time else None
    )
    if any(x.get("signal_key") == key for x in history):
        return False
    if stable_key and stable_key in state.setdefault("sent_setup_keys", []):
        return False
    saved = dict(entry)
    saved["btc_context"] = dict(btc_context or {})
    saved["created_at_tehran"] = tehran_now()
    saved["created_at_utc"] = datetime.now(timezone.utc).isoformat()
    saved["signal_key"] = key
    history.append(saved)
    keys = state.setdefault("sent_signal_keys", [])
    if key not in keys:
        keys.append(key)
    if stable_key:
        stable_keys = state.setdefault("sent_setup_keys", [])
        if stable_key not in stable_keys:
            stable_keys.append(stable_key)
    return True


def _saved_checkpoint_price(signal, hours):
    """Read an archived price checkpoint without deriving or fabricating missing data."""
    checks = signal.get("price_checks") or signal.get("checkpoints") or {}
    if isinstance(checks, dict):
        for key in (f"{hours}h", str(hours), f"{hours}_hour"):
            value = checks.get(key)
            if isinstance(value, dict):
                value = value.get("price")
            if value is not None:
                return value
    for key in (
        f"price_{hours}h", f"price_after_{hours}h",
        f"price_at_{hours}h", f"price_{hours}_hours",
    ):
        if signal.get(key) is not None:
            return signal[key]
    return None


def _saved_first_touch(signal):
    value = (
        signal.get("first_touch")
        or signal.get("first_touch_result")
        or signal.get("first_hit")
        or signal.get("first_result")
    )
    if isinstance(value, dict):
        value = value.get("type") or value.get("result") or value.get("status")
    normalized = str(value or "").strip().upper()
    if normalized in ("SL", "STOP", "STOP_LOSS", "STOPLOSS", "LOSS") or "🟥 SL" in normalized or normalized.startswith("SL "):
        return "🟥 SL (حد ضرر زودتر لمس شد)"
    if normalized in ("TP", "TAKE_PROFIT", "TAKEPROFIT", "PROFIT", "TARGET") or "🟩 TP" in normalized or normalized.startswith("TP "):
        return "🟩 TP (حد سود زودتر لمس شد)"
    return "⏳ هنوز هیچ‌کدام لمس نشده"


def _saved_signal_marker(signal):
    direction = "🟢🟢" if signal.get("side") == "BUY" else "🔴🔴"
    if any(signal.get(key) is True for key in (
        "daily_top10", "is_daily_top10", "daily_top10_member",
    )):
        direction += "🟣"
    return direction


def format_saved_signal(x, n=None, btc_fallback=None):
    """NEXUS-style compact archived-signal line; keep missing checkpoints as dashes."""
    checkpoints = []
    for hours, label in ((1, "۱ساعت"), (6, "۶ساعت"), (12, "۱۲ساعت"), (24, "۲۴ساعت")):
        value = _saved_checkpoint_price(x, hours)
        price = "—" if value is None else _display_number(value, 8).rstrip("0").rstrip(".")
        checkpoints.append(f"{label}: {price}")
    return (
        f"{_saved_signal_marker(x)} {x.get('symbol', '?')} | "
        f"صدور: {_display_number(x.get('price'), 8).rstrip('0').rstrip('.')} | "
        f"SL: {_display_number(x.get('stop_loss'), 8).rstrip('0').rstrip('.')} | "
        f"TP: {_display_number(x.get('tp_24h'), 10).rstrip('0').rstrip('.')} | "
        + " | ".join(checkpoints)
        + f" | اولین برخورد: {_saved_first_touch(x)}"
    )


def format_latest_saved_signal(signal):
    return (
        f"آخرین سیگنال ذخیره‌شده:\n"
        f"{_saved_signal_marker(signal)} {signal.get('symbol', '?')} | "
        f"SL: {_display_number(signal.get('stop_loss'), 8).rstrip('0').rstrip('.')} | "
        f"TP: {_display_number(signal.get('tp_24h'), 10).rstrip('0').rstrip('.')} | "
        f"نتیجه اولین برخورد: "
        f"{'🟩 TP' if '🟩 TP' in _saved_first_touch(signal) else '🟥 SL' if '🟥 SL' in _saved_first_touch(signal) else '⏳ باز'}"
    )


async def send_saved_signals(session, state):
    saved = state.get("saved_signals", [])
    snapshot = load_candidates()
    current = snapshot.get("candidates", [])
    current_symbols = [x.get("symbol") for x in current if x.get("symbol")]
    if not saved:
        delivered = await telegram(
            session, "🗂 هنوز سیگنالی ذخیره نشده است.",
            report_menu_keyboard(current_symbols),
        )
        if not delivered:
            raise RuntimeError("Saved-signal empty report was not delivered")
        return
    for start in range(0, len(saved), 12):
        batch = saved[start:start+12]
        batch_symbols = [
            item.get("symbol") for item in batch
            if isinstance(item, dict) and item.get("symbol")
        ]
        keyboard = report_menu_keyboard(list(dict.fromkeys(current_symbols + batch_symbols)))
        lines = [format_saved_signal(item) for item in batch]
        if start + len(batch) >= len(saved):
            lines.extend(["", format_latest_saved_signal(saved[-1])])
        delivered = await telegram(
            session, "\n".join(lines), keyboard,
        )
        if not delivered:
            raise RuntimeError(f"Saved-signal report batch {start//12 + 1} was not delivered")


def format_candidate_detail(candidate, snapshot):
    side = "🟢 BUY" if candidate.get("side") == "BUY" else "🔴 SELL"
    low, high = candidate.get("zone_low"), candidate.get("zone_high")
    zone = f"{float(low):.8g} تا {float(high):.8g}" if low is not None and high is not None else "باکس حمایت/مقاومت در دسترس نیست"
    live_price = f"{float(candidate['last_price']):.8g}" if candidate.get("last_price") is not None else "در دسترس نیست"
    ratings = candidate.get("technical_ratings_all") or {}
    rating_text = " ".join(
        f"{tf} {technical_rating_dot(ratings.get(tf))}"
        for tf in ("5m", "15m", "30m", "1h", "4h", "1d")
    )
    return (
        f"📊 جزئیات {candidate.get('symbol', '?')} | {side}\n"
        f"Technical Rating: {rating_text}\n"
        f"رتبه در فهرست: {candidate.get('rank', '?')} از {snapshot.get('count', len(snapshot.get('candidates', [])))}\n"
        f"امتیاز میانگین رتبه‌بندی: {float(candidate.get('average_score', 0)):.1f}/100\n"
        f"امتیاز نزدیکی به {'کف' if candidate.get('side') == 'BUY' else 'سقف'} ۲۴ساعت: {float(candidate.get('proximity_score', 0)):.1f}/100 | فاصله: {float(candidate.get('distance_from_24h_extreme_pct', candidate.get('distance_from_day_low_pct', 0))):.3f}%\n"
        f"امتیاز شیب LogReg: {float(candidate.get('slope_score', 0)):.1f}/100 | قدرت شیب جهت‌دار: {float(candidate.get('rank_score', 0)):.5f}% (شیب علامت‌دار: {float(candidate.get('logreg_slope_pct', 0)):.5f}%)\n"
        f"کف/سقف قیمت ۲۴ساعت: {float(candidate.get('day_low_24h', 0)):.8g} / {float(candidate.get('day_high_24h', 0)):.8g}\n"
        f"قیمت آخرین کندل بسته‌شده: {float(candidate.get('price', 0)):.8g}\n"
        f"قیمت زنده بازار: {live_price}\n"
        f"محور میانی LogReg: {float(candidate.get('lr_mid', 0)):.8g}\n"
        f"موقعیت RSI 1h: RSI {_display_number(candidate.get('rsi_value'), 2)} در برابر Signal {_display_number(candidate.get('rsi_signal'), 2)}؛ {rsi_position_description(candidate)}\n"
        f"تقاطع RSI: {candidate.get('rsi_cross', '?')} | قیمت تقاطع: {_display_number(candidate.get('rsi_cross_price'), 8)} | محور میانی همان لحظه: {_display_number(candidate.get('rsi_cross_lr_mid'), 8)} ({candidate.get('rsi_cross_axis_position', 'نامشخص')})\n"
        f"RSI/Signal لحظه تقاطع: {_display_number(candidate.get('rsi_cross_rsi'), 2)} / {_display_number(candidate.get('rsi_cross_signal'), 2)}\n"
        f"تقاطع MACD 1h: {elapsed_duration(candidate.get('macd_cross'))} قبل؛ محل تقاطع {candidate.get('macd_cross_zero_position', 'نامشخص')} (MACD {_display_number(candidate.get('macd_cross_value'), 6)} / Signal {_display_number(candidate.get('macd_cross_signal'), 6)})\n"
        f"موقعیت MACD 1h: شیب هیستوگرام {_display_number(candidate.get('macd_hist_slope'), 6)}؛ {macd_position_description(candidate)}\n"
        f"باکس حمایت/مقاومت ۱۰ کندل 1h: {zone}\n"
        f"نمایش باکس تا: {candidate.get('zone_valid_until', 'نامشخص')} | اعتبار ورود تا: {candidate.get('signal_valid_until', 'نامشخص')}\n"
        f"{format_btc_signal_context(snapshot.get('btc_context') or {})}\n"
        f"آخرین ذخیره فهرست: {snapshot.get('updated_at_tehran', 'نامشخص')} تهران"
    )


async def handle_asset_callback(session, state, symbol):
    """NEXUS-style lazy detail action: read the saved top-10 row, then send its chart."""
    if not symbol.startswith("PF_") or len(symbol) > 32:
        await telegram(session, "⚠️ شناسه ارز معتبر نیست.")
        return
    snapshot = load_candidates()
    candidates = snapshot.get("candidates", [])
    candidate = next((item for item in candidates
                      if item.get("symbol") == symbol and candidate_report_eligible(item)), None)
    if candidate is not None:
        await telegram(session, format_candidate_detail(candidate, snapshot), report_menu_keyboard([symbol]))
    else:
        archived = next((
            item for item in state.get("saved_signals", [])
            if isinstance(item, dict) and item.get("symbol") == symbol
        ), None)
        if archived is None:
            await telegram(session, f"ℹ️ {symbol} از فهرست فعلی خارج شده است؛ تصویر بر اساس داده‌های جاری بازار ارسال می‌شود.")
        else:
            await telegram(session, format_saved_signal(archived, 1, snapshot.get("btc_context") or {}), report_menu_keyboard([symbol]))
    try:
        await send_chart(session, symbol, state)
    except Exception as exc:
        await telegram(session, f"⚠️ ساخت تصویر {symbol} ناموفق بود: {type(exc).__name__}: {str(exc)[:250]}")


async def handle_report_callback(session, state, action):
    if action == "basket":
        snap = load_candidates()
        basket = build_signal_basket(snap.get("candidates", []), snap.get("reserve_candidates", []))
        symbols = [x.get("symbol") for x in basket]
        await telegram(session, format_basket_report(snap), report_menu_keyboard(symbols))
    elif action == "top10":
        snap = load_candidates()
        symbols = [x.get("symbol") for x in snap.get("candidates", []) if x.get("symbol")]
        await telegram(session, format_candidate_report(snap), report_menu_keyboard(symbols))
    elif action == "filters":
        snap = load_candidates()
        symbols = [x.get("symbol") for x in snap.get("candidates", []) if x.get("symbol")]
        await telegram(session, format_filter_report(snap), report_menu_keyboard(symbols))
    elif action == "signals":
        await send_saved_signals(session, state)
    elif action == "clear":
        keyboard = {"inline_keyboard": [
            [{"text": "بله، پاک شود", "callback_data": "report|clear_yes"},
             {"text": "انصراف", "callback_data": "report|clear_no"}],
            [{"text": "🏆 ده ارز برتر", "callback_data": "report|top10"},
             {"text": "🗂 سیگنال‌های ذخیره‌شده", "callback_data": "report|signals"}],
            [{"text": "🧹 پاک کردن سیگنال‌های ذخیره‌شده", "callback_data": "report|clear"}],
        ]}
        await telegram(session, "⚠️ آیا تمام سوابق سیگنال‌های ذخیره‌شده پاک شوند؟ فهرست ده ارز و ستاپ‌های فعال حفظ می‌شوند.", keyboard)
    elif action == "clear_yes":
        removed = len(state.get("saved_signals", []))
        state["saved_signals"] = []
        await telegram(session, f"✅ سوابق {removed} سیگنال پاک شد. فهرست ده ارز و ستاپ‌های فعال حفظ شدند.", report_menu_keyboard())
    elif action == "clear_no":
        await telegram(session, "عملیات پاک کردن لغو شد.", report_menu_keyboard())


async def scan_hourly_symbol(session, sem, symbol, state, market_prices=None, technical_ratings=None):
    async with sem:
        try:
            frame = await candles(session, symbol, "1h", LOOKBACK + 35)
            if frame is None:
                return None
            closed = closed_candles(frame, 3600)
            if closed is None or len(closed) < LOOKBACK:
                return None
            d = indicators(closed)
            if d.empty or not np.isfinite(pd.to_numeric(pd.Series([d.lr_slope_pct.iloc[-1]]), errors="coerce").iloc[0]):
                return None
            rating = (technical_ratings or {}).get(symbol, {})
            state.setdefault("filter_diagnostics", {})[symbol] = hourly_filter_diagnostic(d, rating)
            # Keep the 1h close for signal math; use the live ticker only for zone eligibility.
            current_price = (
                (market_prices or {}).get(symbol)
                if market_prices is not None else float(closed.close.iloc[-1])
            )
            current_slope = float(d.lr_slope_pct.iloc[-1])
            # One-time migration of older SMC/pivot boxes to the fixed 10x1h candle box.
            prior = state.setdefault("active_setups", {}).get(symbol)
            if prior and not str(prior.get("zone_source", "")).startswith("last_10x1h_"):
                refreshed_zone = build_price_zone(closed, prior.get("side"), float(d.lr_mid.iloc[-1]))
                if refreshed_zone:
                    prior.update(refreshed_zone)
                    prior["box_created_at"] = refreshed_zone["zone_created_at"]
            detected = detect_hourly(closed, d)
            setup = update_active_setups(
                state, detected, symbol, current_price, current_slope,
                require_rsi=False, require_macd=False,
            )
            if not setup or not setup.get("eligible"):
                return None
            # Keep the RSI-cross setup for three hours even before a box touch.
            # Afterwards require a live box touch and both directional triggers
            # on closed 15m/5m candles before it can remain in the ranked universe.
            cross_age = setup_timestamp_age_hours(setup.get("setup_time"))
            if cross_age >= 3.0:
                if not setup.get("in_zone"):
                    return None
                # On the later return to the fixed 1h box, re-check the same
                # two-closed-bar histogram-tip slope and current RSI line order.
                # This is separate from, and does not alter, the 15m/5m triggers.
                if not hourly_box_reentry_matches_side(setup, d):
                    return None
                try:
                    frame15 = await candles(session, symbol, "15m", 100)
                    trigger_now = pd.Timestamp.now(tz="UTC")
                    if not trigger_15m(frame15, setup.get("side"), rsi_cross_time=setup.get("rsi_cross")):
                        return None
                    frame5 = await candles(session, symbol, "5m", 100)
                    frame5 = closed_candles(frame5, 5 * 60, pd.Timestamp.now(tz="UTC"))
                    if not trigger_5m(frame5, setup.get("side")):
                        return None
                except Exception as exc:
                    logging.warning("%s retained setup box-trigger check failed: %s", symbol, exc)
                    return None
            # Technical Rating is report-only: retain its value and diagnostic
            # classification, but never use it to include/exclude a candidate.
            rating_1h = rating.get("ratings", {}).get("1h")
            setup["technical_rating_1h"] = rating_1h
            setup["technical_ratings_all"] = dict(rating.get("ratings", {}))
            setup["technical_rating_source"] = rating.get("source", "Kraken OHLCV local 26-vote")
            setup["technical_rating_status"] = rating.get("status", "unavailable")
            # Backfill cross-candle values for setups created before those report
            # fields existed; recover only from the exact stored closed-candle timestamp.
            if setup.get("rsi_cross") and not setup.get("rsi_cross_price"):
                setup.update(cross_snapshot_from_indicators(
                    d, setup.get("side"), setup.get("rsi_cross")
                ))
            # Refresh live oscillator values for display only. The original
            # qualifying RSI cross and MACD histogram-tip evidence remain immutable;
            # a later oscillator wiggle must not erase the stored support/resistance box.
            live_rsi = indicator_line_snapshot(d)
            for field in ("rsi_value", "rsi_signal", "macd_value", "macd_signal"):
                if live_rsi.get(field) is not None:
                    setup[field] = live_rsi[field]
            # Compare BUYs with the 24h low and SELLs with the 24h high,
            # using the last 24 CLOSED 1h candles and the live market price.
            day_window = closed.iloc[-24:]
            day_low = float(day_window.low.astype(float).min())
            day_high = float(day_window.high.astype(float).max())
            if (current_price is None or not np.isfinite(float(current_price))
                    or float(current_price) <= 0 or day_low <= 0 or day_high <= 0):
                return None
            side = setup.get("side")
            # Report the exact NEXUS SMC 1H fatigue score for this candidate.
            # It is informational in top-10; the signal stage rechecks and blocks it.
            fatigue_report = evaluate_hourly_fatigue(
                closed.reset_index().to_dict("records"),
                "bullish" if side == "BUY" else "bearish",
            )
            setup["hourly_fatigue_score"] = fatigue_report.get("score")
            setup["hourly_fatigue_status"] = fatigue_report.get("status", "unknown")
            if not hourly_fatigue_allows_candidate(fatigue_report):
                logging.info("%s %s candidate rejected: 1h fatigue status=%s",
                             symbol, side, fatigue_report.get("status", "unknown"))
                return None
            setup["hourly_fatigue_reason"] = fatigue_report.get("reason")
            setup["hourly_fatigue_evidence_groups"] = fatigue_report.get("evidence_group_count")
            if fatigue_report.get("status") == "unknown":
                logging.warning("%s %s 1h fatigue unknown: %s (closed_candles=%d)",
                                symbol, side, fatigue_report.get("reason"), len(closed))
            # Convert signed LogReg slope into directional strength: positive BUY
            # slope, or increasingly negative SELL slope, earns a higher score.
            directional_slope = current_slope if side == "BUY" else -current_slope
            if not np.isfinite(directional_slope) or directional_slope <= 0:
                return None
            # Set the live signed LogReg slope before the final eligibility gate:
            # the fixed RSI-cross evidence is checked against this current slope.
            setup["logreg_slope_pct"] = float(current_slope)
            # Ranking uses immutable discovery RSI/MACD evidence plus the
            # still-aligned live LogReg slope; later oscillator wiggles do not erase the box.
            if not candidate_report_eligible(setup):
                return None
            setup["rank_score"] = float(directional_slope)
            reference_24h = day_low if side == "BUY" else day_high
            distance_from_extreme_pct = (
                max(0.0, (float(current_price) - day_low) / day_low * 100.0)
                if side == "BUY"
                else max(0.0, (day_high - float(current_price)) / day_high * 100.0)
            )
            setup["day_low_24h"] = day_low
            setup["day_high_24h"] = day_high
            setup["reference_24h_price"] = reference_24h
            setup["distance_from_24h_extreme_pct"] = distance_from_extreme_pct
            # Keep the legacy field populated for older report consumers.
            setup["distance_from_day_low_pct"] = distance_from_extreme_pct
            return {**setup, "symbol": symbol}
        except Exception as exc:
            logging.warning("1h %s: %s", symbol, exc)
            return None


def calculate_trade_plan(side, entry, hourly_last10, lr_mid, lr_slope_log):
    """Build a stop/target/leverage plan; 30% is margin loss at stop, before costs."""
    if not hourly_last10 or entry <= 0:
        return None
    stop = min(float(x["low"]) for x in hourly_last10) if side == "BUY" else max(float(x["high"]) for x in hourly_last10)
    risk = entry - stop if side == "BUY" else stop - entry
    if risk <= 0:
        return None
    tp = float(lr_mid) * float(np.exp(float(lr_slope_log) * 24))
    if (side == "BUY" and tp <= entry) or (side == "SELL" and tp >= entry):
        return None
    risk_fraction = risk / entry
    reward = tp - entry if side == "BUY" else entry - tp
    return {
        "stop_loss": stop, "tp_24h": tp, "leverage": 0.30 / risk_fraction,
        "stop_distance_pct": risk_fraction * 100.0,
        "risk_reward": reward / risk,
        "stop_reference": "lowest_10x1h" if side == "BUY" else "highest_10x1h",
    }


async def check_entry(session, sem, candidate, market_prices=None):
    symbol, side = candidate["symbol"], candidate["side"]
    async with sem:
        try:
            frame1, frame15 = await asyncio.gather(
                candles(session, symbol, "1h", LOOKBACK + 35),
                candles(session, symbol, "15m", 100),
            )
            now = pd.Timestamp.now(tz="UTC")
            frame1 = closed_candles(frame1, 60 * 60, now)
            if frame1 is None or len(frame1) < 10:
                return None
            # Preserve the actual latest CLOSED candle. Dropping NaN rows here
            # would silently backfill RSI/MACD confirmation from an older candle.
            latest_lr = indicators(frame1)
            if latest_lr.empty:
                return None
            latest_row = latest_lr.iloc[-1]
            required_latest = ("lr_mid", "lr_slope_pct", "rsi_sig", "macd_sig")
            if any(
                col not in latest_row or not np.isfinite(float(latest_row[col]))
                for col in required_latest
            ):
                return None
            # NEXUS SMC directional fatigue guard: closed 1h candles only.
            # Unknown fatigue data fails closed so no unchecked signal is emitted.
            fatigue = evaluate_hourly_fatigue(
                frame1.reset_index().to_dict("records"),
                "bullish" if side == "BUY" else "bearish",
            )
            if not hourly_fatigue_allows_candidate(fatigue):
                logging.info("%s %s entry rejected: 1h fatigue status=%s (%s)",
                             symbol, side, fatigue.get("status", "unknown"), fatigue.get("reason"))
                return None
            # Recheck the original 1h RSI crossover candle against its own LogReg
            # midline. BUY must have crossed below it; SELL must have crossed above it.
            if not rsi_cross_axis_matches_side(candidate):
                logging.info(
                    "%s %s entry rejected: 1h RSI crossover candle is missing or on the wrong LogReg side",
                    symbol, side,
                )
                return None
            # Recheck the signed 1h LogReg slope at signal time. The stored
            # RSI-cross/MACD discovery event remains valid while its fixed box lives;
            # a later oscillator-line recross does not erase a return-to-box setup.
            signal_indicators = indicator_line_snapshot(latest_lr)
            latest_slope = float(latest_lr.lr_slope_pct.iloc[-1])
            if not np.isfinite(latest_slope) or (
                latest_slope <= 0 if side == "BUY" else latest_slope >= 0
            ):
                logging.info("%s %s entry rejected: 1h LogReg slope no longer aligned", symbol, side)
                return None
            t15 = trigger_15m(frame15, side, rsi_cross_time=candidate.get("rsi_cross"))
            if not t15:
                return None
            frame5 = await candles(session, symbol, "5m", 100)
            frame5 = closed_candles(frame5, 5 * 60, pd.Timestamp.now(tz="UTC"))
            t5 = trigger_5m(frame5, side)
            if not t5:
                return None
            # Entry and zone eligibility use the fresh live Kraken ticker snapshot,
            # never the last completed 10m candle close.
            live_entry = (market_prices or {}).get(symbol)
            if live_entry is None or not np.isfinite(float(live_entry)) or float(live_entry) <= 0:
                logging.info("%s %s entry rejected: live market price unavailable", symbol, side)
                return None
            entry = float(live_entry)
            # The live price must have touched the stored 10x1h support/resistance box;
            # both touch and entry trigger must occur within 24h of box creation.
            if not entry_zone_allowed(candidate, entry, now):
                return None
            signal_lr_mid = float(latest_lr.lr_mid.iloc[-1])
            signal_slope_log = float(np.log1p(float(latest_lr.lr_slope_pct.iloc[-1]) / 100.0))
            last10 = frame1.iloc[-10:].to_dict("records")
            # Project the next 24h from the regression state at signal time, not the old discovery candle.
            plan = calculate_trade_plan(side, entry, last10, signal_lr_mid, signal_slope_log)
            if plan.get("stop_status") != "معتبر":
                logging.info("%s: signal continues with invalid stop metadata", symbol)
            if plan.get("tp_status") != "معتبر":
                logging.info("%s: signal continues with invalid 24h LogReg target metadata", symbol)
            if plan.get("leverage") is None:
                logging.info("%s: signal continues without a calculable leverage", symbol)
            return {
                "symbol": symbol, "side": side, "hour_candle": candidate["hour_candle"],
                "rank_score": candidate["rank_score"], "logreg_slope_pct": latest_slope,
                "price": entry, **signal_indicators,
                "hourly_fatigue_score": fatigue.get("score"),
                "hourly_fatigue_status": fatigue.get("status"),
                "hourly_fatigue_reason": fatigue.get("reason"),
                "hourly_fatigue_evidence_groups": fatigue.get("evidence_group_count"),
                "technical_ratings_all": candidate.get("technical_ratings_all", {}),
                "macd_setup_value": candidate.get("macd_setup_value", candidate.get("macd_value")),
                "macd_setup_signal": candidate.get("macd_setup_signal", candidate.get("macd_signal")),
                "macd_setup_hist_slope": candidate.get("macd_setup_hist_slope", candidate.get("macd_hist_slope")),
                "macd_cross": candidate.get("macd_cross"),
                "macd_cross_value": candidate.get("macd_cross_value"),
                "macd_cross_signal": candidate.get("macd_cross_signal"),
                "macd_cross_zero_position": candidate.get("macd_cross_zero_position"),
                "lr_mid": signal_lr_mid, "trigger_15m": t15, "trigger_5m": t5,
                "rsi_cross": candidate.get("rsi_cross"),
                "rsi_cross_price": candidate.get("rsi_cross_price"),
                "rsi_cross_lr_mid": candidate.get("rsi_cross_lr_mid"),
                "rsi_cross_axis_position": candidate.get("rsi_cross_axis_position"),
                "zone_low": candidate.get("zone_low"), "zone_high": candidate.get("zone_high"),
                "zone_source": candidate.get("zone_source", "unavailable_during_grace"),                "setup_time": candidate.get("setup_time"), "margin_loss_pct": 30.0, **plan,
            }
        except Exception as exc:
            logging.warning("Entry trigger %s: %s", symbol, exc)
            return None


def chart_keyboard(symbols):
    rows = []
    for i in range(0, len(symbols), 2):
        rows.append([{"text": f"📊 {s.replace('PF_', '')}", "callback_data": f"chart|{s}"} for s in symbols[i:i+2]])
    return {"inline_keyboard": rows}


async def send_chart(session, symbol, state=None):
    h1, m30, m15, btc = await asyncio.gather(
        candles(session, symbol, "1h", 480), candles(session, symbol, "30m", 480),
        candles(session, symbol, "15m", 480), candles(session, "PF_XBTUSD", "1h", 480))
    now = pd.Timestamp.now(tz="UTC")
    def rows(frame, seconds):
        frame = closed_candles(frame, seconds, now)
        if frame is None: return []
        data = frame.reset_index()
        data["time"] = data["time"].astype("int64") // 10**6
        return data.to_dict("records")
    active = (state if state is not None else load_state()).get("active_setups", {}).get(symbol, {})
    zone = None
    if active.get("zone_low") is not None and active.get("zone_high") is not None:
        zone = {
            "side": active.get("side"), "low": float(active["zone_low"]),
            "high": float(active["zone_high"]), "source": active.get("zone_source", "last_10x1h"),
            "created_at": active.get("box_created_at") or active.get("zone_created_at"),
            "valid_until": active.get("zone_valid_until", "34h from box creation"),
        }
    png = render_chart(symbol, rows(h1,3600), rows(m30,1800), rows(m15,900), rows(btc,3600), zone=zone)
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    form = aiohttp.FormData()
    form.add_field("chat_id", chat); form.add_field("caption", f"نمودار درخواستی | {symbol}")
    form.add_field("photo", png, filename=f"{symbol}.png", content_type="image/png")
    current_symbols = [x.get("symbol") for x in load_candidates().get("candidates", []) if x.get("symbol")]
    form.add_field("reply_markup", json.dumps(report_menu_keyboard(current_symbols), ensure_ascii=False))
    async with session.post(f"https://api.telegram.org/bot{token}/sendPhoto", data=form,
                            timeout=aiohttp.ClientTimeout(total=90)) as response:
        response.raise_for_status()
        result = await response.json()
        if not result.get("ok"): raise RuntimeError(f"Telegram sendPhoto failed: {result}")


async def process_telegram_callbacks(session, state):
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), str(os.getenv("TELEGRAM_CHAT_ID", ""))
    if not token or not chat:
        return
    try:
        data = await get_json(
            session, f"https://api.telegram.org/bot{token}/getUpdates",
            {"offset": int(state.get("telegram_offset", 0)), "timeout": 0,
             "allowed_updates": '["message","callback_query"]'}
        )
        for update in sorted(data.get("result", []), key=lambda x: x.get("update_id", 0)):
            state["telegram_offset"] = int(update["update_id"]) + 1
            callback = update.get("callback_query")
            if callback:
                message = callback.get("message") or {}
                if str((message.get("chat") or {}).get("id", "")) != chat:
                    continue
                async with session.post(
                    f"https://api.telegram.org/bot{token}/answerCallbackQuery",
                    json={"callback_query_id": callback.get("id"), "text": "درخواست دریافت شد."},
                    timeout=20
                ) as response:
                    response.raise_for_status()
                action = str(callback.get("data") or "")
                if action.startswith("asset|"):
                    symbol = action.split("|", 1)[1]
                    await handle_asset_callback(session, state, symbol)
                elif action.startswith("chart|"):
                    # Backward compatibility for already-delivered chart buttons.
                    symbol = action.split("|", 1)[1]
                    if symbol.startswith("PF_"):
                        try:
                            await send_chart(session, symbol, state)
                        except Exception as exc:
                            await telegram(session, f"⚠️ ساخت تصویر {symbol} ناموفق بود: {type(exc).__name__}: {str(exc)[:250]}")
                elif action.startswith("report|"):
                    await handle_report_callback(session, state, action.split("|", 1)[1])
                continue

    except Exception as exc:
        logging.warning("Telegram update polling failed: %s", exc)

async def dispatch_scanner_successor(session):
    token = os.getenv("GITHUB_TOKEN")
    repository = os.getenv("GITHUB_REPOSITORY")
    if not token or not repository:
        logging.error("Cannot chain scanner run: GITHUB_TOKEN or GITHUB_REPOSITORY is missing.")
        return False
    url = f"https://api.github.com/repos/{repository}/actions/workflows/scanner.yml/dispatches"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    for attempt in range(5):
        try:
            async with session.post(
                url, json={"ref": "main"}, headers=headers,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as response:
                if response.status in (201, 204):
                    logging.info("Next continuous scanner run dispatched.")
                    return True
                body = await response.text()
                raise RuntimeError(f"GitHub dispatch HTTP {response.status}: {body[:300]}")
        except Exception as exc:
            logging.warning("Scanner successor dispatch attempt %d/5 failed: %s", attempt + 1, exc)
            if attempt < 4:
                await asyncio.sleep(min(30, 2 ** (attempt + 1)))
    logging.error("Scanner successor was not dispatched; guardian will recover it.")
    return False


def tehran_now():
    return datetime.now(timezone.utc).astimezone(TEHRAN).strftime("%Y-%m-%d %H:%M:%S")


async def main():
    connector = aiohttp.TCPConnector(limit=WORKERS)
    runtime = max(60, int(os.getenv("SCAN_RUNTIME_SECONDS", "210")))
    deadline = time.monotonic() + runtime
    async with aiohttp.ClientSession(connector=connector) as session:
        symbols = await instruments(session)
        logging.info("Loaded %d active PF futures contracts", len(symbols))
        state = load_state()
        # Telegram polling is owned by the independent long-poll listener workflow.
        # The scanner only publishes snapshots and signal reports; it never competes for getUpdates.
        sem = asyncio.Semaphore(WORKERS)
        cycle = 0
        last_top10_publish = 0.0
        last_state_publish = 0.0
        last_top10_signature = None
        while time.monotonic() < deadline:
            cycle += 1
            # The active PF futures universe is loaded once above; every symbol is scanned each cycle.
            logging.info("Cycle %d: scanning all %d active PF futures contracts for 1h crosses", cycle, len(symbols))
            market_prices = await current_market_prices(session)
            logging.info("Received live prices for %d/%d PF contracts", len(market_prices), len(symbols))
            ratings = await fetch_local_technical_ratings(session, symbols, candles, closed_candles, sem, timeframes=("1h",))
            rating_ok = sum(1 for x in ratings.values() if x.get("ratings", {}).get("1h") is not None)
            logging.info("Kraken local Technical Rating 1h available: %d/%d", rating_ok, len(symbols))
            btc_hourly = None
            try:
                btc_frame = await candles(session, 'PF_XBTUSD', '1h', LOOKBACK + 35)
                btc_closed = closed_candles(btc_frame, 3600)
                btc_data = indicators(btc_closed) if btc_closed is not None and len(btc_closed) >= LOOKBACK else None
                btc_hourly = build_btc_signal_context(btc_data, ratings.get('PF_XBTUSD', {}))
            except Exception as exc:
                logging.warning('BTC 1h signal context unavailable: %s', exc)
                btc_hourly = build_btc_signal_context(None, ratings.get('PF_XBTUSD', {}))
            state["filter_diagnostics"] = {}
            hourly = await asyncio.gather(*(
                scan_hourly_symbol(session, sem, s, state, market_prices, ratings) for s in symbols
            ))
            filter_summary = summarize_filter_diagnostics(state.get("filter_diagnostics", {}))
            for side in ("BUY", "SELL"):
                logging.info("1h FILTER %s: %s", side, json.dumps(filter_summary[side], ensure_ascii=False))
            # Rank the complete eligible universe once; only the first ten are displayed.
            # Former Top-10 members displaced by ranking may enter a separate signal-only reserve.
            ranked_all = rank_candidates(hourly, limit=max(1, len(hourly)))
            candidates = ranked_all[:TOP_N]
            reserve_candidates = update_top10_reserve(
                state, ranked_all, candidates
            )
            candidates = await refresh_candidate_triggers(session, sem, candidates)
            save_candidates._diagnostics = filter_summary
            save_candidates(candidates, btc_hourly, reserve_candidates=reserve_candidates)
            snapshot = load_candidates()
            snapshot_signature = "|".join(
                f"{c.get('symbol')}:{c.get('side')}:{c.get('setup_time')}:{c.get('zone_low')}:{c.get('zone_high')}"
                for c in candidates
            )
            publish_clock = time.monotonic()
            if snapshot_signature != last_top10_signature or publish_clock - last_top10_publish >= 300:
                try:
                    published = await publish_repo_json(
                        session, "top10.json", snapshot, "Refresh live top-10 scanner snapshot"
                    )
                    if published is not None:
                        last_top10_signature = snapshot_signature
                        last_top10_publish = time.monotonic()
                except Exception as exc:
                    logging.warning("Top-10 snapshot publish failed: %s", exc)
            # The latest top-10 snapshot is stored silently; the user requests its report from the Telegram button.
            signal_pool = list(candidates)
            signal_symbols = {item.get("symbol") for item in signal_pool}
            signal_pool.extend(
                item for item in reserve_candidates
                if item.get("symbol") not in signal_symbols
            )
            entries = await asyncio.gather(
                *(check_entry(session, sem, c, market_prices) for c in signal_pool)
            )
            daily_top10_symbols = {
                item.get("symbol") for item in candidates if item.get("symbol")
            }
            for entry in entries:
                if not entry:
                    continue
                # Preserve the daily Top-10 marker in the archived report metadata.
                entry["daily_top10"] = entry.get("symbol") in daily_top10_symbols
                setup_identity = entry.get("setup_time") or entry.get("rsi_cross") or entry["hour_candle"]
                key = f"{entry['symbol']}:{entry['side']}:{setup_identity}"
                if signal_already_sent(
                    state, entry["symbol"], key, entry["side"], setup_identity
                ):
                    continue
                message = format_signal_message(entry, btc_hourly)
                logging.info(message.replace("\n", " | "))
                signal_symbols = list(dict.fromkeys(
                    [x.get("symbol") for x in candidates if x.get("symbol")]
                    + [entry.get("symbol")]
                ))
                delivered = await telegram(session, message, report_menu_keyboard(signal_symbols))
                if delivered:
                    archive_signal(state, entry, key, btc_hourly)
                    state[entry["symbol"]] = key
                    save_state(state)
                    try:
                        published_state = await publish_repo_json(
                            session, "state.json", state, "Persist newly delivered scanner signal"
                        )
                        if published_state is not None:
                            state = published_state
                            save_state(state)
                            last_state_publish = time.monotonic()
                    except Exception as exc:
                        logging.warning("Signal state publish failed: %s", exc)
                    # Images are sent only when the user presses that asset's Telegram button.
            save_state(state)
            state_clock = time.monotonic()
            if state_clock - last_state_publish >= 300:
                try:
                    published_state = await publish_repo_json(
                        session, "state.json", state, "Refresh active scanner state and signal archive"
                    )
                    if published_state is not None:
                        state = published_state
                        save_state(state)
                        last_state_publish = time.monotonic()
                except Exception as exc:
                    logging.warning("Scanner state publish failed: %s", exc)
            remaining = deadline - time.monotonic()
            if remaining > 0:
                await asyncio.sleep(min(POLL_SECONDS, remaining))
        # Queue the next bounded GitHub Actions run before this runner exits.
        await dispatch_scanner_successor(session)



def aggregate_10m_candles(frame5, now=None):
    """Build complete 10m OHLCV bars from closed 5m Kraken candles."""
    if frame5 is None or frame5.empty:
        return None
    now = now or pd.Timestamp.now(tz="UTC")
    closed5 = closed_candles(frame5, 5 * 60, now)
    if closed5 is None or closed5.empty:
        return None
    grouped = closed5.resample("10min", label="left", closed="left", origin="epoch").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"),
        close_count=("close", "count"),
    )
    grouped = grouped[grouped["close_count"] == 2].drop(columns=["close_count"])
    grouped = closed_candles(grouped, 10 * 60, now)
    return grouped if grouped is not None and not grouped.empty else None


def trigger_10m(frame, side):
    """10m entry: close breaks the previous three-bar range with elevated volume and EMA alignment."""
    if frame is None or len(frame) < 30:
        return None
    d = indicators(frame).dropna(subset=["ema20", "ema9", "ema21"])
    if len(d) < 22:
        return None
    i = len(d) - 1
    prior = d.iloc[i - 3:i]
    baseline = float(d.volume.iloc[i - 20:i].mean())
    volume_ok = baseline <= 0 or d.volume.iloc[i] >= 1.2 * baseline
    if side == "BUY":
        breakout = d.close.iloc[i] > prior.high.max()
        trend = d.close.iloc[i] > d.ema20.iloc[i] and d.ema9.iloc[i] > d.ema21.iloc[i]
    else:
        breakout = d.close.iloc[i] < prior.low.min()
        trend = d.close.iloc[i] < d.ema20.iloc[i] and d.ema9.iloc[i] < d.ema21.iloc[i]
    if breakout and trend and volume_ok:
        return d.index[i].isoformat()
    return None



def trigger_mark(value):
    return "✓" if value else "✗"


def _percentile_scores(values, higher_is_better):
    """Map a metric to 0..100 percentile scores; tied values share their average rank."""
    count = len(values)
    if count <= 1:
        return [100.0] * count
    order = sorted(range(count), key=lambda i: values[i], reverse=higher_is_better)
    scores = [0.0] * count
    position = 0
    while position < count:
        end = position + 1
        value = values[order[position]]
        while end < count and values[order[end]] == value:
            end += 1
        average_rank = (position + end - 1) / 2.0
        score = 100.0 - 100.0 * average_rank / (count - 1)
        for offset in range(position, end):
            scores[order[offset]] = score
        position = end
    return scores



def rsi_position_matches_side(item):
    """Fail closed unless the latest closed 1h RSI lines agree with the setup side."""
    try:
        value = float(item["rsi_value"])
        signal = float(item["rsi_signal"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return False
    if not (np.isfinite(value) and np.isfinite(signal)):
        return False
    if side == "BUY":
        return value > signal
    if side == "SELL":
        return value < signal
    return False


def macd_position_matches_side(item):
    """Require only the connected last-two histogram-tip slope to match BUY/SELL."""
    side = item.get("side")
    try:
        slope = float(item.get("macd_setup_hist_slope", item.get("macd_hist_slope")))
    except (KeyError, TypeError, ValueError):
        return False
    if not np.isfinite(slope) or slope == 0:
        return False
    return slope > 0 if side == "BUY" else slope < 0 if side == "SELL" else False


def hourly_fatigue_allows_candidate(report):
    """Only a positively confirmed healthy 1h fatigue state may pass selection or signal checks."""
    return isinstance(report, dict) and report.get("status") == "healthy"


def hourly_box_reentry_matches_side(setup, hourly):
    """At the 1h box revisit, require live RSI ordering and the latest two histogram tips to align."""
    if not isinstance(setup, dict) or hourly is None or len(hourly) < 2:
        return False
    side = setup.get("side")
    if side not in ("BUY", "SELL") or "macd_hist" not in hourly:
        return False
    if not histogram_tip_slope_matches_side(hourly["macd_hist"].iloc[-2:].to_numpy(), side):
        return False
    live = indicator_line_snapshot(hourly)
    return rsi_position_matches_side({**setup, **live})


def rsi_cross_axis_matches_side(item):
    """Validate RSI at the exact RSI/Signal intersection against RSI 50 and signed LogReg slope."""
    try:
        rsi = float(item["rsi_cross_rsi"])
        slope = float(item["logreg_slope_pct"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return False
    if not np.isfinite(slope):
        return False
    rsi_ok = np.isfinite(rsi) and (
        rsi < 50 if side == "BUY" else rsi > 50 if side == "SELL" else False
    )
    candle_ok = False
    try:
        latest_close = float(item["price"])
        latest_mid = float(item["lr_mid"])
        if np.isfinite(latest_close) and np.isfinite(latest_mid):
            candle_ok = latest_close < latest_mid if side == "BUY" else latest_close > latest_mid if side == "SELL" else False
    except (KeyError, TypeError, ValueError):
        pass
    direction_ok = rsi_ok or candle_ok
    if side == "BUY":
        return direction_ok and slope > 0
    if side == "SELL":
        return direction_ok and slope < 0
    return False


def macd_cross_matches_side(item):
    """Validate the immutable MACD cross direction and its location relative to zero."""
    try:
        value = float(item["macd_cross_value"])
        signal = float(item["macd_cross_signal"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return False
    if not item.get("macd_cross") or not (np.isfinite(value) and np.isfinite(signal)):
        return False
    if side == "BUY":
        return value > signal and value < 0 and signal < 0
    if side == "SELL":
        return value < signal and value > 0 and signal > 0
    return False


def oscillator_positions_match_side(item):
    return rsi_position_matches_side(item) and macd_position_matches_side(item)


def candidate_report_eligible(item):
    """Keep a setup eligible from its confirmed RSI cross + 1h histogram-tip slope.
    Current oscillator movement does not erase the fixed box; the return-to-box
    stage separately rechecks live RSI ordering and the current two-tip slope.
    """
    if not isinstance(item, dict):
        return False
    if item.get("side") not in ("BUY", "SELL"):
        return False
    # Legacy snapshots have no immutable RSI-cross candle fields; keep their
    # previous strict live-oscillator validation during migration.
    rsi_discovery_fields = (
        "rsi_cross_price", "rsi_cross_lr_mid", "rsi_cross_rsi",
        "rsi_cross_signal", "logreg_slope_pct", "zone_low", "zone_high",
    )
    if any(item.get(field) is None for field in rsi_discovery_fields):
        return oscillator_positions_match_side(item)
    try:
        slope = float(item.get("logreg_slope_pct"))
        low, high = float(item.get("zone_low")), float(item.get("zone_high"))
    except (TypeError, ValueError):
        return False
    if not (np.isfinite(slope) and np.isfinite(low) and np.isfinite(high)
            and low > 0 and high > low):
        return False
    if item["side"] == "BUY" and slope <= 0:
        return False
    if item["side"] == "SELL" and slope >= 0:
        return False
    return (
        rsi_cross_axis_matches_side(item)
        and macd_position_matches_side(item)
    )


def macd_position_description(item):
    side = item.get("side")
    try:
        slope = float(item.get("macd_setup_hist_slope", item.get("macd_hist_slope")))
    except (KeyError, TypeError, ValueError):
        return "تأیید MACD نامشخص"
    if not np.isfinite(slope) or slope == 0:
        return "شیب خط اتصال دو نوک آخر هیستوگرام نامشخص یا صفر"
    histogram_text = "صعودی" if slope > 0 else "نزولی"
    aligned = (slope > 0 if side == "BUY" else slope < 0 if side == "SELL" else False)
    return f"شیب خط اتصال دو نوک آخر هیستوگرام {histogram_text} ({'همسو' if aligned else 'خلاف جهت'} {side})"


def rsi_position_description(item):
    """Build the displayed RSI relationship from numeric values, never stale text fields."""
    try:
        value = float(item["rsi_value"])
        signal = float(item["rsi_signal"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return "موقعیت RSI نامشخص"
    if not np.isfinite(value) or not np.isfinite(signal):
        return "موقعیت RSI نامشخص"
    relation = "RSI بالاتر از Signal" if value > signal else (
        "RSI پایین‌تر از Signal" if value < signal else "RSI برابر Signal"
    )
    if side in ("BUY", "SELL"):
        aligned = (value > signal) if side == "BUY" else (value < signal)
        return f"{relation} ({'همسو' if aligned else 'خلاف جهت'} {side})"
    return relation


def update_top10_reserve(state, ranked_all, current_top10, now=None):
    """Preserve displaced setups and their original three-hour / stage-two clocks."""
    now_value = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if now_value.tzinfo is None:
        now_value = now_value.tz_localize("UTC")
    now_value = now_value.tz_convert("UTC")
    now_text = now_value.isoformat()

    def same_setup(left, right):
        return (
            isinstance(left, dict) and isinstance(right, dict)
            and left.get("symbol") == right.get("symbol")
            and left.get("side") == right.get("side")
            and left.get("setup_time") == right.get("setup_time")
        )

    def timestamp(value):
        try:
            if value is None:
                return None
            parsed = pd.Timestamp(value)
            if pd.isna(parsed):
                return None
            if parsed.tzinfo is None:
                parsed = parsed.tz_localize("UTC")
            return parsed.tz_convert("UTC")
        except (TypeError, ValueError, OverflowError):
            return None

    def first_valid_timestamp(*values):
        for value in values:
            parsed = timestamp(value)
            if parsed is not None:
                return parsed
        return None

    def attach_lifecycle(item, previous=None):
        previous = previous if isinstance(previous, dict) else {}
        first_top10 = first_valid_timestamp(
            previous.get("last_top10_at"), item.get("last_top10_at")
        )
        if first_top10 is None:
            first_top10 = now_value
        reentry_at = first_valid_timestamp(
            previous.get("reentry_at"), item.get("reentry_at")
        )
        if reentry_at is not None and (now_value - reentry_at).total_seconds() >= 3 * 3600:
            reentry_at = None
        initial_active = (now_value - first_top10).total_seconds() < 3 * 3600
        stage2_active = (
            not initial_active and reentry_at is not None
            and (now_value - reentry_at).total_seconds() < 3 * 3600
        )
        phase = "initial" if initial_active else "stage2" if stage2_active else "stage2_waiting"
        item.update({
            "last_top10_at": first_top10.isoformat(),
            "reentry_at": reentry_at.isoformat() if reentry_at is not None else None,
            "stage2_last_in_zone": previous.get(
                "stage2_last_in_zone", item.get("stage2_last_in_zone", item.get("in_zone"))
            ),
            "stage2_return_seen": bool(previous.get(
                "stage2_return_seen", item.get("stage2_return_seen", False)
            )),
            "lifecycle_phase": phase,
            "signal_window_active": initial_active or stage2_active,
            "signal_window_start_at": (
                reentry_at.isoformat() if stage2_active
                else first_top10.isoformat() if initial_active else None
            ),
        })
        return item

    ranked_by_symbol = {
        item.get("symbol"): item for item in ranked_all
        if isinstance(item, dict) and item.get("symbol")
    }
    current_by_symbol = {
        item.get("symbol"): item for item in current_top10
        if isinstance(item, dict) and item.get("symbol")
    }
    previous_main = state.get("top10_members", [])
    previous_reserve = state.get("top10_reserve", [])
    previous_by_symbol = {
        item.get("symbol"): item for item in list(previous_main) + list(previous_reserve)
        if isinstance(item, dict) and item.get("symbol")
    }

    reserve_by_symbol = {}
    active_setups = state.get("active_setups", {})
    for previous in list(previous_main) + list(previous_reserve):
        if not isinstance(previous, dict):
            continue
        symbol = previous.get("symbol")
        if not symbol or symbol in current_by_symbol:
            continue
        latest = ranked_by_symbol.get(symbol)
        if latest is None:
            active = active_setups.get(symbol) if isinstance(active_setups, dict) else None
            if (
                isinstance(active, dict) and active.get("eligible")
                and same_setup(previous, active)
            ):
                latest = {**previous, **active, "symbol": symbol}
        if not latest or not same_setup(previous, latest):
            continue
        first_top10 = first_valid_timestamp(
            previous.get("last_top10_at"), latest.get("last_top10_at")
        )
        if first_top10 is None:
            continue
        reserve_item = attach_lifecycle(
            {**latest, "displaced_at": previous.get("displaced_at") or now_text},
            previous,
        )
        reserve_by_symbol[symbol] = reserve_item

    next_members = []
    for item in current_top10:
        symbol = item.get("symbol")
        previous = previous_by_symbol.get(symbol, {})
        if not same_setup(previous, item):
            previous = {}
        attach_lifecycle(item, previous)
        next_members.append({
            "symbol": symbol,
            "side": item.get("side"),
            "setup_time": item.get("setup_time"),
            "last_top10_at": item.get("last_top10_at"),
            "reentry_at": item.get("reentry_at"),
            "stage2_last_in_zone": item.get("stage2_last_in_zone"),
            "stage2_return_seen": item.get("stage2_return_seen", False),
        })

    reserve = sorted(
        reserve_by_symbol.values(),
        key=lambda item: item.get("last_top10_at") or "",
    )
    state["top10_members"] = next_members
    state["top10_reserve"] = reserve
    return reserve


def rank_candidates(items, limit=TOP_N):
    """Equal-weight ranking: BUY proximity to 24h low / SELL proximity to 24h high, plus directional slope."""
    valid = []
    for item in items:
        if not item:
            continue
        # The original RSI cross and MACD histogram-tip confirmation establish
        # the setup. Do not discard its fixed box when live oscillator lines move.
        if not candidate_report_eligible(item):
            continue
        distance = item.get("distance_from_24h_extreme_pct")
        if distance is None:
            # Backward compatibility for existing BUY-only snapshots/tests.
            distance = item.get("distance_from_day_low_pct")
        try:
            distance = float(distance)
            slope_strength = float(item.get("rank_score", 0) or 0)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(distance) or distance < 0 or not np.isfinite(slope_strength) or slope_strength <= 0:
            continue
        item["distance_from_24h_extreme_pct"] = distance
        valid.append(item)
    if not valid:
        return []
    proximity_scores = _percentile_scores(
        [float(x["distance_from_24h_extreme_pct"]) for x in valid],
        higher_is_better=False,
    )
    slope_scores = _percentile_scores(
        [float(x["rank_score"]) for x in valid],
        higher_is_better=True,
    )
    for item, proximity, slope in zip(valid, proximity_scores, slope_scores):
        item["proximity_score"] = proximity
        item["slope_score"] = slope
        item["average_score"] = (proximity + slope) / 2.0
    ranked = sorted(valid, key=lambda x: x["average_score"], reverse=True)[:limit]
    for rank, item in enumerate(ranked, 1):
        item["rank"] = rank
    return ranked


async def get_json(session, url, params=None):
    async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=20)) as response:
        response.raise_for_status()
        return await response.json()


async def instruments(session):
    data = await get_json(session, BASE + "/derivatives/api/v3/instruments")
    return sorted({
        item.get("symbol") for item in data.get("instruments", [])
        if item.get("symbol", "").startswith("PF_")
        and item.get("tradeable", True)
        and item.get("suspended", False) is False
    })


def ticker_market_price(ticker, now=None):
    """Use a fresh last fill; fall back to the live bid/ask midpoint or mark price."""
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    last = pd.to_numeric(ticker.get("last"), errors="coerce")
    stamp = pd.to_datetime(ticker.get("lastTime"), utc=True, errors="coerce")
    if pd.notna(last) and float(last) > 0 and pd.notna(stamp):
        age = (now.tz_convert("UTC") - stamp).total_seconds()
        if -30 <= age <= 120:
            return float(last)
    bid = pd.to_numeric(ticker.get("bid"), errors="coerce")
    ask = pd.to_numeric(ticker.get("ask"), errors="coerce")
    if pd.notna(bid) and pd.notna(ask) and 0 < float(bid) <= float(ask):
        return (float(bid) + float(ask)) / 2.0
    mark = pd.to_numeric(ticker.get("markPrice"), errors="coerce")
    return float(mark) if pd.notna(mark) and float(mark) > 0 else None


async def current_market_prices(session):
    """Fetch one batch of live Kraken Futures prices for all PF contracts."""
    try:
        data = await get_json(session, BASE + "/derivatives/api/v3/tickers")
    except Exception as exc:
        logging.warning("Live ticker snapshot unavailable: %s", exc)
        return {}
    prices = {}
    for ticker in data.get("tickers", []):
        symbol = str(ticker.get("symbol") or "").upper()
        if not symbol.startswith("PF_"):
            continue
        price = ticker_market_price(ticker)
        if price is not None:
            prices[symbol] = price
    return prices


async def candles(session, symbol, timeframe, count):
    data = await get_json(
        session, f"{BASE}/api/charts/v1/trade/{symbol}/{timeframe}", {"count": count}
    )
    rows = data.get("candles", [])
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    df = df.set_index("time").sort_index()
    for col in ("open", "high", "low", "close", "volume"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["close"])


async def telegram(session, message, reply_markup=None):
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:
        logging.warning("Telegram secrets are not configured; message not delivered.")
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": chat, "text": message}
    # Inline controls are attached to this message, so the latest bot message owns the buttons.
    payload["reply_markup"] = reply_markup or report_menu_keyboard()
    # Telegram can reset transient connections; never let a report outage stop Kraken scanning.
    for attempt in range(1, 4):
        try:
            async with session.post(url, json=payload, timeout=20) as response:
                response.raise_for_status()
                result = await response.json()
                if not result.get("ok"):
                    logging.warning("Telegram rejected message: %s", result)
                    return False
                return True
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            logging.warning("Telegram send attempt %d/3 failed: %s", attempt, exc)
            if attempt < 3:
                await asyncio.sleep(attempt)
    return False


def load_state():
    try:
        state = json.loads(STATE.read_text())
        if not isinstance(state, dict):
            return {}
    except (OSError, ValueError):
        return {}
    # Migrate historical delivered-signal identities to the original 1h setup
    # timestamp. This keeps deduplication intact even after the archive is cleared.
    stable_keys = set(state.get("sent_setup_keys", []))
    for item in state.get("saved_signals", []):
        if not isinstance(item, dict):
            continue
        stamp = item.get("setup_time") or item.get("rsi_cross")
        if item.get("symbol") and item.get("side") and stamp:
            stable_keys.add(f"{item['symbol']}:{item['side']}:{stamp}")
    state["sent_setup_keys"] = sorted(stable_keys)
    return state


def save_state(state):
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2))


def save_candidates(candidates, btc_context=None, market_window=None, reserve_candidates=None):
    valid = [item for item in candidates if isinstance(item, dict) and candidate_report_eligible(item)]
    reserve = [item for item in (reserve_candidates or []) if isinstance(item, dict) and candidate_report_eligible(item)]
    snapshot = {"updated_at_tehran": tehran_now(), "count": len(valid), "candidates": valid,
                "reserve_count": len(reserve), "reserve_candidates": reserve,
                "filter_diagnostics": getattr(save_candidates, "_diagnostics", {}),
                "btc_context": btc_context or {},
                "market_window": market_window or (btc_context or {}).get("market_window", {})}
    CANDIDATES_FILE.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2))


def load_candidates():
    try:
        data = json.loads(CANDIDATES_FILE.read_text())
        if isinstance(data, list):
            snapshot = {"updated_at_tehran": "نامشخص", "candidates": data}
        else:
            snapshot = data if isinstance(data, dict) else {"candidates": []}
        # Telegram reports must never expose stale/legacy rows whose RSI ordering
        # is missing or now conflicts with their BUY/SELL direction.
        snapshot["candidates"] = [
            item for item in snapshot.get("candidates", [])
            if isinstance(item, dict) and candidate_report_eligible(item)
        ]
        snapshot["count"] = len(snapshot["candidates"])
        snapshot["reserve_candidates"] = [
            item for item in snapshot.get("reserve_candidates", [])
            if isinstance(item, dict) and candidate_report_eligible(item)
        ]
        snapshot["reserve_count"] = len(snapshot["reserve_candidates"])
        return snapshot
    except (OSError, ValueError):
        return {"candidates": []}


def merge_persisted_state(local, remote):
    """Merge scanner state with listener updates without undoing a user archive clear."""
    merged = {**remote, **local}
    local_clear = local.get("saved_signals_cleared_at")
    remote_clear = remote.get("saved_signals_cleared_at")
    clear_at = max((x for x in (local_clear, remote_clear) if x), default=None)
    local_was_cleared = bool(remote_clear and (not local_clear or remote_clear > local_clear))

    if local_was_cleared:
        signals = list(remote.get("saved_signals", [])) + [
            item for item in local.get("saved_signals", [])
            if item.get("created_at_utc") and item["created_at_utc"] > remote_clear
        ]
    else:
        signals = list(remote.get("saved_signals", [])) + list(local.get("saved_signals", []))
        if clear_at:            signals = [
                item for item in signals
                if item.get("created_at_utc") and item["created_at_utc"] > clear_at
            ]
    unique = {}
    for item in signals:
        key = item.get("signal_key")
        if key:
            unique[key] = item
    merged["saved_signals"] = list(unique.values())
    merged["saved_signals_cleared_at"] = clear_at
    merged["sent_signal_keys"] = sorted(
        set(remote.get("sent_signal_keys", [])) | set(local.get("sent_signal_keys", []))
    )
    stable_keys = set(remote.get("sent_setup_keys", [])) | set(local.get("sent_setup_keys", []))
    for item in merged.get("saved_signals", []):
        if isinstance(item, dict):
            stamp = item.get("setup_time") or item.get("rsi_cross")
            if item.get("symbol") and item.get("side") and stamp:
                stable_keys.add(f"{item['symbol']}:{item['side']}:{stamp}")
    merged["sent_setup_keys"] = sorted(stable_keys)
    if remote.get("telegram_offset") is not None or local.get("telegram_offset") is not None:
        merged["telegram_offset"] = max(            int(remote.get("telegram_offset", 0) or 0),
            int(local.get("telegram_offset", 0) or 0),
        )
    return merged


async def publish_repo_json(session, path, value, message):
    """Persist live snapshots/state to main through the GitHub contents API."""
    token = os.getenv("GITHUB_TOKEN")
    repository = os.getenv("GITHUB_REPOSITORY")
    if not token or not repository:
        logging.warning("Cannot publish %s: GitHub token/repository is missing", path)
        return None
    url = f"https://api.github.com/repos/{repository}/contents/{path}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    for attempt in range(4):
        async with session.get(url, headers=headers, params={"ref": "main"},
                               timeout=aiohttp.ClientTimeout(total=30)) as response:
            if response.status == 404:
                current = None
            else:
                response.raise_for_status()
                current = await response.json()

        outgoing = value
        if path == "state.json" and current:
            try:
                remote_raw = base64.b64decode(current.get("content", "")).decode("utf-8")
                remote_state = json.loads(remote_raw) if remote_raw else {}
            except (ValueError, json.JSONDecodeError):
                remote_state = {}
            outgoing = merge_persisted_state(value, remote_state)

        encoded = base64.b64encode(
            json.dumps(outgoing, ensure_ascii=False, indent=2).encode("utf-8")
        ).decode("ascii")
        payload = {"message": message, "content": encoded, "branch": "main"}
        if current and current.get("sha"):
            payload["sha"] = current["sha"]
        async with session.put(url, headers=headers, json=payload,
                               timeout=aiohttp.ClientTimeout(total=30)) as response:
            if response.status in (409, 422):
                if attempt < 3:
                    await asyncio.sleep(1 + attempt)
                    continue
                raise RuntimeError(f"GitHub write conflict for {path}")
            response.raise_for_status()
            await response.json()
            return outgoing
    return None


def report_menu_keyboard(symbols=None):
    """NEXUS-style inline controls: each asset opens its saved details and chart on demand."""
    symbols = list(dict.fromkeys(str(s) for s in (symbols or []) if str(s).startswith("PF_")))
    rows = []
    for i in range(0, len(symbols), 2):
        rows.append([
            {"text": f"📈 ارز | {s.replace('PF_', '')}", "callback_data": f"asset|{s}"}
            for s in symbols[i:i+2]
        ])
    rows.append([
        {"text": "₿ آخرین وضعیت بیت‌کوین", "callback_data": "report|btc"},
        {"text": "🟡 آخرین وضعیت طلا XAUT", "callback_data": "report|xaut"},
    ])
    rows.append([
        {"text": "🏆 ده ارز برتر", "callback_data": "report|top10"},
        {"text": "🧪 گزارش فیلترهای اسکن", "callback_data": "report|filters"},
    ])
    rows.append([{"text": "🧺 ارزهای سبد (برتر + رزرو)", "callback_data": "report|basket"}])
    rows.append([{"text": "🗂 سیگنال‌های ذخیره‌شده", "callback_data": "report|signals"}])
    rows.append([{"text": "🧹 پاک کردن سیگنال‌های ذخیره‌شده", "callback_data": "report|clear"}])
    return {"inline_keyboard": rows}


def format_filter_report(snapshot):
    """Show the latest scan's independent filter counts for BUY and SELL."""
    diagnostics = snapshot.get("filter_diagnostics", {})
    lines = [
        "🧪 گزارش فیلترهای اسکن یک‌ساعته",
        f"آخرین چرخه: {snapshot.get('updated_at_tehran', 'نامشخص')} تهران",
        f"تعداد ارزهای دارای جهت LogReg: {sum(int(v.get('logreg_direction', 0)) for v in diagnostics.values() if isinstance(v, dict))}",
        "اعداد هر جهت مستقل هستند؛ هر مرحله تعداد عبور/رد/داده نامشخص را نشان می‌دهد.",
    ]
    for side, title in (("BUY", "🟢 BUY | شیب مثبت LogReg"), ("SELL", "🔴 SELL | شیب منفی LogReg")):
        x = diagnostics.get(side, {})
        lines.extend([
            "",
            f"{title}",
            f"ارزهای دارای این جهت: {x.get('logreg_direction', 0)}",
            f"RSI آخرین کندل همسو: {x.get('rsi_position_aligned', 0)} | مخالف: {x.get('rsi_position_opposed', 0)} | نامشخص: {x.get('rsi_position_unknown', 0)}",
            f"شرط دو موقعیت RSI در چهار کندل و وضعیت نهایی: قبول {x.get('rsi_cross_formed', 0)} | رد {x.get('rsi_cross_not_formed', 0)} | نامشخص {x.get('rsi_cross_unknown', 0)}",
            f"عبور از مرحله RSI: {x.get('rsi_passed', 0)}",
            f"مرحله دوم MACD (فقط روی قبول‌شده‌های RSI) — همسو: {x.get('macd_aligned', 0)} | مخالف: {x.get('macd_opposed', 0)} | نامشخص: {x.get('macd_unknown', 0)}",
            f"Technical Rating همسو: {x.get('technical_rating_aligned', 0)} | مخالف: {x.get('technical_rating_opposed', 0)} | نامشخص: {x.get('technical_rating_unknown', 0)}",
            f"عبور از تمام فیلترهای 1h: {x.get('all_oscillator_filters_pass', 0)}",
        ])
    if not diagnostics:
        lines.append("\n⚠️ هنوز گزارش تشخیصی معتبری در snapshot ذخیره نشده است.")
    return "\n".join(lines)


def technical_rating_dot(value):
    """Match NEXUS SMC: green bullish, red bearish, yellow neutral, white unavailable."""
    return {"BULLISH": "🟢", "BEARISH": "🔴", "NEUTRAL": "🟡"}.get(value, "⚪")


def format_candidate_report(snapshot, now=None):
    candidates = [
        item for item in snapshot.get("candidates", [])
        if isinstance(item, dict) and candidate_report_eligible(item)
    ]
    lines = [f"🏆 ده ارز برتر | آخرین به‌روزرسانی: {snapshot.get('updated_at_tehran', 'نامشخص')} تهران",
             f"تعداد واجد شرایط: {len(candidates)}",
             "راهنمای دایره‌ها: 🟢 صعودی | 🔴 نزولی | 🟡 خنثی | ⚪ داده ناموجود",
             format_btc_signal_context(snapshot.get("btc_context") or {}, now)]
    for n, x in enumerate(candidates, 1):
        side = "🟢 BUY" if x.get("side") == "BUY" else "🔴 SELL"
        fatigue = x.get("hourly_fatigue_score")
        fatigue_text = f"{fatigue}/100" if fatigue is not None else (
            f"نامشخص ({x.get('hourly_fatigue_reason') or 'علت ثبت نشده'})"
        )
        ratings = x.get("technical_ratings_all") or {}
        rating_text = " | ".join(
            f"{tf} {technical_rating_dot(ratings.get(tf))}"
            for tf in ("5m", "15m", "30m", "1h", "4h", "1d")
        )
        lines.append(
            f"{n}. {side} {x.get('symbol', '?')} | امتیاز میانگین: {_display_number(x.get('average_score'), 1)}/100\n"
            f"خستگی 1h: {fatigue_text}\n"
            f"Technical Rating: {rating_text}\n"
            f"تریگر 15m: {trigger_mark(x.get('trigger_15m_pass', bool(x.get('trigger_15m'))))} | "
            f"تریگر 5m: {trigger_mark(x.get('trigger_5m_pass', bool(x.get('trigger_5m'))))}"
        )
    if not candidates:
        lines.append("در آخرین چرخه ارز واجد شرایطی پیدا نشد.")
    return "\n".join(lines)


def elapsed_duration(timestamp, now=None):
    if not timestamp: return 'نامشخص'
    try:
        event = pd.Timestamp(timestamp)
        event = event.tz_localize('UTC') if event.tzinfo is None else event.tz_convert('UTC')
        current = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz='UTC')
        current = current.tz_localize('UTC') if current.tzinfo is None else current.tz_convert('UTC')
        seconds = max(0, int((current - event).total_seconds()))
    except (TypeError, ValueError, OverflowError): return 'نامشخص'
    hours, remainder = divmod(seconds, 3600)
    minutes = remainder // 60
    return f'{hours} ساعت و {minutes} دقیقه' if hours else f'{minutes} دقیقه'

def latest_rsi_cross_index(d):
    """Return the positional index of the latest adjacent, valid RSI/Signal cross."""
    if d is None or len(d) < 2 or not {'rsi', 'rsi_sig'}.issubset(d.columns):
        return None
    diff = (
        pd.to_numeric(d['rsi'], errors='coerce')
        - pd.to_numeric(d['rsi_sig'], errors='coerce')
    ).to_numpy(dtype=float)
    for i in range(len(diff) - 1, 0, -1):
        previous, current = diff[i - 1], diff[i]
        if not (np.isfinite(previous) and np.isfinite(current)):
            continue
        if previous == 0 or current == 0:
            continue
        if (previous < 0 < current) or (previous > 0 > current):
            return i
    return None


def latest_rsi_cross_time(d):
    index = latest_rsi_cross_index(d)
    return d.index[index].isoformat() if index is not None else None


def build_btc_signal_context(d, technical_rating=None):
    result = {
        'btc_rsi_direction': 'نامشخص',
        'btc_rsi_relation': 'نامشخص',
        'btc_rsi_value': None,
        'btc_rsi_signal': None,
        'btc_rsi_cross_time': None,
        'btc_rsi_cross_axis_position': 'نامشخص',
        'btc_rsi_cross_price': None,
        'btc_rsi_cross_lr_mid': None,
        'btc_lr_mid': None,
        'btc_lr_slope_pct': None,
        'btc_lr_slope_direction': 'نامشخص',
        'btc_last_close': None,
        'btc_last_close_lr_mid': None,
        'btc_last_close_axis_position': 'نامشخص',
        'btc_macd_value': None,
        'btc_macd_signal': None,
        'btc_macd_relation': 'نامشخص',
        'btc_macd_hist': None,
        'btc_macd_hist_slope': None,
        'btc_macd_zero_position': 'نامشخص',
        'btc_technical_ratings_all': (technical_rating or {}).get('ratings', {}) or {},
    }
    if d is None or d.empty:
        return result
    try:
        latest = d.iloc[-1]
        rsi, signal = float(latest['rsi']), float(latest['rsi_sig'])
        if np.isfinite(rsi) and np.isfinite(signal):
            result['btc_rsi_value'] = rsi
            result['btc_rsi_signal'] = signal
            result['btc_rsi_relation'] = (
                'RSI بالاتر از Signal' if rsi > signal
                else 'RSI پایین‌تر از Signal' if rsi < signal
                else 'RSI برابر Signal'
            )
            if rsi != signal:
                result['btc_rsi_direction'] = 'صعودی' if rsi > signal else 'نزولی'
    except (KeyError, TypeError, ValueError):
        pass
    try:
        mid, slope = float(latest['lr_mid']), float(latest['lr_slope_pct'])
        if np.isfinite(mid):
            result['btc_lr_mid'] = mid
        if np.isfinite(slope):
            result['btc_lr_slope_pct'] = slope
            result['btc_lr_slope_direction'] = (
                'مثبت و رو به بالا' if slope > 0
                else 'منفی و رو به پایین' if slope < 0
                else 'تقریباً افقی'
            )
    except (KeyError, TypeError, ValueError):
        pass
    # Latest closed 1h candle position versus the current LogReg midline.
    try:
        last_close, last_mid = float(latest['close']), float(latest['lr_mid'])
        if np.isfinite(last_close) and np.isfinite(last_mid):
            result['btc_last_close'] = last_close
            result['btc_last_close_lr_mid'] = last_mid
            result['btc_last_close_axis_position'] = (
                'بالاتر از خط میانی' if last_close > last_mid
                else 'پایین‌تر از خط میانی' if last_close < last_mid
                else 'روی خط میانی'
            )
    except (KeyError, TypeError, ValueError):
        pass
    try:
        macd_value, macd_signal = float(latest['macd']), float(latest['macd_sig'])
        hist = float(latest['macd_hist'])
        previous_hist = float(d['macd_hist'].iloc[-2]) if len(d) >= 2 else float('nan')
        if all(np.isfinite(v) for v in (macd_value, macd_signal, hist)):
            result.update({
                'btc_macd_value': macd_value,
                'btc_macd_signal': macd_signal,
                'btc_macd_relation': (
                    'MACD بالاتر از Signal' if macd_value > macd_signal
                    else 'MACD پایین‌تر از Signal' if macd_value < macd_signal
                    else 'MACD برابر Signal'
                ),
                'btc_macd_hist': hist,
                'btc_macd_zero_position': (
                    'مثبت' if hist > 0 else 'منفی' if hist < 0 else 'صفر'
                ),
            })
            if np.isfinite(previous_hist):
                result['btc_macd_hist_slope'] = hist - previous_hist
    except (KeyError, TypeError, ValueError):
        pass
    cross_index = latest_rsi_cross_index(d)
    if cross_index is not None:
        result['btc_rsi_cross_time'] = d.index[cross_index].isoformat()
        try:
            cross = d.iloc[cross_index]
            price, mid = float(cross['close']), float(cross['lr_mid'])
            if np.isfinite(price) and np.isfinite(mid):
                result['btc_rsi_cross_price'] = price
                result['btc_rsi_cross_lr_mid'] = mid
                result['btc_rsi_cross_axis_position'] = (
                    'بالای محور میانی' if price > mid
                    else 'زیر محور میانی' if price < mid
                    else 'روی محور میانی'
                )
        except (KeyError, TypeError, ValueError):
            pass
    return result


def format_btc_signal_context(btc, now=None):
    btc = btc or {}
    slope = btc.get('btc_lr_slope_pct')
    slope_text = (
        f"{float(slope):+.5f}% ({btc.get('btc_lr_slope_direction', 'نامشخص')})"
        if isinstance(slope, (int, float)) and np.isfinite(float(slope))
        else "ناموجود"
    )
    cross_position = btc.get('btc_rsi_cross_axis_position', 'نامشخص')
    cross_price = _display_number(btc.get('btc_rsi_cross_price'), 8)
    cross_mid = _display_number(btc.get('btc_rsi_cross_lr_mid'), 8)
    return (
        "━━ وضعیت بیت‌کوین | 1h ━━\n"
        f"آخرین تقاطع RSI: {elapsed_duration(btc.get('btc_rsi_cross_time'), now)} قبل"
        f" | محل تقاطع: {cross_position} (قیمت {cross_price} / محور {cross_mid})\n"
        f"وضعیت فعلی دو خط RSI: RSI {_display_number(btc.get('btc_rsi_value'), 2)} در برابر Signal {_display_number(btc.get('btc_rsi_signal'), 2)}؛ {btc.get('btc_rsi_relation', btc.get('btc_rsi_direction', 'نامشخص'))}\n"
        f"موقعیت آخرین کندل بسته‌شده 1h: قیمت {_display_number(btc.get('btc_last_close'), 8)} در برابر خط میانی LogReg {_display_number(btc.get('btc_last_close_lr_mid'), 8)}؛ {btc.get('btc_last_close_axis_position', 'نامشخص')}\n"
        f"شیب محور میانی LogReg: {slope_text}\n"
        f"━━ MACD بیت‌کوین | 1h ━━\n"
        f"MACD: {_display_number(btc.get('btc_macd_value'), 8)} | Signal: {_display_number(btc.get('btc_macd_signal'), 8)}؛ {btc.get('btc_macd_relation', 'نامشخص')}\n"
        f"هیستوگرام: {_display_number(btc.get('btc_macd_hist'), 8)} ({btc.get('btc_macd_zero_position', 'نامشخص')})"
        + (
            f" | تغییر نسبت به کندل قبل: {float(btc['btc_macd_hist_slope']):+.8g}"
            if isinstance(btc.get('btc_macd_hist_slope'), (int, float))
            and np.isfinite(float(btc['btc_macd_hist_slope'])) else ""
        )
    )

async def send_btc_status(session, state=None):
    """Send a fresh BTC 1h context report followed by the standard BTC chart."""
    btc_frame = await candles(session, "PF_XBTUSD", "1h", LOOKBACK + 35)
    btc_closed = closed_candles(btc_frame, 3600)
    btc_data = (
        indicators(btc_closed)
        if btc_closed is not None and len(btc_closed) >= LOOKBACK else None
    )
    try:
        btc_ratings = await fetch_local_technical_ratings(session, ["PF_XBTUSD"], candles, closed_candles, asyncio.Semaphore(6))
    except Exception as exc:
        logging.warning("BTC Technical Rating unavailable for manual status: %s", exc)
        btc_ratings = {}
    context = build_btc_signal_context(
        btc_data, btc_ratings.get("PF_XBTUSD", {})
    )
    message = (
        "₿ آخرین وضعیت بیت‌کوین | PF_XBTUSD\n"
        + format_btc_signal_context(context)
        + "\nTechnical Rating بیت‌کوین (5m، 15m، 30m، 1h، 4h، 1d): "
        + " ".join(
            technical_rating_dot((context.get("btc_technical_ratings_all") or {}).get(tf))
            for tf in ("5m", "15m", "30m", "1h", "4h", "1d")
        )
    )
    delivered = await telegram(
        session, message,
        report_menu_keyboard([
            item.get("symbol") for item in load_candidates().get("candidates", [])
            if item.get("symbol")
        ]),
    )
    if not delivered:
        raise RuntimeError("ارسال گزارش وضعیت بیت‌کوین در تلگرام ناموفق بود.")
    await send_chart(session, "PF_XBTUSD", state)
    return context


def format_signal_message(entry, btc_context=None, now=None):
    btc = btc_context or {}
    side = entry.get('side')
    side_label = 'BUY' if side == 'BUY' else 'SELL'
    ratings = entry.get('technical_ratings_all') or {}
    rating_text = ' '.join(technical_rating_dot(ratings.get(tf)) for tf in ('5m', '15m', '30m', '1h', '4h', '1d'))
    btc_ratings = btc.get('btc_technical_ratings_all') or {}
    btc_rating_text = ' '.join(technical_rating_dot(btc_ratings.get(tf)) for tf in ('5m', '15m', '30m', '1h', '4h', '1d'))
    zone_text = (f"{float(entry['zone_low']):.8g} تا {float(entry['zone_high']):.8g}"
                 if entry.get('zone_low') is not None and entry.get('zone_high') is not None else 'باکس حمایت/مقاومت در دسترس نیست')
    return (
        f'📣 سیگنال خودکار\n'
        f'{rating_text} | {entry.get("symbol", "?")} | ستاپ {side_label}\n'
        f'قیمت ورود: {float(entry["price"]):.8g}\n'
        f'حد ضرر: {float(entry["stop_loss"]):.8g}\n'
        f'فاصله استاپ: {float(entry["stop_distance_pct"]):.3f}%\n'
        f'اهرم محاسباتی: {float(entry["leverage"]):.2f}x (زیان مارجین در استاپ ≈ 30%)\n'
        f'حد سود تخمینی 24h: {float(entry["tp_24h"]):.8g}\n'
        f'نسبت سود به زیان: 1:{float(entry["risk_reward"]):.2f}\n'
        f'شیب علامت‌دار محور میانی LogReg یک‌ساعته: {float(entry["logreg_slope_pct"]):+.5f}%\n'
        f'باکس حمایت/مقاومت ۱۰ کندل 1h: {zone_text}\n'
        f'محور میانی LogReg: {float(entry["lr_mid"]):.8g}\n'
        f'موقعیت RSI 1h: RSI {float(entry["rsi_value"]):.2f} در برابر Signal {float(entry["rsi_signal"]):.2f}؛ {rsi_position_description(entry)}\n'
        f'تقاطع RSI 1h: قیمت کندل تقاطع {float(entry["rsi_cross_price"]):.8g} | محور همان کندل {float(entry["rsi_cross_lr_mid"]):.8g} | {entry["rsi_cross_axis_position"]}\n'
        f'تقاطع MACD 1h: {elapsed_duration(entry.get("macd_cross"), now)} قبل؛ محل تقاطع {entry.get("macd_cross_zero_position", "نامشخص")} (MACD { _display_number(entry.get("macd_cross_value"), 6)} / Signal {_display_number(entry.get("macd_cross_signal"), 6)})\n'
        f'موقعیت MACD 1h: شیب هیستوگرام {float(entry.get("macd_hist_slope", float("nan"))):+.6g}؛ {macd_position_description(entry)}\n'
        f'خستگی جهت‌دار 1h: {entry.get("hourly_fatigue_score", "ناموجود")}/100 | وضعیت: {entry.get("hourly_fatigue_status", "نامشخص")} | گروه شواهد: {entry.get("hourly_fatigue_evidence_groups", "ناموجود")}\n'
        f'زمان تهران: {tehran_now()}\n'
        'اهرم نظری است؛ کارمزد، فاندینگ، لغزش و سقف اهرم صرافی لحاظ نشده است.\n'
        f'مدت گذشته از تریگر 15m: {elapsed_duration(entry.get("trigger_15m"), now)}\n'
        f'مدت گذشته از تریگر 5m: {elapsed_duration(entry.get("trigger_5m"), now)}\n'
        f'مدت گذشته از تقاطع RSI یک‌ساعته ارز: {elapsed_duration(entry.get("rsi_cross"), now)}\n'
        f'{format_btc_signal_context(btc, now)}\nشش دایره Technical Rating بیت‌کوین (5m، 15m، 30m، 1h، 4h، 1d): {btc_rating_text}'
    )

def signal_already_sent(state, symbol, key, side=None, setup_time=None):
    """Deduplicate by the original RSI-cross setup, not the changing scan candle."""
    if state.get(symbol) == key or key in state.get("sent_signal_keys", []):
        return True
    if setup_time and side:
        stable_key = f"{symbol}:{side}:{setup_time}"
        if stable_key in state.get("sent_setup_keys", []):
            return True
        if any(
            isinstance(item, dict)
            and item.get("symbol") == symbol
            and item.get("side") == side
            and (item.get("setup_time") or item.get("rsi_cross")) == setup_time
            for item in state.get("saved_signals", [])
        ):
            return True
    return any(
        isinstance(item, dict) and item.get("signal_key") == key
        for item in state.get("saved_signals", [])
    )


def archive_signal(state, entry, key, btc_context=None):
    """Store an immutable copy of the exact trade plan and BTC context delivered."""
    history = state.setdefault("saved_signals", [])
    setup_time = entry.get("setup_time") or entry.get("rsi_cross")
    stable_key = (
        f"{entry.get('symbol')}:{entry.get('side')}:{setup_time}"
        if entry.get("symbol") and entry.get("side") and setup_time else None
    )
    if any(x.get("signal_key") == key for x in history):
        return False
    if stable_key and stable_key in state.setdefault("sent_setup_keys", []):
        return False
    saved = dict(entry)
    saved["btc_context"] = dict(btc_context or {})
    saved["created_at_tehran"] = tehran_now()
    saved["created_at_utc"] = datetime.now(timezone.utc).isoformat()
    saved["signal_key"] = key
    history.append(saved)
    keys = state.setdefault("sent_signal_keys", [])
    if key not in keys:
        keys.append(key)
    if stable_key:
        stable_keys = state.setdefault("sent_setup_keys", [])
        if stable_key not in stable_keys:
            stable_keys.append(stable_key)
    return True


def _saved_checkpoint_price(signal, hours):
    """Read an archived price checkpoint without deriving or fabricating missing data."""
    checks = signal.get("price_checks") or signal.get("checkpoints") or {}
    if isinstance(checks, dict):
        for key in (f"{hours}h", str(hours), f"{hours}_hour"):
            value = checks.get(key)
            if isinstance(value, dict):
                value = value.get("price")
            if value is not None:
                return value
    for key in (
        f"price_{hours}h", f"price_after_{hours}h",
        f"price_at_{hours}h", f"price_{hours}_hours",
    ):
        if signal.get(key) is not None:
            return signal[key]
    return None


def _saved_first_touch(signal):
    value = (
        signal.get("first_touch")
        or signal.get("first_touch_result")
        or signal.get("first_hit")
        or signal.get("first_result")
    )
    if isinstance(value, dict):
        value = value.get("type") or value.get("result") or value.get("status")
    normalized = str(value or "").strip().upper()
    if normalized in ("SL", "STOP", "STOP_LOSS", "STOPLOSS", "LOSS") or "🟥 SL" in normalized or normalized.startswith("SL "):
        return "🟥 SL (حد ضرر زودتر لمس شد)"
    if normalized in ("TP", "TAKE_PROFIT", "TAKEPROFIT", "PROFIT", "TARGET") or "🟩 TP" in normalized or normalized.startswith("TP "):
        return "🟩 TP (حد سود زودتر لمس شد)"
    return "⏳ هنوز هیچ‌کدام لمس نشده"


def _saved_signal_marker(signal):
    direction = "🟢🟢" if signal.get("side") == "BUY" else "🔴🔴"
    if any(signal.get(key) is True for key in (
        "daily_top10", "is_daily_top10", "daily_top10_member",
    )):
        direction += "🟣"
    return direction


def format_saved_signal(x, n=None, btc_fallback=None):
    """NEXUS-style compact archived-signal line; keep missing checkpoints as dashes."""
    checkpoints = []
    for hours, label in ((1, "۱ساعت"), (6, "۶ساعت"), (12, "۱۲ساعت"), (24, "۲۴ساعت")):
        value = _saved_checkpoint_price(x, hours)
        price = "—" if value is None else _display_number(value, 8).rstrip("0").rstrip(".")
        checkpoints.append(f"{label}: {price}")
    return (
        f"{_saved_signal_marker(x)} {x.get('symbol', '?')} | "
        f"صدور: {_display_number(x.get('price'), 8).rstrip('0').rstrip('.')} | "
        f"SL: {_display_number(x.get('stop_loss'), 8).rstrip('0').rstrip('.')} | "
        f"TP: {_display_number(x.get('tp_24h'), 10).rstrip('0').rstrip('.')} | "
        + " | ".join(checkpoints)
        + f" | اولین برخورد: {_saved_first_touch(x)}"
    )


def format_latest_saved_signal(signal):
    return (
        f"آخرین سیگنال ذخیره‌شده:\n"
        f"{_saved_signal_marker(signal)} {signal.get('symbol', '?')} | "
        f"SL: {_display_number(signal.get('stop_loss'), 8).rstrip('0').rstrip('.')} | "
        f"TP: {_display_number(signal.get('tp_24h'), 10).rstrip('0').rstrip('.')} | "
        f"نتیجه اولین برخورد: "
        f"{'🟩 TP' if '🟩 TP' in _saved_first_touch(signal) else '🟥 SL' if '🟥 SL' in _saved_first_touch(signal) else '⏳ باز'}"
    )


async def send_saved_signals(session, state):
    saved = state.get("saved_signals", [])
    snapshot = load_candidates()
    current = snapshot.get("candidates", [])
    current_symbols = [x.get("symbol") for x in current if x.get("symbol")]
    if not saved:
        delivered = await telegram(
            session, "🗂 هنوز سیگنالی ذخیره نشده است.",
            report_menu_keyboard(current_symbols),
        )
        if not delivered:
            raise RuntimeError("Saved-signal empty report was not delivered")
        return
    for start in range(0, len(saved), 12):
        batch = saved[start:start+12]
        batch_symbols = [
            item.get("symbol") for item in batch
            if isinstance(item, dict) and item.get("symbol")
        ]
        keyboard = report_menu_keyboard(list(dict.fromkeys(current_symbols + batch_symbols)))
        lines = [format_saved_signal(item) for item in batch]
        if start + len(batch) >= len(saved):
            lines.extend(["", format_latest_saved_signal(saved[-1])])
        delivered = await telegram(
            session, "\n".join(lines), keyboard,
        )
        if not delivered:
            raise RuntimeError(f"Saved-signal report batch {start//12 + 1} was not delivered")


def format_candidate_detail(candidate, snapshot):
    side = "🟢 BUY" if candidate.get("side") == "BUY" else "🔴 SELL"
    low, high = candidate.get("zone_low"), candidate.get("zone_high")
    zone = f"{float(low):.8g} تا {float(high):.8g}" if low is not None and high is not None else "باکس حمایت/مقاومت در دسترس نیست"
    live_price = f"{float(candidate['last_price']):.8g}" if candidate.get("last_price") is not None else "در دسترس نیست"
    ratings = candidate.get("technical_ratings_all") or {}
    rating_text = " ".join(
        f"{tf} {technical_rating_dot(ratings.get(tf))}"
        for tf in ("5m", "15m", "30m", "1h", "4h", "1d")
    )
    return (
        f"📊 جزئیات {candidate.get('symbol', '?')} | {side}\n"
        f"Technical Rating: {rating_text}\n"
        f"رتبه در فهرست: {candidate.get('rank', '?')} از {snapshot.get('count', len(snapshot.get('candidates', [])))}\n"
        f"امتیاز میانگین رتبه‌بندی: {float(candidate.get('average_score', 0)):.1f}/100\n"
        f"امتیاز نزدیکی به {'کف' if candidate.get('side') == 'BUY' else 'سقف'} ۲۴ساعت: {float(candidate.get('proximity_score', 0)):.1f}/100 | فاصله: {float(candidate.get('distance_from_24h_extreme_pct', candidate.get('distance_from_day_low_pct', 0))):.3f}%\n"
        f"امتیاز شیب LogReg: {float(candidate.get('slope_score', 0)):.1f}/100 | قدرت شیب جهت‌دار: {float(candidate.get('rank_score', 0)):.5f}% (شیب علامت‌دار: {float(candidate.get('logreg_slope_pct', 0)):.5f}%)\n"
        f"کف/سقف قیمت ۲۴ساعت: {float(candidate.get('day_low_24h', 0)):.8g} / {float(candidate.get('day_high_24h', 0)):.8g}\n"
        f"قیمت آخرین کندل بسته‌شده: {float(candidate.get('price', 0)):.8g}\n"
        f"قیمت زنده بازار: {live_price}\n"
        f"محور میانی LogReg: {float(candidate.get('lr_mid', 0)):.8g}\n"
        f"موقعیت RSI 1h: RSI {_display_number(candidate.get('rsi_value'), 2)} در برابر Signal {_display_number(candidate.get('rsi_signal'), 2)}؛ {rsi_position_description(candidate)}\n"
        f"تقاطع RSI: {candidate.get('rsi_cross', '?')} | قیمت تقاطع: {_display_number(candidate.get('rsi_cross_price'), 8)} | محور میانی همان لحظه: {_display_number(candidate.get('rsi_cross_lr_mid'), 8)} ({candidate.get('rsi_cross_axis_position', 'نامشخص')})\n"
        f"RSI/Signal لحظه تقاطع: {_display_number(candidate.get('rsi_cross_rsi'), 2)} / {_display_number(candidate.get('rsi_cross_signal'), 2)}\n"
        f"تقاطع MACD 1h: {elapsed_duration(candidate.get('macd_cross'))} قبل؛ محل تقاطع {candidate.get('macd_cross_zero_position', 'نامشخص')} (MACD {_display_number(candidate.get('macd_cross_value'), 6)} / Signal {_display_number(candidate.get('macd_cross_signal'), 6)})\n"
        f"موقعیت MACD 1h: شیب هیستوگرام {_display_number(candidate.get('macd_hist_slope'), 6)}؛ {macd_position_description(candidate)}\n"
        f"باکس حمایت/مقاومت ۱۰ کندل 1h: {zone}\n"
        f"نمایش باکس تا: {candidate.get('zone_valid_until', 'نامشخص')} | اعتبار ورود تا: {candidate.get('signal_valid_until', 'نامشخص')}\n"
        f"{format_btc_signal_context(snapshot.get('btc_context') or {})}\n"
        f"آخرین ذخیره فهرست: {snapshot.get('updated_at_tehran', 'نامشخص')} تهران"
    )


async def handle_asset_callback(session, state, symbol):
    """NEXUS-style lazy detail action: read the saved top-10 row, then send its chart."""
    if not symbol.startswith("PF_") or len(symbol) > 32:
        await telegram(session, "⚠️ شناسه ارز معتبر نیست.")
        return
    snapshot = load_candidates()
    candidates = snapshot.get("candidates", [])
    candidate = next((item for item in candidates
                      if item.get("symbol") == symbol and candidate_report_eligible(item)), None)
    if candidate is not None:
        await telegram(session, format_candidate_detail(candidate, snapshot), report_menu_keyboard([symbol]))
    else:
        archived = next((
            item for item in state.get("saved_signals", [])
            if isinstance(item, dict) and item.get("symbol") == symbol
        ), None)
        if archived is None:
            await telegram(session, f"ℹ️ {symbol} از فهرست فعلی خارج شده است؛ تصویر بر اساس داده‌های جاری بازار ارسال می‌شود.")
        else:
            await telegram(session, format_saved_signal(archived, 1, snapshot.get("btc_context") or {}), report_menu_keyboard([symbol]))
    try:
        await send_chart(session, symbol, state)
    except Exception as exc:
        await telegram(session, f"⚠️ ساخت تصویر {symbol} ناموفق بود: {type(exc).__name__}: {str(exc)[:250]}")


async def handle_report_callback(session, state, action):
    if action == "basket":
        snap = load_candidates()
        basket = build_signal_basket(snap.get("candidates", []), snap.get("reserve_candidates", []))
        symbols = [x.get("symbol") for x in basket]
        await telegram(session, format_basket_report(snap), report_menu_keyboard(symbols))
    elif action == "top10":
        snap = load_candidates()
        symbols = [x.get("symbol") for x in snap.get("candidates", []) if x.get("symbol")]
        await telegram(session, format_candidate_report(snap), report_menu_keyboard(symbols))
    elif action == "filters":
        snap = load_candidates()
        symbols = [x.get("symbol") for x in snap.get("candidates", []) if x.get("symbol")]
        await telegram(session, format_filter_report(snap), report_menu_keyboard(symbols))
    elif action == "signals":
        await send_saved_signals(session, state)
    elif action == "clear":
        keyboard = {"inline_keyboard": [
            [{"text": "بله، پاک شود", "callback_data": "report|clear_yes"},
             {"text": "انصراف", "callback_data": "report|clear_no"}],
            [{"text": "🏆 ده ارز برتر", "callback_data": "report|top10"},
             {"text": "🗂 سیگنال‌های ذخیره‌شده", "callback_data": "report|signals"}],
            [{"text": "🧹 پاک کردن سیگنال‌های ذخیره‌شده", "callback_data": "report|clear"}],
        ]}
        await telegram(session, "⚠️ آیا تمام سوابق سیگنال‌های ذخیره‌شده پاک شوند؟ فهرست ده ارز و ستاپ‌های فعال حفظ می‌شوند.", keyboard)
    elif action == "clear_yes":
        removed = len(state.get("saved_signals", []))
        state["saved_signals"] = []
        await telegram(session, f"✅ سوابق {removed} سیگنال پاک شد. فهرست ده ارز و ستاپ‌های فعال حفظ شدند.", report_menu_keyboard())
    elif action == "clear_no":
        await telegram(session, "عملیات پاک کردن لغو شد.", report_menu_keyboard())


async def scan_hourly_symbol(session, sem, symbol, state, market_prices=None, technical_ratings=None):
    async with sem:
        try:
            frame = await candles(session, symbol, "1h", LOOKBACK + 35)
            if frame is None:
                return None
            closed = closed_candles(frame, 3600)
            if closed is None or len(closed) < LOOKBACK:
                return None
            d = indicators(closed)
            if d.empty or not np.isfinite(pd.to_numeric(pd.Series([d.lr_slope_pct.iloc[-1]]), errors="coerce").iloc[0]):
                return None
            rating = (technical_ratings or {}).get(symbol, {})
            state.setdefault("filter_diagnostics", {})[symbol] = hourly_filter_diagnostic(d, rating)
            # Keep the 1h close for signal math; use the live ticker only for zone eligibility.
            current_price = (
                (market_prices or {}).get(symbol)
                if market_prices is not None else float(closed.close.iloc[-1])
            )
            current_slope = float(d.lr_slope_pct.iloc[-1])
            # One-time migration of older SMC/pivot boxes to the fixed 10x1h candle box.
            prior = state.setdefault("active_setups", {}).get(symbol)
            if prior and not str(prior.get("zone_source", "")).startswith("last_10x1h_"):
                refreshed_zone = build_price_zone(closed, prior.get("side"), float(d.lr_mid.iloc[-1]))
                if refreshed_zone:
                    prior.update(refreshed_zone)
                    prior["box_created_at"] = refreshed_zone["zone_created_at"]
            detected = detect_hourly(closed, d)
            setup = update_active_setups(
                state, detected, symbol, current_price, current_slope,
                require_rsi=False, require_macd=False,
            )
            if not setup or not setup.get("eligible"):
                return None
            # Keep the RSI-cross setup for three hours even before a box touch.
            # Afterwards require a live box touch and both directional triggers
            # on closed 15m/5m candles before it can remain in the ranked universe.
            cross_age = setup_timestamp_age_hours(setup.get("setup_time"))
            if cross_age >= 3.0:
                if not setup.get("in_zone"):
                    return None
                # On the later return to the fixed 1h box, re-check the same
                # two-closed-bar histogram-tip slope and current RSI line order.
                # This is separate from, and does not alter, the 15m/5m triggers.
                if not hourly_box_reentry_matches_side(setup, d):
                    return None
                try:
                    frame15 = await candles(session, symbol, "15m", 100)
                    trigger_now = pd.Timestamp.now(tz="UTC")
                    if not trigger_15m(frame15, setup.get("side"), rsi_cross_time=setup.get("rsi_cross")):
                        return None
                    frame5 = await candles(session, symbol, "5m", 100)
                    frame5 = closed_candles(frame5, 5 * 60, pd.Timestamp.now(tz="UTC"))
                    if not trigger_5m(frame5, setup.get("side")):
                        return None
                except Exception as exc:
                    logging.warning("%s retained setup box-trigger check failed: %s", symbol, exc)
                    return None
            # Technical Rating is report-only: retain its value and diagnostic
            # classification, but never use it to include/exclude a candidate.
            rating_1h = rating.get("ratings", {}).get("1h")
            setup["technical_rating_1h"] = rating_1h
            setup["technical_ratings_all"] = dict(rating.get("ratings", {}))
            setup["technical_rating_source"] = rating.get("source", "Kraken OHLCV local 26-vote")
            setup["technical_rating_status"] = rating.get("status", "unavailable")
            # Backfill cross-candle values for setups created before those report
            # fields existed; recover only from the exact stored closed-candle timestamp.
            if setup.get("rsi_cross") and not setup.get("rsi_cross_price"):
                setup.update(cross_snapshot_from_indicators(
                    d, setup.get("side"), setup.get("rsi_cross")
                ))
            # Refresh live oscillator values for display only. The original
            # qualifying RSI cross and MACD histogram-tip evidence remain immutable;
            # a later oscillator wiggle must not erase the stored support/resistance box.
            live_rsi = indicator_line_snapshot(d)
            for field in ("rsi_value", "rsi_signal", "macd_value", "macd_signal"):
                if live_rsi.get(field) is not None:
                    setup[field] = live_rsi[field]
            # Compare BUYs with the 24h low and SELLs with the 24h high,
            # using the last 24 CLOSED 1h candles and the live market price.
            day_window = closed.iloc[-24:]
            day_low = float(day_window.low.astype(float).min())
            day_high = float(day_window.high.astype(float).max())
            if (current_price is None or not np.isfinite(float(current_price))
                    or float(current_price) <= 0 or day_low <= 0 or day_high <= 0):
                return None
            side = setup.get("side")
            # Report the exact NEXUS SMC 1H fatigue score for this candidate.
            # It is informational in top-10; the signal stage rechecks and blocks it.
            fatigue_report = evaluate_hourly_fatigue(
                closed.reset_index().to_dict("records"),
                "bullish" if side == "BUY" else "bearish",
            )
            setup["hourly_fatigue_score"] = fatigue_report.get("score")
            setup["hourly_fatigue_status"] = fatigue_report.get("status", "unknown")
            if not hourly_fatigue_allows_candidate(fatigue_report):
                logging.info("%s %s candidate rejected: 1h fatigue status=%s",
                             symbol, side, fatigue_report.get("status", "unknown"))
                return None
            setup["hourly_fatigue_reason"] = fatigue_report.get("reason")
            setup["hourly_fatigue_evidence_groups"] = fatigue_report.get("evidence_group_count")
            if fatigue_report.get("status") == "unknown":
                logging.warning("%s %s 1h fatigue unknown: %s (closed_candles=%d)",
                                symbol, side, fatigue_report.get("reason"), len(closed))
            # Convert signed LogReg slope into directional strength: positive BUY
            # slope, or increasingly negative SELL slope, earns a higher score.
            directional_slope = current_slope if side == "BUY" else -current_slope
            if not np.isfinite(directional_slope) or directional_slope <= 0:
                return None
            # Set the live signed LogReg slope before the final eligibility gate:
            # the fixed RSI-cross evidence is checked against this current slope.
            setup["logreg_slope_pct"] = float(current_slope)
            # Ranking uses immutable discovery RSI/MACD evidence plus the
            # still-aligned live LogReg slope; later oscillator wiggles do not erase the box.
            if not candidate_report_eligible(setup):
                return None
            setup["rank_score"] = float(directional_slope)
            reference_24h = day_low if side == "BUY" else day_high
            distance_from_extreme_pct = (
                max(0.0, (float(current_price) - day_low) / day_low * 100.0)
                if side == "BUY"
                else max(0.0, (day_high - float(current_price)) / day_high * 100.0)
            )
            setup["day_low_24h"] = day_low
            setup["day_high_24h"] = day_high
            setup["reference_24h_price"] = reference_24h
            setup["distance_from_24h_extreme_pct"] = distance_from_extreme_pct
            # Keep the legacy field populated for older report consumers.
            setup["distance_from_day_low_pct"] = distance_from_extreme_pct
            return {**setup, "symbol": symbol}
        except Exception as exc:
            logging.warning("1h %s: %s", symbol, exc)
            return None


def calculate_trade_plan(side, entry, hourly_last10, lr_mid, lr_slope_log):
    """Build a stop/target/leverage plan; 30% is margin loss at stop, before costs."""
    if not hourly_last10 or entry <= 0:
        return None
    stop = min(float(x["low"]) for x in hourly_last10) if side == "BUY" else max(float(x["high"]) for x in hourly_last10)
    risk = entry - stop if side == "BUY" else stop - entry
    if risk <= 0:
        return None
    tp = float(lr_mid) * float(np.exp(float(lr_slope_log) * 24))
    if (side == "BUY" and tp <= entry) or (side == "SELL" and tp >= entry):
        return None
    risk_fraction = risk / entry
    reward = tp - entry if side == "BUY" else entry - tp
    return {
        "stop_loss": stop, "tp_24h": tp, "leverage": 0.30 / risk_fraction,
        "stop_distance_pct": risk_fraction * 100.0,
        "risk_reward": reward / risk,
        "stop_reference": "lowest_10x1h" if side == "BUY" else "highest_10x1h",
    }


async def check_entry(session, sem, candidate, market_prices=None):
    symbol, side = candidate["symbol"], candidate["side"]
    async with sem:
        try:
            frame1, frame15 = await asyncio.gather(
                candles(session, symbol, "1h", LOOKBACK + 35),
                candles(session, symbol, "15m", 100),
            )
            now = pd.Timestamp.now(tz="UTC")
            frame1 = closed_candles(frame1, 60 * 60, now)
            if frame1 is None or len(frame1) < 10:
                return None
            # Preserve the actual latest CLOSED candle. Dropping NaN rows here
            # would silently backfill RSI/MACD confirmation from an older candle.
            latest_lr = indicators(frame1)
            if latest_lr.empty:
                return None
            latest_row = latest_lr.iloc[-1]
            required_latest = ("lr_mid", "lr_slope_pct", "rsi_sig", "macd_sig")
            if any(
                col not in latest_row or not np.isfinite(float(latest_row[col]))
                for col in required_latest
            ):
                return None
            # NEXUS SMC directional fatigue guard: closed 1h candles only.
            # Unknown fatigue data fails closed so no unchecked signal is emitted.
            fatigue = evaluate_hourly_fatigue(
                frame1.reset_index().to_dict("records"),
                "bullish" if side == "BUY" else "bearish",
            )
            if not hourly_fatigue_allows_candidate(fatigue):
                logging.info("%s %s entry rejected: 1h fatigue status=%s (%s)",
                             symbol, side, fatigue.get("status", "unknown"), fatigue.get("reason"))
                return None
            # Recheck the original 1h RSI crossover candle against its own LogReg
            # midline. BUY must have crossed below it; SELL must have crossed above it.
            if not rsi_cross_axis_matches_side(candidate):
                logging.info(
                    "%s %s entry rejected: 1h RSI crossover candle is missing or on the wrong LogReg side",
                    symbol, side,
                )
                return None
            # Recheck the signed 1h LogReg slope at signal time. The stored
            # RSI-cross/MACD discovery event remains valid while its fixed box lives;
            # a later oscillator-line recross does not erase a return-to-box setup.
            signal_indicators = indicator_line_snapshot(latest_lr)
            latest_slope = float(latest_lr.lr_slope_pct.iloc[-1])
            if not np.isfinite(latest_slope) or (
                latest_slope <= 0 if side == "BUY" else latest_slope >= 0
            ):
                logging.info("%s %s entry rejected: 1h LogReg slope no longer aligned", symbol, side)
                return None
            t15 = trigger_15m(frame15, side, rsi_cross_time=candidate.get("rsi_cross"))
            if not t15:
                return None
            frame5 = await candles(session, symbol, "5m", 100)
            frame5 = closed_candles(frame5, 5 * 60, pd.Timestamp.now(tz="UTC"))
            t5 = trigger_5m(frame5, side)
            if not t5:
                return None
            # Entry and zone eligibility use the fresh live Kraken ticker snapshot,
            # never the last completed 10m candle close.
            live_entry = (market_prices or {}).get(symbol)
            if live_entry is None or not np.isfinite(float(live_entry)) or float(live_entry) <= 0:
                logging.info("%s %s entry rejected: live market price unavailable", symbol, side)
                return None
            entry = float(live_entry)
            # The live price must have touched the stored 10x1h support/resistance box;
            # both touch and entry trigger must occur within 24h of box creation.
            if not entry_zone_allowed(candidate, entry, now):
                return None
            signal_lr_mid = float(latest_lr.lr_mid.iloc[-1])
            signal_slope_log = float(np.log1p(float(latest_lr.lr_slope_pct.iloc[-1]) / 100.0))
            last10 = frame1.iloc[-10:].to_dict("records")
            # Project the next 24h from the regression state at signal time, not the old discovery candle.
            plan = calculate_trade_plan(side, entry, last10, signal_lr_mid, signal_slope_log)
            if plan.get("stop_status") != "معتبر":
                logging.info("%s: signal continues with invalid stop metadata", symbol)
            if plan.get("tp_status") != "معتبر":
                logging.info("%s: signal continues with invalid 24h LogReg target metadata", symbol)
            if plan.get("leverage") is None:
                logging.info("%s: signal continues without a calculable leverage", symbol)
            return {
                "symbol": symbol, "side": side, "hour_candle": candidate["hour_candle"],
                "rank_score": candidate["rank_score"], "logreg_slope_pct": latest_slope,
                "price": entry, **signal_indicators,
                "hourly_fatigue_score": fatigue.get("score"),
                "hourly_fatigue_status": fatigue.get("status"),
                "hourly_fatigue_reason": fatigue.get("reason"),
                "hourly_fatigue_evidence_groups": fatigue.get("evidence_group_count"),
                "technical_ratings_all": candidate.get("technical_ratings_all", {}),
                "macd_setup_value": candidate.get("macd_setup_value", candidate.get("macd_value")),
                "macd_setup_signal": candidate.get("macd_setup_signal", candidate.get("macd_signal")),
                "macd_setup_hist_slope": candidate.get("macd_setup_hist_slope", candidate.get("macd_hist_slope")),
                "macd_cross": candidate.get("macd_cross"),
                "macd_cross_value": candidate.get("macd_cross_value"),
                "macd_cross_signal": candidate.get("macd_cross_signal"),
                "macd_cross_zero_position": candidate.get("macd_cross_zero_position"),
                "lr_mid": signal_lr_mid, "trigger_15m": t15, "trigger_5m": t5,
                "rsi_cross": candidate.get("rsi_cross"),
                "rsi_cross_price": candidate.get("rsi_cross_price"),
                "rsi_cross_lr_mid": candidate.get("rsi_cross_lr_mid"),
                "rsi_cross_axis_position": candidate.get("rsi_cross_axis_position"),
                "zone_low": candidate.get("zone_low"), "zone_high": candidate.get("zone_high"),
                "zone_source": candidate.get("zone_source", "unavailable_during_grace"),                "setup_time": candidate.get("setup_time"), "margin_loss_pct": 30.0, **plan,
            }
        except Exception as exc:
            logging.warning("Entry trigger %s: %s", symbol, exc)
            return None


def chart_keyboard(symbols):
    rows = []
    for i in range(0, len(symbols), 2):
        rows.append([{"text": f"📊 {s.replace('PF_', '')}", "callback_data": f"chart|{s}"} for s in symbols[i:i+2]])
    return {"inline_keyboard": rows}


async def send_chart(session, symbol, state=None):
    h1, m30, m15, btc = await asyncio.gather(
        candles(session, symbol, "1h", 480), candles(session, symbol, "30m", 480),
        candles(session, symbol, "15m", 480), candles(session, "PF_XBTUSD", "1h", 480))
    now = pd.Timestamp.now(tz="UTC")
    def rows(frame, seconds):
        frame = closed_candles(frame, seconds, now)
        if frame is None: return []
        data = frame.reset_index()
        data["time"] = data["time"].astype("int64") // 10**6
        return data.to_dict("records")
    active = (state if state is not None else load_state()).get("active_setups", {}).get(symbol, {})
    zone = None
    if active.get("zone_low") is not None and active.get("zone_high") is not None:
        zone = {
            "side": active.get("side"), "low": float(active["zone_low"]),
            "high": float(active["zone_high"]), "source": active.get("zone_source", "last_10x1h"),
            "created_at": active.get("box_created_at") or active.get("zone_created_at"),
            "valid_until": active.get("zone_valid_until", "34h from box creation"),
        }
    png = render_chart(symbol, rows(h1,3600), rows(m30,1800), rows(m15,900), rows(btc,3600), zone=zone)
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    form = aiohttp.FormData()
    form.add_field("chat_id", chat); form.add_field("caption", f"نمودار درخواستی | {symbol}")
    form.add_field("photo", png, filename=f"{symbol}.png", content_type="image/png")
    current_symbols = [x.get("symbol") for x in load_candidates().get("candidates", []) if x.get("symbol")]
    form.add_field("reply_markup", json.dumps(report_menu_keyboard(current_symbols), ensure_ascii=False))
    async with session.post(f"https://api.telegram.org/bot{token}/sendPhoto", data=form,
                            timeout=aiohttp.ClientTimeout(total=90)) as response:
        response.raise_for_status()
        result = await response.json()
        if not result.get("ok"): raise RuntimeError(f"Telegram sendPhoto failed: {result}")


async def process_telegram_callbacks(session, state):
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), str(os.getenv("TELEGRAM_CHAT_ID", ""))
    if not token or not chat:
        return
    try:
        data = await get_json(
            session, f"https://api.telegram.org/bot{token}/getUpdates",
            {"offset": int(state.get("telegram_offset", 0)), "timeout": 0,
             "allowed_updates": '["message","callback_query"]'}
        )
        for update in sorted(data.get("result", []), key=lambda x: x.get("update_id", 0)):
            state["telegram_offset"] = int(update["update_id"]) + 1
            callback = update.get("callback_query")
            if callback:
                message = callback.get("message") or {}
                if str((message.get("chat") or {}).get("id", "")) != chat:
                    continue
                async with session.post(
                    f"https://api.telegram.org/bot{token}/answerCallbackQuery",
                    json={"callback_query_id": callback.get("id"), "text": "درخواست دریافت شد."},
                    timeout=20
                ) as response:
                    response.raise_for_status()
                action = str(callback.get("data") or "")
                if action.startswith("asset|"):
                    symbol = action.split("|", 1)[1]
                    await handle_asset_callback(session, state, symbol)
                elif action.startswith("chart|"):
                    # Backward compatibility for already-delivered chart buttons.
                    symbol = action.split("|", 1)[1]
                    if symbol.startswith("PF_"):
                        try:
                            await send_chart(session, symbol, state)
                        except Exception as exc:
                            await telegram(session, f"⚠️ ساخت تصویر {symbol} ناموفق بود: {type(exc).__name__}: {str(exc)[:250]}")
                elif action.startswith("report|"):
                    await handle_report_callback(session, state, action.split("|", 1)[1])
                continue

    except Exception as exc:
        logging.warning("Telegram update polling failed: %s", exc)

async def dispatch_scanner_successor(session):
    token = os.getenv("GITHUB_TOKEN")
    repository = os.getenv("GITHUB_REPOSITORY")
    if not token or not repository:
        logging.error("Cannot chain scanner run: GITHUB_TOKEN or GITHUB_REPOSITORY is missing.")
        return False
    url = f"https://api.github.com/repos/{repository}/actions/workflows/scanner.yml/dispatches"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    for attempt in range(5):
        try:
            async with session.post(
                url, json={"ref": "main"}, headers=headers,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as response:
                if response.status in (201, 204):
                    logging.info("Next continuous scanner run dispatched.")
                    return True
                body = await response.text()
                raise RuntimeError(f"GitHub dispatch HTTP {response.status}: {body[:300]}")
        except Exception as exc:
            logging.warning("Scanner successor dispatch attempt %d/5 failed: %s", attempt + 1, exc)
            if attempt < 4:
                await asyncio.sleep(min(30, 2 ** (attempt + 1)))
    logging.error("Scanner successor was not dispatched; guardian will recover it.")
    return False


def tehran_now():
    return datetime.now(timezone.utc).astimezone(TEHRAN).strftime("%Y-%m-%d %H:%M:%S")


async def main():
    connector = aiohttp.TCPConnector(limit=WORKERS)
    runtime = max(60, int(os.getenv("SCAN_RUNTIME_SECONDS", "210")))
    deadline = time.monotonic() + runtime
    async with aiohttp.ClientSession(connector=connector) as session:
        symbols = await instruments(session)
        logging.info("Loaded %d active PF futures contracts", len(symbols))
        state = load_state()
        # Telegram polling is owned by the independent long-poll listener workflow.
        # The scanner only publishes snapshots and signal reports; it never competes for getUpdates.
        sem = asyncio.Semaphore(WORKERS)
        cycle = 0
        last_top10_publish = 0.0
        last_state_publish = 0.0
        last_top10_signature = None
        while time.monotonic() < deadline:
            cycle += 1
            # The active PF futures universe is loaded once above; every symbol is scanned each cycle.
            logging.info("Cycle %d: scanning all %d active PF futures contracts for 1h crosses", cycle, len(symbols))
            market_prices = await current_market_prices(session)
            logging.info("Received live prices for %d/%d PF contracts", len(market_prices), len(symbols))
            ratings = await fetch_local_technical_ratings(session, symbols, candles, closed_candles, sem, timeframes=("1h",))
            rating_ok = sum(1 for x in ratings.values() if x.get("ratings", {}).get("1h") is not None)
            logging.info("Kraken local Technical Rating 1h available: %d/%d", rating_ok, len(symbols))
            btc_hourly = None
            try:
                btc_frame = await candles(session, 'PF_XBTUSD', '1h', LOOKBACK + 35)
                btc_closed = closed_candles(btc_frame, 3600)
                btc_data = indicators(btc_closed) if btc_closed is not None and len(btc_closed) >= LOOKBACK else None
                btc_hourly = build_btc_signal_context(btc_data, ratings.get('PF_XBTUSD', {}))
            except Exception as exc:
                logging.warning('BTC 1h signal context unavailable: %s', exc)
                btc_hourly = build_btc_signal_context(None, ratings.get('PF_XBTUSD', {}))
            state["filter_diagnostics"] = {}
            hourly = await asyncio.gather(*(
                scan_hourly_symbol(session, sem, s, state, market_prices, ratings) for s in symbols
            ))
            filter_summary = summarize_filter_diagnostics(state.get("filter_diagnostics", {}))
            for side in ("BUY", "SELL"):
                logging.info("1h FILTER %s: %s", side, json.dumps(filter_summary[side], ensure_ascii=False))
            # Rank the complete eligible universe once; only the first ten are displayed.
            # Former Top-10 members displaced by ranking may enter a separate signal-only reserve.
            ranked_all = rank_candidates(hourly, limit=max(1, len(hourly)))
            candidates = ranked_all[:TOP_N]
            reserve_candidates = update_top10_reserve(
                state, ranked_all, candidates
            )
            candidates = await refresh_candidate_triggers(session, sem, candidates)
            save_candidates._diagnostics = filter_summary
            save_candidates(candidates, btc_hourly, reserve_candidates=reserve_candidates)
            snapshot = load_candidates()
            snapshot_signature = "|".join(
                f"{c.get('symbol')}:{c.get('side')}:{c.get('setup_time')}:{c.get('zone_low')}:{c.get('zone_high')}"
                for c in candidates
            )
            publish_clock = time.monotonic()
            if snapshot_signature != last_top10_signature or publish_clock - last_top10_publish >= 300:
                try:
                    published = await publish_repo_json(
                        session, "top10.json", snapshot, "Refresh live top-10 scanner snapshot"
                    )
                    if published is not None:
                        last_top10_signature = snapshot_signature
                        last_top10_publish = time.monotonic()
                except Exception as exc:
                    logging.warning("Top-10 snapshot publish failed: %s", exc)
            # The latest top-10 snapshot is stored silently; the user requests its report from the Telegram button.
            signal_pool = list(candidates)
            signal_symbols = {item.get("symbol") for item in signal_pool}
            signal_pool.extend(
                item for item in reserve_candidates
                if item.get("symbol") not in signal_symbols
            )
            entries = await asyncio.gather(
                *(check_entry(session, sem, c, market_prices) for c in signal_pool)
            )
            daily_top10_symbols = {
                item.get("symbol") for item in candidates if item.get("symbol")
            }
            for entry in entries:
                if not entry:
                    continue
                # Preserve the daily Top-10 marker in the archived report metadata.
                entry["daily_top10"] = entry.get("symbol") in daily_top10_symbols
                setup_identity = entry.get("setup_time") or entry.get("rsi_cross") or entry["hour_candle"]
                key = f"{entry['symbol']}:{entry['side']}:{setup_identity}"
                if signal_already_sent(
                    state, entry["symbol"], key, entry["side"], setup_identity
                ):
                    continue
                message = format_signal_message(entry, btc_hourly)
                logging.info(message.replace("\n", " | "))
                signal_symbols = list(dict.fromkeys(
                    [x.get("symbol") for x in candidates if x.get("symbol")]
                    + [entry.get("symbol")]
                ))
                delivered = await telegram(session, message, report_menu_keyboard(signal_symbols))
                if delivered:
                    archive_signal(state, entry, key, btc_hourly)
                    state[entry["symbol"]] = key
                    save_state(state)
                    try:
                        published_state = await publish_repo_json(
                            session, "state.json", state, "Persist newly delivered scanner signal"
                        )
                        if published_state is not None:
                            state = published_state
                            save_state(state)
                            last_state_publish = time.monotonic()
                    except Exception as exc:
                        logging.warning("Signal state publish failed: %s", exc)
                    # Images are sent only when the user presses that asset's Telegram button.
            save_state(state)
            state_clock = time.monotonic()
            if state_clock - last_state_publish >= 300:
                try:
                    published_state = await publish_repo_json(
                        session, "state.json", state, "Refresh active scanner state and signal archive"
                    )
                    if published_state is not None:
                        state = published_state
                        save_state(state)
                        last_state_publish = time.monotonic()
                except Exception as exc:
                    logging.warning("Scanner state publish failed: %s", exc)
            remaining = deadline - time.monotonic()
            if remaining > 0:
                await asyncio.sleep(min(POLL_SECONDS, remaining))
        # Queue the next bounded GitHub Actions run before this runner exits.
        await dispatch_scanner_successor(session)



def trigger_mark(value):
    return "✓" if value else "✗"


def _percentile_scores(values, higher_is_better):
    """Map a metric to 0..100 percentile scores; tied values share their average rank."""
    count = len(values)
    if count <= 1:
        return [100.0] * count
    order = sorted(range(count), key=lambda i: values[i], reverse=higher_is_better)
    scores = [0.0] * count
    position = 0
    while position < count:
        end = position + 1
        value = values[order[position]]
        while end < count and values[order[end]] == value:
            end += 1
        average_rank = (position + end - 1) / 2.0
        score = 100.0 - 100.0 * average_rank / (count - 1)
        for offset in range(position, end):
            scores[order[offset]] = score
        position = end
    return scores



def rsi_position_matches_side(item):
    """Fail closed unless the latest closed 1h RSI lines agree with the setup side."""
    try:
        value = float(item["rsi_value"])
        signal = float(item["rsi_signal"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return False
    if not (np.isfinite(value) and np.isfinite(signal)):
        return False
    if side == "BUY":
        return value > signal
    if side == "SELL":
        return value < signal
    return False


def macd_position_matches_side(item):
    """Require only the connected last-two histogram-tip slope to match BUY/SELL."""
    side = item.get("side")
    try:
        slope = float(item.get("macd_setup_hist_slope", item.get("macd_hist_slope")))
    except (KeyError, TypeError, ValueError):
        return False
    if not np.isfinite(slope) or slope == 0:
        return False
    return slope > 0 if side == "BUY" else slope < 0 if side == "SELL" else False


def hourly_fatigue_allows_candidate(report):
    """Only a positively confirmed healthy 1h fatigue state may pass selection or signal checks."""
    return isinstance(report, dict) and report.get("status") == "healthy"


def hourly_box_reentry_matches_side(setup, hourly):
    """At the 1h box revisit, require live RSI ordering and the latest two histogram tips to align."""
    if not isinstance(setup, dict) or hourly is None or len(hourly) < 2:
        return False
    side = setup.get("side")
    if side not in ("BUY", "SELL") or "macd_hist" not in hourly:
        return False
    if not histogram_tip_slope_matches_side(hourly["macd_hist"].iloc[-2:].to_numpy(), side):
        return False
    live = indicator_line_snapshot(hourly)
    return rsi_position_matches_side({**setup, **live})


def rsi_cross_axis_matches_side(item):
    """Validate RSI at the exact RSI/Signal intersection against RSI 50 and signed LogReg slope."""
    try:
        rsi = float(item["rsi_cross_rsi"])
        slope = float(item["logreg_slope_pct"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return False
    if not np.isfinite(slope):
        return False
    rsi_ok = np.isfinite(rsi) and (
        rsi < 50 if side == "BUY" else rsi > 50 if side == "SELL" else False
    )
    candle_ok = False
    try:
        latest_close = float(item["price"])
        latest_mid = float(item["lr_mid"])
        if np.isfinite(latest_close) and np.isfinite(latest_mid):
            candle_ok = latest_close < latest_mid if side == "BUY" else latest_close > latest_mid if side == "SELL" else False
    except (KeyError, TypeError, ValueError):
        pass
    direction_ok = rsi_ok or candle_ok
    if side == "BUY":
        return direction_ok and slope > 0
    if side == "SELL":
        return direction_ok and slope < 0
    return False


def macd_cross_matches_side(item):
    """Validate the immutable MACD cross direction and its location relative to zero."""
    try:
        value = float(item["macd_cross_value"])
        signal = float(item["macd_cross_signal"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return False
    if not item.get("macd_cross") or not (np.isfinite(value) and np.isfinite(signal)):
        return False
    if side == "BUY":
        return value > signal and value < 0 and signal < 0
    if side == "SELL":
        return value < signal and value > 0 and signal > 0
    return False


def oscillator_positions_match_side(item):
    return rsi_position_matches_side(item) and macd_position_matches_side(item)


def candidate_report_eligible(item):
    """Keep a setup eligible from its confirmed RSI cross + 1h histogram-tip slope.
    Current oscillator movement does not erase the fixed box; the return-to-box
    stage separately rechecks live RSI ordering and the current two-tip slope.
    """
    if not isinstance(item, dict):
        return False
    if item.get("side") not in ("BUY", "SELL"):
        return False
    # Legacy snapshots have no immutable RSI-cross candle fields; keep their
    # previous strict live-oscillator validation during migration.
    rsi_discovery_fields = (
        "rsi_cross_price", "rsi_cross_lr_mid", "rsi_cross_rsi",
        "rsi_cross_signal", "logreg_slope_pct", "zone_low", "zone_high",
    )
    if any(item.get(field) is None for field in rsi_discovery_fields):
        return oscillator_positions_match_side(item)
    try:
        slope = float(item.get("logreg_slope_pct"))
        low, high = float(item.get("zone_low")), float(item.get("zone_high"))
    except (TypeError, ValueError):
        return False
    if not (np.isfinite(slope) and np.isfinite(low) and np.isfinite(high)
            and low > 0 and high > low):
        return False
    if item["side"] == "BUY" and slope <= 0:
        return False
    if item["side"] == "SELL" and slope >= 0:
        return False
    return (
        rsi_cross_axis_matches_side(item)
        and macd_position_matches_side(item)
    )


def macd_position_description(item):
    side = item.get("side")
    try:
        slope = float(item.get("macd_setup_hist_slope", item.get("macd_hist_slope")))
    except (KeyError, TypeError, ValueError):
        return "تأیید MACD نامشخص"
    if not np.isfinite(slope) or slope == 0:
        return "شیب خط اتصال دو نوک آخر هیستوگرام نامشخص یا صفر"
    histogram_text = "صعودی" if slope > 0 else "نزولی"
    aligned = (slope > 0 if side == "BUY" else slope < 0 if side == "SELL" else False)
    return f"شیب خط اتصال دو نوک آخر هیستوگرام {histogram_text} ({'همسو' if aligned else 'خلاف جهت'} {side})"


def rsi_position_description(item):
    """Build the displayed RSI relationship from numeric values, never stale text fields."""
    try:
        value = float(item["rsi_value"])
        signal = float(item["rsi_signal"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return "موقعیت RSI نامشخص"
    if not np.isfinite(value) or not np.isfinite(signal):
        return "موقعیت RSI نامشخص"
    relation = "RSI بالاتر از Signal" if value > signal else (
        "RSI پایین‌تر از Signal" if value < signal else "RSI برابر Signal"
    )
    if side in ("BUY", "SELL"):
        aligned = (value > signal) if side == "BUY" else (value < signal)
        return f"{relation} ({'همسو' if aligned else 'خلاف جهت'} {side})"
    return relation


def update_top10_reserve(state, ranked_all, current_top10, now=None):
    """Preserve displaced setups and their original three-hour / stage-two clocks."""
    now_value = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if now_value.tzinfo is None:
        now_value = now_value.tz_localize("UTC")
    now_value = now_value.tz_convert("UTC")
    now_text = now_value.isoformat()

    def same_setup(left, right):
        return (
            isinstance(left, dict) and isinstance(right, dict)
            and left.get("symbol") == right.get("symbol")
            and left.get("side") == right.get("side")
            and left.get("setup_time") == right.get("setup_time")
        )

    def timestamp(value):
        try:
            if value is None:
                return None
            parsed = pd.Timestamp(value)
            if pd.isna(parsed):
                return None
            if parsed.tzinfo is None:
                parsed = parsed.tz_localize("UTC")
            return parsed.tz_convert("UTC")
        except (TypeError, ValueError, OverflowError):
            return None

    def first_valid_timestamp(*values):
        for value in values:
            parsed = timestamp(value)
            if parsed is not None:
                return parsed
        return None

    def attach_lifecycle(item, previous=None):
        previous = previous if isinstance(previous, dict) else {}
        first_top10 = first_valid_timestamp(
            previous.get("last_top10_at"), item.get("last_top10_at")
        )
        if first_top10 is None:
            first_top10 = now_value
        reentry_at = first_valid_timestamp(
            previous.get("reentry_at"), item.get("reentry_at")
        )
        if reentry_at is not None and (now_value - reentry_at).total_seconds() >= 3 * 3600:
            reentry_at = None
        initial_active = (now_value - first_top10).total_seconds() < 3 * 3600
        stage2_active = (
            not initial_active and reentry_at is not None
            and (now_value - reentry_at).total_seconds() < 3 * 3600
        )
        phase = "initial" if initial_active else "stage2" if stage2_active else "stage2_waiting"
        item.update({
            "last_top10_at": first_top10.isoformat(),
            "reentry_at": reentry_at.isoformat() if reentry_at is not None else None,
            "stage2_last_in_zone": previous.get(
                "stage2_last_in_zone", item.get("stage2_last_in_zone", item.get("in_zone"))
            ),
            "stage2_return_seen": bool(previous.get(
                "stage2_return_seen", item.get("stage2_return_seen", False)
            )),
            "lifecycle_phase": phase,
            "signal_window_active": initial_active or stage2_active,
            "signal_window_start_at": (
                reentry_at.isoformat() if stage2_active
                else first_top10.isoformat() if initial_active else None
            ),
        })
        return item

    ranked_by_symbol = {
        item.get("symbol"): item for item in ranked_all
        if isinstance(item, dict) and item.get("symbol")
    }
    current_by_symbol = {
        item.get("symbol"): item for item in current_top10
        if isinstance(item, dict) and item.get("symbol")
    }
    previous_main = state.get("top10_members", [])
    previous_reserve = state.get("top10_reserve", [])
    previous_by_symbol = {
        item.get("symbol"): item for item in list(previous_main) + list(previous_reserve)
        if isinstance(item, dict) and item.get("symbol")
    }

    reserve_by_symbol = {}
    active_setups = state.get("active_setups", {})
    for previous in list(previous_main) + list(previous_reserve):
        if not isinstance(previous, dict):
            continue
        symbol = previous.get("symbol")
        if not symbol or symbol in current_by_symbol:
            continue
        latest = ranked_by_symbol.get(symbol)
        if latest is None:
            active = active_setups.get(symbol) if isinstance(active_setups, dict) else None
            if (
                isinstance(active, dict) and active.get("eligible")
                and same_setup(previous, active)
            ):
                latest = {**previous, **active, "symbol": symbol}
        if not latest or not same_setup(previous, latest):
            continue
        first_top10 = first_valid_timestamp(
            previous.get("last_top10_at"), latest.get("last_top10_at")
        )
        if first_top10 is None:
            continue
        reserve_item = attach_lifecycle(
            {**latest, "displaced_at": previous.get("displaced_at") or now_text},
            previous,
        )
        reserve_by_symbol[symbol] = reserve_item

    next_members = []
    for item in current_top10:
        symbol = item.get("symbol")
        previous = previous_by_symbol.get(symbol, {})
        if not same_setup(previous, item):
            previous = {}
        attach_lifecycle(item, previous)
        next_members.append({
            "symbol": symbol,
            "side": item.get("side"),
            "setup_time": item.get("setup_time"),
            "last_top10_at": item.get("last_top10_at"),
            "reentry_at": item.get("reentry_at"),
            "stage2_last_in_zone": item.get("stage2_last_in_zone"),
            "stage2_return_seen": item.get("stage2_return_seen", False),
        })

    reserve = sorted(
        reserve_by_symbol.values(),
        key=lambda item: item.get("last_top10_at") or "",
    )
    state["top10_members"] = next_members
    state["top10_reserve"] = reserve
    return reserve


def rank_candidates(items, limit=TOP_N):
    """Equal-weight ranking: BUY proximity to 24h low / SELL proximity to 24h high, plus directional slope."""
    valid = []
    for item in items:
        if not item:
            continue
        # The original RSI cross and MACD histogram-tip confirmation establish
        # the setup. Do not discard its fixed box when live oscillator lines move.
        if not candidate_report_eligible(item):
            continue
        distance = item.get("distance_from_24h_extreme_pct")
        if distance is None:
            # Backward compatibility for existing BUY-only snapshots/tests.
            distance = item.get("distance_from_day_low_pct")
        try:
            distance = float(distance)
            slope_strength = float(item.get("rank_score", 0) or 0)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(distance) or distance < 0 or not np.isfinite(slope_strength) or slope_strength <= 0:
            continue
        item["distance_from_24h_extreme_pct"] = distance
        valid.append(item)
    if not valid:
        return []
    proximity_scores = _percentile_scores(
        [float(x["distance_from_24h_extreme_pct"]) for x in valid],
        higher_is_better=False,
    )
    slope_scores = _percentile_scores(
        [float(x["rank_score"]) for x in valid],
        higher_is_better=True,
    )
    for item, proximity, slope in zip(valid, proximity_scores, slope_scores):
        item["proximity_score"] = proximity
        item["slope_score"] = slope
        item["average_score"] = (proximity + slope) / 2.0
    ranked = sorted(valid, key=lambda x: x["average_score"], reverse=True)[:limit]
    for rank, item in enumerate(ranked, 1):
        item["rank"] = rank
    return ranked


async def get_json(session, url, params=None):
    async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=20)) as response:
        response.raise_for_status()
        return await response.json()


async def instruments(session):
    data = await get_json(session, BASE + "/derivatives/api/v3/instruments")
    return sorted({
        item.get("symbol") for item in data.get("instruments", [])
        if item.get("symbol", "").startswith("PF_")
        and item.get("tradeable", True)
        and item.get("suspended", False) is False
    })


def ticker_market_price(ticker, now=None):
    """Use a fresh last fill; fall back to the live bid/ask midpoint or mark price."""
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    last = pd.to_numeric(ticker.get("last"), errors="coerce")
    stamp = pd.to_datetime(ticker.get("lastTime"), utc=True, errors="coerce")
    if pd.notna(last) and float(last) > 0 and pd.notna(stamp):
        age = (now.tz_convert("UTC") - stamp).total_seconds()
        if -30 <= age <= 120:
            return float(last)
    bid = pd.to_numeric(ticker.get("bid"), errors="coerce")
    ask = pd.to_numeric(ticker.get("ask"), errors="coerce")
    if pd.notna(bid) and pd.notna(ask) and 0 < float(bid) <= float(ask):
        return (float(bid) + float(ask)) / 2.0
    mark = pd.to_numeric(ticker.get("markPrice"), errors="coerce")
    return float(mark) if pd.notna(mark) and float(mark) > 0 else None


async def current_market_prices(session):
    """Fetch one batch of live Kraken Futures prices for all PF contracts."""
    try:
        data = await get_json(session, BASE + "/derivatives/api/v3/tickers")
    except Exception as exc:
        logging.warning("Live ticker snapshot unavailable: %s", exc)
        return {}
    prices = {}
    for ticker in data.get("tickers", []):
        symbol = str(ticker.get("symbol") or "").upper()
        if not symbol.startswith("PF_"):
            continue
        price = ticker_market_price(ticker)
        if price is not None:
            prices[symbol] = price
    return prices


async def candles(session, symbol, timeframe, count):
    data = await get_json(
        session, f"{BASE}/api/charts/v1/trade/{symbol}/{timeframe}", {"count": count}
    )
    rows = data.get("candles", [])
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    df = df.set_index("time").sort_index()
    for col in ("open", "high", "low", "close", "volume"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["close"])


async def telegram(session, message, reply_markup=None):
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:
        logging.warning("Telegram secrets are not configured; message not delivered.")
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": chat, "text": message}
    # Inline controls are attached to this message, so the latest bot message owns the buttons.
    payload["reply_markup"] = reply_markup or report_menu_keyboard()
    # Telegram can reset transient connections; never let a report outage stop Kraken scanning.
    for attempt in range(1, 4):
        try:
            async with session.post(url, json=payload, timeout=20) as response:
                response.raise_for_status()
                result = await response.json()
                if not result.get("ok"):
                    logging.warning("Telegram rejected message: %s", result)
                    return False
                return True
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            logging.warning("Telegram send attempt %d/3 failed: %s", attempt, exc)
            if attempt < 3:
                await asyncio.sleep(attempt)
    return False


def load_state():
    try:
        state = json.loads(STATE.read_text())
        if not isinstance(state, dict):
            return {}
    except (OSError, ValueError):
        return {}
    # Migrate historical delivered-signal identities to the original 1h setup
    # timestamp. This keeps deduplication intact even after the archive is cleared.
    stable_keys = set(state.get("sent_setup_keys", []))
    for item in state.get("saved_signals", []):
        if not isinstance(item, dict):
            continue
        stamp = item.get("setup_time") or item.get("rsi_cross")
        if item.get("symbol") and item.get("side") and stamp:
            stable_keys.add(f"{item['symbol']}:{item['side']}:{stamp}")
    state["sent_setup_keys"] = sorted(stable_keys)
    return state


def save_state(state):
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2))


def save_candidates(candidates, btc_context=None, market_window=None, reserve_candidates=None):
    valid = [item for item in candidates if isinstance(item, dict) and candidate_report_eligible(item)]
    reserve = [item for item in (reserve_candidates or []) if isinstance(item, dict) and candidate_report_eligible(item)]
    snapshot = {"updated_at_tehran": tehran_now(), "count": len(valid), "candidates": valid,
                "reserve_count": len(reserve), "reserve_candidates": reserve,
                "filter_diagnostics": getattr(save_candidates, "_diagnostics", {}),
                "btc_context": btc_context or {},
                "market_window": market_window or (btc_context or {}).get("market_window", {})}
    CANDIDATES_FILE.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2))


def load_candidates():
    try:
        data = json.loads(CANDIDATES_FILE.read_text())
        if isinstance(data, list):
            snapshot = {"updated_at_tehran": "نامشخص", "candidates": data}
        else:
            snapshot = data if isinstance(data, dict) else {"candidates": []}
        # Telegram reports must never expose stale/legacy rows whose RSI ordering
        # is missing or now conflicts with their BUY/SELL direction.
        snapshot["candidates"] = [
            item for item in snapshot.get("candidates", [])
            if isinstance(item, dict) and candidate_report_eligible(item)
        ]
        snapshot["count"] = len(snapshot["candidates"])
        snapshot["reserve_candidates"] = [
            item for item in snapshot.get("reserve_candidates", [])
            if isinstance(item, dict) and candidate_report_eligible(item)
        ]
        snapshot["reserve_count"] = len(snapshot["reserve_candidates"])
        return snapshot
    except (OSError, ValueError):
        return {"candidates": []}


def merge_persisted_state(local, remote):
    """Merge scanner state with listener updates without undoing a user archive clear."""
    merged = {**remote, **local}
    local_clear = local.get("saved_signals_cleared_at")
    remote_clear = remote.get("saved_signals_cleared_at")
    clear_at = max((x for x in (local_clear, remote_clear) if x), default=None)
    local_was_cleared = bool(remote_clear and (not local_clear or remote_clear > local_clear))

    if local_was_cleared:
        signals = list(remote.get("saved_signals", [])) + [
            item for item in local.get("saved_signals", [])
            if item.get("created_at_utc") and item["created_at_utc"] > remote_clear
        ]
    else:
        signals = list(remote.get("saved_signals", [])) + list(local.get("saved_signals", []))
        if clear_at:            signals = [
                item for item in signals
                if item.get("created_at_utc") and item["created_at_utc"] > clear_at
            ]
    unique = {}
    for item in signals:
        key = item.get("signal_key")
        if key:
            unique[key] = item
    merged["saved_signals"] = list(unique.values())
    merged["saved_signals_cleared_at"] = clear_at
    merged["sent_signal_keys"] = sorted(
        set(remote.get("sent_signal_keys", [])) | set(local.get("sent_signal_keys", []))
    )
    stable_keys = set(remote.get("sent_setup_keys", [])) | set(local.get("sent_setup_keys", []))
    for item in merged.get("saved_signals", []):
        if isinstance(item, dict):
            stamp = item.get("setup_time") or item.get("rsi_cross")
            if item.get("symbol") and item.get("side") and stamp:
                stable_keys.add(f"{item['symbol']}:{item['side']}:{stamp}")
    merged["sent_setup_keys"] = sorted(stable_keys)
    if remote.get("telegram_offset") is not None or local.get("telegram_offset") is not None:
        merged["telegram_offset"] = max(            int(remote.get("telegram_offset", 0) or 0),
            int(local.get("telegram_offset", 0) or 0),
        )
    return merged


async def publish_repo_json(session, path, value, message):
    """Persist live snapshots/state to main through the GitHub contents API."""
    token = os.getenv("GITHUB_TOKEN")
    repository = os.getenv("GITHUB_REPOSITORY")
    if not token or not repository:
        logging.warning("Cannot publish %s: GitHub token/repository is missing", path)
        return None
    url = f"https://api.github.com/repos/{repository}/contents/{path}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    for attempt in range(4):
        async with session.get(url, headers=headers, params={"ref": "main"},
                               timeout=aiohttp.ClientTimeout(total=30)) as response:
            if response.status == 404:
                current = None
            else:
                response.raise_for_status()
                current = await response.json()

        outgoing = value
        if path == "state.json" and current:
            try:
                remote_raw = base64.b64decode(current.get("content", "")).decode("utf-8")
                remote_state = json.loads(remote_raw) if remote_raw else {}
            except (ValueError, json.JSONDecodeError):
                remote_state = {}
            outgoing = merge_persisted_state(value, remote_state)

        encoded = base64.b64encode(
            json.dumps(outgoing, ensure_ascii=False, indent=2).encode("utf-8")
        ).decode("ascii")
        payload = {"message": message, "content": encoded, "branch": "main"}
        if current and current.get("sha"):
            payload["sha"] = current["sha"]
        async with session.put(url, headers=headers, json=payload,
                               timeout=aiohttp.ClientTimeout(total=30)) as response:
            if response.status in (409, 422):
                if attempt < 3:
                    await asyncio.sleep(1 + attempt)
                    continue
                raise RuntimeError(f"GitHub write conflict for {path}")
            response.raise_for_status()
            await response.json()
            return outgoing
    return None


def report_menu_keyboard(symbols=None):
    """NEXUS-style inline controls: each asset opens its saved details and chart on demand."""
    symbols = list(dict.fromkeys(str(s) for s in (symbols or []) if str(s).startswith("PF_")))
    rows = []
    for i in range(0, len(symbols), 2):
        rows.append([
            {"text": f"📈 ارز | {s.replace('PF_', '')}", "callback_data": f"asset|{s}"}
            for s in symbols[i:i+2]
        ])
    rows.append([
        {"text": "₿ آخرین وضعیت بیت‌کوین", "callback_data": "report|btc"},
        {"text": "🟡 آخرین وضعیت طلا XAUT", "callback_data": "report|xaut"},
    ])
    rows.append([
        {"text": "🏆 ده ارز برتر", "callback_data": "report|top10"},
        {"text": "🧪 گزارش فیلترهای اسکن", "callback_data": "report|filters"},
    ])
    rows.append([{"text": "🧺 ارزهای سبد (برتر + رزرو)", "callback_data": "report|basket"}])
    rows.append([{"text": "🗂 سیگنال‌های ذخیره‌شده", "callback_data": "report|signals"}])
    rows.append([{"text": "🧹 پاک کردن سیگنال‌های ذخیره‌شده", "callback_data": "report|clear"}])
    return {"inline_keyboard": rows}


def format_filter_report(snapshot):
    """Show the latest scan's independent filter counts for BUY and SELL."""
    diagnostics = snapshot.get("filter_diagnostics", {})
    lines = [
        "🧪 گزارش فیلترهای اسکن یک‌ساعته",
        f"آخرین چرخه: {snapshot.get('updated_at_tehran', 'نامشخص')} تهران",
        f"تعداد ارزهای دارای جهت LogReg: {sum(int(v.get('logreg_direction', 0)) for v in diagnostics.values() if isinstance(v, dict))}",
        "اعداد هر جهت مستقل هستند؛ هر مرحله تعداد عبور/رد/داده نامشخص را نشان می‌دهد.",
    ]
    for side, title in (("BUY", "🟢 BUY | شیب مثبت LogReg"), ("SELL", "🔴 SELL | شیب منفی LogReg")):
        x = diagnostics.get(side, {})
        lines.extend([
            "",
            f"{title}",
            f"ارزهای دارای این جهت: {x.get('logreg_direction', 0)}",
            f"RSI آخرین کندل همسو: {x.get('rsi_position_aligned', 0)} | مخالف: {x.get('rsi_position_opposed', 0)} | نامشخص: {x.get('rsi_position_unknown', 0)}",
            f"شرط دو موقعیت RSI در چهار کندل و وضعیت نهایی: قبول {x.get('rsi_cross_formed', 0)} | رد {x.get('rsi_cross_not_formed', 0)} | نامشخص {x.get('rsi_cross_unknown', 0)}",
            f"عبور از مرحله RSI: {x.get('rsi_passed', 0)}",
            f"مرحله دوم MACD (فقط روی قبول‌شده‌های RSI) — همسو: {x.get('macd_aligned', 0)} | مخالف: {x.get('macd_opposed', 0)} | نامشخص: {x.get('macd_unknown', 0)}",
            f"Technical Rating همسو: {x.get('technical_rating_aligned', 0)} | مخالف: {x.get('technical_rating_opposed', 0)} | نامشخص: {x.get('technical_rating_unknown', 0)}",
            f"عبور از تمام فیلترهای 1h: {x.get('all_oscillator_filters_pass', 0)}",
        ])
    if not diagnostics:
        lines.append("\n⚠️ هنوز گزارش تشخیصی معتبری در snapshot ذخیره نشده است.")
    return "\n".join(lines)


def technical_rating_dot(value):
    """Match NEXUS SMC: green bullish, red bearish, yellow neutral, white unavailable."""
    return {"BULLISH": "🟢", "BEARISH": "🔴", "NEUTRAL": "🟡"}.get(value, "⚪")


def format_candidate_report(snapshot, now=None):
    candidates = [
        item for item in snapshot.get("candidates", [])
        if isinstance(item, dict) and candidate_report_eligible(item)
    ]
    lines = [f"🏆 ده ارز برتر | آخرین به‌روزرسانی: {snapshot.get('updated_at_tehran', 'نامشخص')} تهران",
             f"تعداد واجد شرایط: {len(candidates)}",
             "راهنمای دایره‌ها: 🟢 صعودی | 🔴 نزولی | 🟡 خنثی | ⚪ داده ناموجود",
             format_btc_signal_context(snapshot.get("btc_context") or {}, now)]
    for n, x in enumerate(candidates, 1):
        side = "🟢 BUY" if x.get("side") == "BUY" else "🔴 SELL"
        fatigue = x.get("hourly_fatigue_score")
        fatigue_text = f"{fatigue}/100" if fatigue is not None else (
            f"نامشخص ({x.get('hourly_fatigue_reason') or 'علت ثبت نشده'})"
        )
        ratings = x.get("technical_ratings_all") or {}
        rating_text = " | ".join(
            f"{tf} {technical_rating_dot(ratings.get(tf))}"
            for tf in ("5m", "15m", "30m", "1h", "4h", "1d")
        )
        lines.append(
            f"{n}. {side} {x.get('symbol', '?')} | امتیاز میانگین: {_display_number(x.get('average_score'), 1)}/100\n"
            f"خستگی 1h: {fatigue_text}\n"
            f"Technical Rating: {rating_text}\n"
            f"تریگر 15m: {trigger_mark(x.get('trigger_15m_pass', bool(x.get('trigger_15m'))))} | "
            f"تریگر 5m: {trigger_mark(x.get('trigger_5m_pass', bool(x.get('trigger_5m'))))}"
        )
    if not candidates:
        lines.append("در آخرین چرخه ارز واجد شرایطی پیدا نشد.")
    return "\n".join(lines)


def elapsed_duration(timestamp, now=None):
    if not timestamp: return 'نامشخص'
    try:
        event = pd.Timestamp(timestamp)
        event = event.tz_localize('UTC') if event.tzinfo is None else event.tz_convert('UTC')
        current = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz='UTC')
        current = current.tz_localize('UTC') if current.tzinfo is None else current.tz_convert('UTC')
        seconds = max(0, int((current - event).total_seconds()))
    except (TypeError, ValueError, OverflowError): return 'نامشخص'
    hours, remainder = divmod(seconds, 3600)
    minutes = remainder // 60
    return f'{hours} ساعت و {minutes} دقیقه' if hours else f'{minutes} دقیقه'

def latest_rsi_cross_index(d):
    """Return the positional index of the latest adjacent, valid RSI/Signal cross."""
    if d is None or len(d) < 2 or not {'rsi', 'rsi_sig'}.issubset(d.columns):
        return None
    diff = (
        pd.to_numeric(d['rsi'], errors='coerce')
        - pd.to_numeric(d['rsi_sig'], errors='coerce')
    ).to_numpy(dtype=float)
    for i in range(len(diff) - 1, 0, -1):
        previous, current = diff[i - 1], diff[i]
        if not (np.isfinite(previous) and np.isfinite(current)):
            continue
        if previous == 0 or current == 0:
            continue
        if (previous < 0 < current) or (previous > 0 > current):
            return i
    return None


def latest_rsi_cross_time(d):
    index = latest_rsi_cross_index(d)
    return d.index[index].isoformat() if index is not None else None


def build_btc_signal_context(d, technical_rating=None):
    result = {
        'btc_rsi_direction': 'نامشخص',
        'btc_rsi_relation': 'نامشخص',
        'btc_rsi_value': None,
        'btc_rsi_signal': None,
        'btc_rsi_cross_time': None,
        'btc_rsi_cross_axis_position': 'نامشخص',
        'btc_rsi_cross_price': None,
        'btc_rsi_cross_lr_mid': None,
        'btc_lr_mid': None,
        'btc_lr_slope_pct': None,
        'btc_lr_slope_direction': 'نامشخص',
        'btc_last_close': None,
        'btc_last_close_lr_mid': None,
        'btc_last_close_axis_position': 'نامشخص',
        'btc_macd_value': None,
        'btc_macd_signal': None,
        'btc_macd_relation': 'نامشخص',
        'btc_macd_hist': None,
        'btc_macd_hist_slope': None,
        'btc_macd_zero_position': 'نامشخص',
        'btc_technical_ratings_all': (technical_rating or {}).get('ratings', {}) or {},
    }
    if d is None or d.empty:
        return result
    try:
        latest = d.iloc[-1]
        rsi, signal = float(latest['rsi']), float(latest['rsi_sig'])
        if np.isfinite(rsi) and np.isfinite(signal):
            result['btc_rsi_value'] = rsi
            result['btc_rsi_signal'] = signal
            result['btc_rsi_relation'] = (
                'RSI بالاتر از Signal' if rsi > signal
                else 'RSI پایین‌تر از Signal' if rsi < signal
                else 'RSI برابر Signal'
            )
            if rsi != signal:
                result['btc_rsi_direction'] = 'صعودی' if rsi > signal else 'نزولی'
    except (KeyError, TypeError, ValueError):
        pass
    try:
        mid, slope = float(latest['lr_mid']), float(latest['lr_slope_pct'])
        if np.isfinite(mid):
            result['btc_lr_mid'] = mid
        if np.isfinite(slope):
            result['btc_lr_slope_pct'] = slope
            result['btc_lr_slope_direction'] = (
                'مثبت و رو به بالا' if slope > 0
                else 'منفی و رو به پایین' if slope < 0
                else 'تقریباً افقی'
            )
    except (KeyError, TypeError, ValueError):
        pass
    # Latest closed 1h candle position versus the current LogReg midline.
    try:
        last_close, last_mid = float(latest['close']), float(latest['lr_mid'])
        if np.isfinite(last_close) and np.isfinite(last_mid):
            result['btc_last_close'] = last_close
            result['btc_last_close_lr_mid'] = last_mid
            result['btc_last_close_axis_position'] = (
                'بالاتر از خط میانی' if last_close > last_mid
                else 'پایین‌تر از خط میانی' if last_close < last_mid
                else 'روی خط میانی'
            )
    except (KeyError, TypeError, ValueError):
        pass
    try:
        macd_value, macd_signal = float(latest['macd']), float(latest['macd_sig'])
        hist = float(latest['macd_hist'])
        previous_hist = float(d['macd_hist'].iloc[-2]) if len(d) >= 2 else float('nan')
        if all(np.isfinite(v) for v in (macd_value, macd_signal, hist)):
            result.update({
                'btc_macd_value': macd_value,
                'btc_macd_signal': macd_signal,
                'btc_macd_relation': (
                    'MACD بالاتر از Signal' if macd_value > macd_signal
                    else 'MACD پایین‌تر از Signal' if macd_value < macd_signal
                    else 'MACD برابر Signal'
                ),
                'btc_macd_hist': hist,
                'btc_macd_zero_position': (
                    'مثبت' if hist > 0 else 'منفی' if hist < 0 else 'صفر'
                ),
            })
            if np.isfinite(previous_hist):
                result['btc_macd_hist_slope'] = hist - previous_hist
    except (KeyError, TypeError, ValueError):
        pass
    cross_index = latest_rsi_cross_index(d)
    if cross_index is not None:
        result['btc_rsi_cross_time'] = d.index[cross_index].isoformat()
        try:
            cross = d.iloc[cross_index]
            price, mid = float(cross['close']), float(cross['lr_mid'])
            if np.isfinite(price) and np.isfinite(mid):
                result['btc_rsi_cross_price'] = price
                result['btc_rsi_cross_lr_mid'] = mid
                result['btc_rsi_cross_axis_position'] = (
                    'بالای محور میانی' if price > mid
                    else 'زیر محور میانی' if price < mid
                    else 'روی محور میانی'
                )
        except (KeyError, TypeError, ValueError):
            pass
    return result


def format_btc_signal_context(btc, now=None):
    btc = btc or {}
    slope = btc.get('btc_lr_slope_pct')
    slope_text = (
        f"{float(slope):+.5f}% ({btc.get('btc_lr_slope_direction', 'نامشخص')})"
        if isinstance(slope, (int, float)) and np.isfinite(float(slope))
        else "ناموجود"
    )
    cross_position = btc.get('btc_rsi_cross_axis_position', 'نامشخص')
    cross_price = _display_number(btc.get('btc_rsi_cross_price'), 8)
    cross_mid = _display_number(btc.get('btc_rsi_cross_lr_mid'), 8)
    return (
        "━━ وضعیت بیت‌کوین | 1h ━━\n"
        f"آخرین تقاطع RSI: {elapsed_duration(btc.get('btc_rsi_cross_time'), now)} قبل"
        f" | محل تقاطع: {cross_position} (قیمت {cross_price} / محور {cross_mid})\n"
        f"وضعیت فعلی دو خط RSI: RSI {_display_number(btc.get('btc_rsi_value'), 2)} در برابر Signal {_display_number(btc.get('btc_rsi_signal'), 2)}؛ {btc.get('btc_rsi_relation', btc.get('btc_rsi_direction', 'نامشخص'))}\n"
        f"موقعیت آخرین کندل بسته‌شده 1h: قیمت {_display_number(btc.get('btc_last_close'), 8)} در برابر خط میانی LogReg {_display_number(btc.get('btc_last_close_lr_mid'), 8)}؛ {btc.get('btc_last_close_axis_position', 'نامشخص')}\n"
        f"شیب محور میانی LogReg: {slope_text}\n"
        f"━━ MACD بیت‌کوین | 1h ━━\n"
        f"MACD: {_display_number(btc.get('btc_macd_value'), 8)} | Signal: {_display_number(btc.get('btc_macd_signal'), 8)}؛ {btc.get('btc_macd_relation', 'نامشخص')}\n"
        f"هیستوگرام: {_display_number(btc.get('btc_macd_hist'), 8)} ({btc.get('btc_macd_zero_position', 'نامشخص')})"
        + (
            f" | تغییر نسبت به کندل قبل: {float(btc['btc_macd_hist_slope']):+.8g}"
            if isinstance(btc.get('btc_macd_hist_slope'), (int, float))
            and np.isfinite(float(btc['btc_macd_hist_slope'])) else ""
        )
    )

async def send_btc_status(session, state=None):
    """Send a fresh BTC 1h context report followed by the standard BTC chart."""
    btc_frame = await candles(session, "PF_XBTUSD", "1h", LOOKBACK + 35)
    btc_closed = closed_candles(btc_frame, 3600)
    btc_data = (
        indicators(btc_closed)
        if btc_closed is not None and len(btc_closed) >= LOOKBACK else None
    )
    try:
        btc_ratings = await fetch_local_technical_ratings(session, ["PF_XBTUSD"], candles, closed_candles, asyncio.Semaphore(6))
    except Exception as exc:
        logging.warning("BTC Technical Rating unavailable for manual status: %s", exc)
        btc_ratings = {}
    context = build_btc_signal_context(
        btc_data, btc_ratings.get("PF_XBTUSD", {})
    )
    message = (
        "₿ آخرین وضعیت بیت‌کوین | PF_XBTUSD\n"
        + format_btc_signal_context(context)
        + "\nTechnical Rating بیت‌کوین (5m، 15m، 30m، 1h، 4h، 1d): "
        + " ".join(
            technical_rating_dot((context.get("btc_technical_ratings_all") or {}).get(tf))
            for tf in ("5m", "15m", "30m", "1h", "4h", "1d")
        )
    )
    delivered = await telegram(
        session, message,
        report_menu_keyboard([
            item.get("symbol") for item in load_candidates().get("candidates", [])
            if item.get("symbol")
        ]),
    )
    if not delivered:
        raise RuntimeError("ارسال گزارش وضعیت بیت‌کوین در تلگرام ناموفق بود.")
    await send_chart(session, "PF_XBTUSD", state)
    return context


def format_signal_message(entry, btc_context=None, now=None):
    btc = btc_context or {}
    side = entry.get('side')
    side_label = 'BUY' if side == 'BUY' else 'SELL'
    ratings = entry.get('technical_ratings_all') or {}
    rating_text = ' '.join(technical_rating_dot(ratings.get(tf)) for tf in ('5m', '15m', '30m', '1h', '4h', '1d'))
    btc_ratings = btc.get('btc_technical_ratings_all') or {}
    btc_rating_text = ' '.join(technical_rating_dot(btc_ratings.get(tf)) for tf in ('5m', '15m', '30m', '1h', '4h', '1d'))
    zone_text = (f"{float(entry['zone_low']):.8g} تا {float(entry['zone_high']):.8g}"
                 if entry.get('zone_low') is not None and entry.get('zone_high') is not None else 'باکس حمایت/مقاومت در دسترس نیست')
    return (
        f'📣 سیگنال خودکار\n'
        f'{rating_text} | {entry.get("symbol", "?")} | ستاپ {side_label}\n'
        f'قیمت ورود: {float(entry["price"]):.8g}\n'
        f'حد ضرر: {float(entry["stop_loss"]):.8g}\n'
        f'فاصله استاپ: {float(entry["stop_distance_pct"]):.3f}%\n'
        f'اهرم محاسباتی: {float(entry["leverage"]):.2f}x (زیان مارجین در استاپ ≈ 30%)\n'
        f'حد سود تخمینی 24h: {float(entry["tp_24h"]):.8g}\n'
        f'نسبت سود به زیان: 1:{float(entry["risk_reward"]):.2f}\n'
        f'شیب علامت‌دار محور میانی LogReg یک‌ساعته: {float(entry["logreg_slope_pct"]):+.5f}%\n'
        f'باکس حمایت/مقاومت ۱۰ کندل 1h: {zone_text}\n'
        f'محور میانی LogReg: {float(entry["lr_mid"]):.8g}\n'
        f'موقعیت RSI 1h: RSI {float(entry["rsi_value"]):.2f} در برابر Signal {float(entry["rsi_signal"]):.2f}؛ {rsi_position_description(entry)}\n'
        f'تقاطع RSI 1h: قیمت کندل تقاطع {float(entry["rsi_cross_price"]):.8g} | محور همان کندل {float(entry["rsi_cross_lr_mid"]):.8g} | {entry["rsi_cross_axis_position"]}\n'
        f'تقاطع MACD 1h: {elapsed_duration(entry.get("macd_cross"), now)} قبل؛ محل تقاطع {entry.get("macd_cross_zero_position", "نامشخص")} (MACD { _display_number(entry.get("macd_cross_value"), 6)} / Signal {_display_number(entry.get("macd_cross_signal"), 6)})\n'
        f'موقعیت MACD 1h: شیب هیستوگرام {float(entry.get("macd_hist_slope", float("nan"))):+.6g}؛ {macd_position_description(entry)}\n'
        f'خستگی جهت‌دار 1h: {entry.get("hourly_fatigue_score", "ناموجود")}/100 | وضعیت: {entry.get("hourly_fatigue_status", "نامشخص")} | گروه شواهد: {entry.get("hourly_fatigue_evidence_groups", "ناموجود")}\n'
        f'زمان تهران: {tehran_now()}\n'
        'اهرم نظری است؛ کارمزد، فاندینگ، لغزش و سقف اهرم صرافی لحاظ نشده است.\n'
        f'مدت گذشته از تریگر 15m: {elapsed_duration(entry.get("trigger_15m"), now)}\n'
        f'مدت گذشته از تریگر 5m: {elapsed_duration(entry.get("trigger_5m"), now)}\n'
        f'مدت گذشته از تقاطع RSI یک‌ساعته ارز: {elapsed_duration(entry.get("rsi_cross"), now)}\n'
        f'{format_btc_signal_context(btc, now)}\nشش دایره Technical Rating بیت‌کوین (5m، 15m، 30m، 1h، 4h، 1d): {btc_rating_text}'
    )

def signal_already_sent(state, symbol, key, side=None, setup_time=None):
    """Deduplicate by the original RSI-cross setup, not the changing scan candle."""
    if state.get(symbol) == key or key in state.get("sent_signal_keys", []):
        return True
    if setup_time and side:
        stable_key = f"{symbol}:{side}:{setup_time}"
        if stable_key in state.get("sent_setup_keys", []):
            return True
        if any(
            isinstance(item, dict)
            and item.get("symbol") == symbol
            and item.get("side") == side
            and (item.get("setup_time") or item.get("rsi_cross")) == setup_time
            for item in state.get("saved_signals", [])
        ):
            return True
    return any(
        isinstance(item, dict) and item.get("signal_key") == key
        for item in state.get("saved_signals", [])
    )


def archive_signal(state, entry, key, btc_context=None):
    """Store an immutable copy of the exact trade plan and BTC context delivered."""
    history = state.setdefault("saved_signals", [])
    setup_time = entry.get("setup_time") or entry.get("rsi_cross")
    stable_key = (
        f"{entry.get('symbol')}:{entry.get('side')}:{setup_time}"
        if entry.get("symbol") and entry.get("side") and setup_time else None
    )
    if any(x.get("signal_key") == key for x in history):
        return False
    if stable_key and stable_key in state.setdefault("sent_setup_keys", []):
        return False
    saved = dict(entry)
    saved["btc_context"] = dict(btc_context or {})
    saved["created_at_tehran"] = tehran_now()
    saved["created_at_utc"] = datetime.now(timezone.utc).isoformat()
    saved["signal_key"] = key
    history.append(saved)
    keys = state.setdefault("sent_signal_keys", [])
    if key not in keys:
        keys.append(key)
    if stable_key:
        stable_keys = state.setdefault("sent_setup_keys", [])
        if stable_key not in stable_keys:
            stable_keys.append(stable_key)
    return True


def _saved_checkpoint_price(signal, hours):
    """Read an archived price checkpoint without deriving or fabricating missing data."""
    checks = signal.get("price_checks") or signal.get("checkpoints") or {}
    if isinstance(checks, dict):
        for key in (f"{hours}h", str(hours), f"{hours}_hour"):
            value = checks.get(key)
            if isinstance(value, dict):
                value = value.get("price")
            if value is not None:
                return value
    for key in (
        f"price_{hours}h", f"price_after_{hours}h",
        f"price_at_{hours}h", f"price_{hours}_hours",
    ):
        if signal.get(key) is not None:
            return signal[key]
    return None


def _saved_first_touch(signal):
    value = (
        signal.get("first_touch")
        or signal.get("first_touch_result")
        or signal.get("first_hit")
        or signal.get("first_result")
    )
    if isinstance(value, dict):
        value = value.get("type") or value.get("result") or value.get("status")
    normalized = str(value or "").strip().upper()
    if normalized in ("SL", "STOP", "STOP_LOSS", "STOPLOSS", "LOSS") or "🟥 SL" in normalized or normalized.startswith("SL "):
        return "🟥 SL (حد ضرر زودتر لمس شد)"
    if normalized in ("TP", "TAKE_PROFIT", "TAKEPROFIT", "PROFIT", "TARGET") or "🟩 TP" in normalized or normalized.startswith("TP "):
        return "🟩 TP (حد سود زودتر لمس شد)"
    return "⏳ هنوز هیچ‌کدام لمس نشده"


def _saved_signal_marker(signal):
    direction = "🟢🟢" if signal.get("side") == "BUY" else "🔴🔴"
    if any(signal.get(key) is True for key in (
        "daily_top10", "is_daily_top10", "daily_top10_member",
    )):
        direction += "🟣"
    return direction


def format_saved_signal(x, n=None, btc_fallback=None):
    """NEXUS-style compact archived-signal line; keep missing checkpoints as dashes."""
    checkpoints = []
    for hours, label in ((1, "۱ساعت"), (6, "۶ساعت"), (12, "۱۲ساعت"), (24, "۲۴ساعت")):
        value = _saved_checkpoint_price(x, hours)
        price = "—" if value is None else _display_number(value, 8).rstrip("0").rstrip(".")
        checkpoints.append(f"{label}: {price}")
    return (
        f"{_saved_signal_marker(x)} {x.get('symbol', '?')} | "
        f"صدور: {_display_number(x.get('price'), 8).rstrip('0').rstrip('.')} | "
        f"SL: {_display_number(x.get('stop_loss'), 8).rstrip('0').rstrip('.')} | "
        f"TP: {_display_number(x.get('tp_24h'), 10).rstrip('0').rstrip('.')} | "
        + " | ".join(checkpoints)
        + f" | اولین برخورد: {_saved_first_touch(x)}"
    )


def format_latest_saved_signal(signal):
    return (
        f"آخرین سیگنال ذخیره‌شده:\n"
        f"{_saved_signal_marker(signal)} {signal.get('symbol', '?')} | "
        f"SL: {_display_number(signal.get('stop_loss'), 8).rstrip('0').rstrip('.')} | "
        f"TP: {_display_number(signal.get('tp_24h'), 10).rstrip('0').rstrip('.')} | "
        f"نتیجه اولین برخورد: "
        f"{'🟩 TP' if '🟩 TP' in _saved_first_touch(signal) else '🟥 SL' if '🟥 SL' in _saved_first_touch(signal) else '⏳ باز'}"
    )


async def send_saved_signals(session, state):
    saved = state.get("saved_signals", [])
    snapshot = load_candidates()
    current = snapshot.get("candidates", [])
    current_symbols = [x.get("symbol") for x in current if x.get("symbol")]
    if not saved:
        delivered = await telegram(
            session, "🗂 هنوز سیگنالی ذخیره نشده است.",
            report_menu_keyboard(current_symbols),
        )
        if not delivered:
            raise RuntimeError("Saved-signal empty report was not delivered")
        return
    for start in range(0, len(saved), 12):
        batch = saved[start:start+12]
        batch_symbols = [
            item.get("symbol") for item in batch
            if isinstance(item, dict) and item.get("symbol")
        ]
        keyboard = report_menu_keyboard(list(dict.fromkeys(current_symbols + batch_symbols)))
        lines = [format_saved_signal(item) for item in batch]
        if start + len(batch) >= len(saved):
            lines.extend(["", format_latest_saved_signal(saved[-1])])
        delivered = await telegram(
            session, "\n".join(lines), keyboard,
        )
        if not delivered:
            raise RuntimeError(f"Saved-signal report batch {start//12 + 1} was not delivered")


def format_candidate_detail(candidate, snapshot):
    side = "🟢 BUY" if candidate.get("side") == "BUY" else "🔴 SELL"
    low, high = candidate.get("zone_low"), candidate.get("zone_high")
    zone = f"{float(low):.8g} تا {float(high):.8g}" if low is not None and high is not None else "باکس حمایت/مقاومت در دسترس نیست"
    live_price = f"{float(candidate['last_price']):.8g}" if candidate.get("last_price") is not None else "در دسترس نیست"
    ratings = candidate.get("technical_ratings_all") or {}
    rating_text = " ".join(
        f"{tf} {technical_rating_dot(ratings.get(tf))}"
        for tf in ("5m", "15m", "30m", "1h", "4h", "1d")
    )
    return (
        f"📊 جزئیات {candidate.get('symbol', '?')} | {side}\n"
        f"Technical Rating: {rating_text}\n"
        f"رتبه در فهرست: {candidate.get('rank', '?')} از {snapshot.get('count', len(snapshot.get('candidates', [])))}\n"
        f"امتیاز میانگین رتبه‌بندی: {float(candidate.get('average_score', 0)):.1f}/100\n"
        f"امتیاز نزدیکی به {'کف' if candidate.get('side') == 'BUY' else 'سقف'} ۲۴ساعت: {float(candidate.get('proximity_score', 0)):.1f}/100 | فاصله: {float(candidate.get('distance_from_24h_extreme_pct', candidate.get('distance_from_day_low_pct', 0))):.3f}%\n"
        f"امتیاز شیب LogReg: {float(candidate.get('slope_score', 0)):.1f}/100 | قدرت شیب جهت‌دار: {float(candidate.get('rank_score', 0)):.5f}% (شیب علامت‌دار: {float(candidate.get('logreg_slope_pct', 0)):.5f}%)\n"
        f"کف/سقف قیمت ۲۴ساعت: {float(candidate.get('day_low_24h', 0)):.8g} / {float(candidate.get('day_high_24h', 0)):.8g}\n"
        f"قیمت آخرین کندل بسته‌شده: {float(candidate.get('price', 0)):.8g}\n"
        f"قیمت زنده بازار: {live_price}\n"
        f"محور میانی LogReg: {float(candidate.get('lr_mid', 0)):.8g}\n"
        f"موقعیت RSI 1h: RSI {_display_number(candidate.get('rsi_value'), 2)} در برابر Signal {_display_number(candidate.get('rsi_signal'), 2)}؛ {rsi_position_description(candidate)}\n"
        f"تقاطع RSI: {candidate.get('rsi_cross', '?')} | قیمت تقاطع: {_display_number(candidate.get('rsi_cross_price'), 8)} | محور میانی همان لحظه: {_display_number(candidate.get('rsi_cross_lr_mid'), 8)} ({candidate.get('rsi_cross_axis_position', 'نامشخص')})\n"
        f"RSI/Signal لحظه تقاطع: {_display_number(candidate.get('rsi_cross_rsi'), 2)} / {_display_number(candidate.get('rsi_cross_signal'), 2)}\n"
        f"تقاطع MACD 1h: {elapsed_duration(candidate.get('macd_cross'))} قبل؛ محل تقاطع {candidate.get('macd_cross_zero_position', 'نامشخص')} (MACD {_display_number(candidate.get('macd_cross_value'), 6)} / Signal {_display_number(candidate.get('macd_cross_signal'), 6)})\n"
        f"موقعیت MACD 1h: شیب هیستوگرام {_display_number(candidate.get('macd_hist_slope'), 6)}؛ {macd_position_description(candidate)}\n"
        f"باکس حمایت/مقاومت ۱۰ کندل 1h: {zone}\n"
        f"نمایش باکس تا: {candidate.get('zone_valid_until', 'نامشخص')} | اعتبار ورود تا: {candidate.get('signal_valid_until', 'نامشخص')}\n"
        f"{format_btc_signal_context(snapshot.get('btc_context') or {})}\n"
        f"آخرین ذخیره فهرست: {snapshot.get('updated_at_tehran', 'نامشخص')} تهران"
    )


async def handle_asset_callback(session, state, symbol):
    """NEXUS-style lazy detail action: read the saved top-10 row, then send its chart."""
    if not symbol.startswith("PF_") or len(symbol) > 32:
        await telegram(session, "⚠️ شناسه ارز معتبر نیست.")
        return
    snapshot = load_candidates()
    candidates = snapshot.get("candidates", [])
    candidate = next((item for item in candidates
                      if item.get("symbol") == symbol and candidate_report_eligible(item)), None)
    if candidate is not None:
        await telegram(session, format_candidate_detail(candidate, snapshot), report_menu_keyboard([symbol]))
    else:
        archived = next((
            item for item in state.get("saved_signals", [])
            if isinstance(item, dict) and item.get("symbol") == symbol
        ), None)
        if archived is None:
            await telegram(session, f"ℹ️ {symbol} از فهرست فعلی خارج شده است؛ تصویر بر اساس داده‌های جاری بازار ارسال می‌شود.")
        else:
            await telegram(session, format_saved_signal(archived, 1, snapshot.get("btc_context") or {}), report_menu_keyboard([symbol]))
    try:
        await send_chart(session, symbol, state)
    except Exception as exc:
        await telegram(session, f"⚠️ ساخت تصویر {symbol} ناموفق بود: {type(exc).__name__}: {str(exc)[:250]}")


async def handle_report_callback(session, state, action):
    if action == "basket":
        snap = load_candidates()
        basket = build_signal_basket(snap.get("candidates", []), snap.get("reserve_candidates", []))
        symbols = [x.get("symbol") for x in basket]
        await telegram(session, format_basket_report(snap), report_menu_keyboard(symbols))
    elif action == "top10":
        snap = load_candidates()
        symbols = [x.get("symbol") for x in snap.get("candidates", []) if x.get("symbol")]
        await telegram(session, format_candidate_report(snap), report_menu_keyboard(symbols))
    elif action == "filters":
        snap = load_candidates()
        symbols = [x.get("symbol") for x in snap.get("candidates", []) if x.get("symbol")]
        await telegram(session, format_filter_report(snap), report_menu_keyboard(symbols))
    elif action == "signals":
        await send_saved_signals(session, state)
    elif action == "clear":
        keyboard = {"inline_keyboard": [
            [{"text": "بله، پاک شود", "callback_data": "report|clear_yes"},
             {"text": "انصراف", "callback_data": "report|clear_no"}],
            [{"text": "🏆 ده ارز برتر", "callback_data": "report|top10"},
             {"text": "🗂 سیگنال‌های ذخیره‌شده", "callback_data": "report|signals"}],
            [{"text": "🧹 پاک کردن سیگنال‌های ذخیره‌شده", "callback_data": "report|clear"}],
        ]}
        await telegram(session, "⚠️ آیا تمام سوابق سیگنال‌های ذخیره‌شده پاک شوند؟ فهرست ده ارز و ستاپ‌های فعال حفظ می‌شوند.", keyboard)
    elif action == "clear_yes":
        removed = len(state.get("saved_signals", []))
        state["saved_signals"] = []
        await telegram(session, f"✅ سوابق {removed} سیگنال پاک شد. فهرست ده ارز و ستاپ‌های فعال حفظ شدند.", report_menu_keyboard())
    elif action == "clear_no":
        await telegram(session, "عملیات پاک کردن لغو شد.", report_menu_keyboard())


async def scan_hourly_symbol(session, sem, symbol, state, market_prices=None, technical_ratings=None):
    async with sem:
        try:
            frame = await candles(session, symbol, "1h", LOOKBACK + 35)
            if frame is None:
                return None
            closed = closed_candles(frame, 3600)
            if closed is None or len(closed) < LOOKBACK:
                return None
            d = indicators(closed)
            if d.empty or not np.isfinite(pd.to_numeric(pd.Series([d.lr_slope_pct.iloc[-1]]), errors="coerce").iloc[0]):
                return None
            rating = (technical_ratings or {}).get(symbol, {})
            state.setdefault("filter_diagnostics", {})[symbol] = hourly_filter_diagnostic(d, rating)
            # Keep the 1h close for signal math; use the live ticker only for zone eligibility.
            current_price = (
                (market_prices or {}).get(symbol)
                if market_prices is not None else float(closed.close.iloc[-1])
            )
            current_slope = float(d.lr_slope_pct.iloc[-1])
            # One-time migration of older SMC/pivot boxes to the fixed 10x1h candle box.
            prior = state.setdefault("active_setups", {}).get(symbol)
            if prior and not str(prior.get("zone_source", "")).startswith("last_10x1h_"):
                refreshed_zone = build_price_zone(closed, prior.get("side"), float(d.lr_mid.iloc[-1]))
                if refreshed_zone:
                    prior.update(refreshed_zone)
                    prior["box_created_at"] = refreshed_zone["zone_created_at"]
            detected = detect_hourly(closed, d)
            setup = update_active_setups(
                state, detected, symbol, current_price, current_slope,
                require_rsi=False, require_macd=False,
            )
            if not setup or not setup.get("eligible"):
                return None
            # Keep the RSI-cross setup for three hours even before a box touch.
            # Afterwards require a live box touch and both directional triggers
            # on closed 15m/5m candles before it can remain in the ranked universe.
            cross_age = setup_timestamp_age_hours(setup.get("setup_time"))
            if cross_age >= 3.0:
                if not setup.get("in_zone"):
                    return None
                # On the later return to the fixed 1h box, re-check the same
                # two-closed-bar histogram-tip slope and current RSI line order.
                # This is separate from, and does not alter, the 15m/5m triggers.
                if not hourly_box_reentry_matches_side(setup, d):
                    return None
                try:
                    frame15 = await candles(session, symbol, "15m", 100)
                    trigger_now = pd.Timestamp.now(tz="UTC")
                    if not trigger_15m(frame15, setup.get("side"), rsi_cross_time=setup.get("rsi_cross")):
                        return None
                    frame5 = await candles(session, symbol, "5m", 100)
                    frame5 = closed_candles(frame5, 5 * 60, pd.Timestamp.now(tz="UTC"))
                    if not trigger_5m(frame5, setup.get("side")):
                        return None
                except Exception as exc:
                    logging.warning("%s retained setup box-trigger check failed: %s", symbol, exc)
                    return None
            # Technical Rating is report-only: retain its value and diagnostic
            # classification, but never use it to include/exclude a candidate.
            rating_1h = rating.get("ratings", {}).get("1h")
            setup["technical_rating_1h"] = rating_1h
            setup["technical_ratings_all"] = dict(rating.get("ratings", {}))
            setup["technical_rating_source"] = rating.get("source", "Kraken OHLCV local 26-vote")
            setup["technical_rating_status"] = rating.get("status", "unavailable")
            # Backfill cross-candle values for setups created before those report
            # fields existed; recover only from the exact stored closed-candle timestamp.
            if setup.get("rsi_cross") and not setup.get("rsi_cross_price"):
                setup.update(cross_snapshot_from_indicators(
                    d, setup.get("side"), setup.get("rsi_cross")
                ))
            # Refresh live oscillator values for display only. The original
            # qualifying RSI cross and MACD histogram-tip evidence remain immutable;
            # a later oscillator wiggle must not erase the stored support/resistance box.
            live_rsi = indicator_line_snapshot(d)
            for field in ("rsi_value", "rsi_signal", "macd_value", "macd_signal"):
                if live_rsi.get(field) is not None:
                    setup[field] = live_rsi[field]
            # Compare BUYs with the 24h low and SELLs with the 24h high,
            # using the last 24 CLOSED 1h candles and the live market price.
            day_window = closed.iloc[-24:]
            day_low = float(day_window.low.astype(float).min())
            day_high = float(day_window.high.astype(float).max())
            if (current_price is None or not np.isfinite(float(current_price))
                    or float(current_price) <= 0 or day_low <= 0 or day_high <= 0):
                return None
            side = setup.get("side")
            # Report the exact NEXUS SMC 1H fatigue score for this candidate.
            # It is informational in top-10; the signal stage rechecks and blocks it.
            fatigue_report = evaluate_hourly_fatigue(
                closed.reset_index().to_dict("records"),
                "bullish" if side == "BUY" else "bearish",
            )
            setup["hourly_fatigue_score"] = fatigue_report.get("score")
            setup["hourly_fatigue_status"] = fatigue_report.get("status", "unknown")
            if not hourly_fatigue_allows_candidate(fatigue_report):
                logging.info("%s %s candidate rejected: 1h fatigue status=%s",
                             symbol, side, fatigue_report.get("status", "unknown"))
                return None
            setup["hourly_fatigue_reason"] = fatigue_report.get("reason")
            setup["hourly_fatigue_evidence_groups"] = fatigue_report.get("evidence_group_count")
            if fatigue_report.get("status") == "unknown":
                logging.warning("%s %s 1h fatigue unknown: %s (closed_candles=%d)",
                                symbol, side, fatigue_report.get("reason"), len(closed))
            # Convert signed LogReg slope into directional strength: positive BUY
            # slope, or increasingly negative SELL slope, earns a higher score.
            directional_slope = current_slope if side == "BUY" else -current_slope
            if not np.isfinite(directional_slope) or directional_slope <= 0:
                return None
            # Set the live signed LogReg slope before the final eligibility gate:
            # the fixed RSI-cross evidence is checked against this current slope.
            setup["logreg_slope_pct"] = float(current_slope)
            # Ranking uses immutable discovery RSI/MACD evidence plus the
            # still-aligned live LogReg slope; later oscillator wiggles do not erase the box.
            if not candidate_report_eligible(setup):
                return None
            setup["rank_score"] = float(directional_slope)
            reference_24h = day_low if side == "BUY" else day_high
            distance_from_extreme_pct = (
                max(0.0, (float(current_price) - day_low) / day_low * 100.0)
                if side == "BUY"
                else max(0.0, (day_high - float(current_price)) / day_high * 100.0)
            )
            setup["day_low_24h"] = day_low
            setup["day_high_24h"] = day_high
            setup["reference_24h_price"] = reference_24h
            setup["distance_from_24h_extreme_pct"] = distance_from_extreme_pct
            # Keep the legacy field populated for older report consumers.
            setup["distance_from_day_low_pct"] = distance_from_extreme_pct
            return {**setup, "symbol": symbol}
        except Exception as exc:
            logging.warning("1h %s: %s", symbol, exc)
            return None


def calculate_trade_plan(side, entry, hourly_last10, lr_mid, lr_slope_log):
    """Build a stop/target/leverage plan; 30% is margin loss at stop, before costs."""
    if not hourly_last10 or entry <= 0:
        return None
    stop = min(float(x["low"]) for x in hourly_last10) if side == "BUY" else max(float(x["high"]) for x in hourly_last10)
    risk = entry - stop if side == "BUY" else stop - entry
    if risk <= 0:
        return None
    tp = float(lr_mid) * float(np.exp(float(lr_slope_log) * 24))
    if (side == "BUY" and tp <= entry) or (side == "SELL" and tp >= entry):
        return None
    risk_fraction = risk / entry
    reward = tp - entry if side == "BUY" else entry - tp
    return {
        "stop_loss": stop, "tp_24h": tp, "leverage": 0.30 / risk_fraction,
        "stop_distance_pct": risk_fraction * 100.0,
        "risk_reward": reward / risk,
        "stop_reference": "lowest_10x1h" if side == "BUY" else "highest_10x1h",
    }


async def check_entry(session, sem, candidate, market_prices=None):
    symbol, side = candidate["symbol"], candidate["side"]
    async with sem:
        try:
            frame1, frame15 = await asyncio.gather(
                candles(session, symbol, "1h", LOOKBACK + 35),
                candles(session, symbol, "15m", 100),
            )
            now = pd.Timestamp.now(tz="UTC")
            frame1 = closed_candles(frame1, 60 * 60, now)
            if frame1 is None or len(frame1) < 10:
                return None
            # Preserve the actual latest CLOSED candle. Dropping NaN rows here
            # would silently backfill RSI/MACD confirmation from an older candle.
            latest_lr = indicators(frame1)
            if latest_lr.empty:
                return None
            latest_row = latest_lr.iloc[-1]
            required_latest = ("lr_mid", "lr_slope_pct", "rsi_sig", "macd_sig")
            if any(
                col not in latest_row or not np.isfinite(float(latest_row[col]))
                for col in required_latest
            ):
                return None
            # NEXUS SMC directional fatigue guard: closed 1h candles only.
            # Unknown fatigue data fails closed so no unchecked signal is emitted.
            fatigue = evaluate_hourly_fatigue(
                frame1.reset_index().to_dict("records"),
                "bullish" if side == "BUY" else "bearish",
            )
            if not hourly_fatigue_allows_candidate(fatigue):
                logging.info("%s %s entry rejected: 1h fatigue status=%s (%s)",
                             symbol, side, fatigue.get("status", "unknown"), fatigue.get("reason"))
                return None
            # Recheck the original 1h RSI crossover candle against its own LogReg
            # midline. BUY must have crossed below it; SELL must have crossed above it.
            if not rsi_cross_axis_matches_side(candidate):
                logging.info(
                    "%s %s entry rejected: 1h RSI crossover candle is missing or on the wrong LogReg side",
                    symbol, side,
                )
                return None
            # Recheck the signed 1h LogReg slope at signal time. The stored
            # RSI-cross/MACD discovery event remains valid while its fixed box lives;
            # a later oscillator-line recross does not erase a return-to-box setup.
            signal_indicators = indicator_line_snapshot(latest_lr)
            latest_slope = float(latest_lr.lr_slope_pct.iloc[-1])
            if not np.isfinite(latest_slope) or (
                latest_slope <= 0 if side == "BUY" else latest_slope >= 0
            ):
                logging.info("%s %s entry rejected: 1h LogReg slope no longer aligned", symbol, side)
                return None
            t15 = trigger_15m(frame15, side, rsi_cross_time=candidate.get("rsi_cross"))
            if not t15:
                return None
            frame5 = await candles(session, symbol, "5m", 100)
            frame5 = closed_candles(frame5, 5 * 60, pd.Timestamp.now(tz="UTC"))
            t5 = trigger_5m(frame5, side)
            if not t5:
                return None
            # Entry and zone eligibility use the fresh live Kraken ticker snapshot,
            # never the last completed 10m candle close.
            live_entry = (market_prices or {}).get(symbol)
            if live_entry is None or not np.isfinite(float(live_entry)) or float(live_entry) <= 0:
                logging.info("%s %s entry rejected: live market price unavailable", symbol, side)
                return None
            entry = float(live_entry)
            # The live price must have touched the stored 10x1h support/resistance box;
            # both touch and entry trigger must occur within 24h of box creation.
            if not entry_zone_allowed(candidate, entry, now):
                return None
            signal_lr_mid = float(latest_lr.lr_mid.iloc[-1])
            signal_slope_log = float(np.log1p(float(latest_lr.lr_slope_pct.iloc[-1]) / 100.0))
            last10 = frame1.iloc[-10:].to_dict("records")
            # Project the next 24h from the regression state at signal time, not the old discovery candle.
            plan = calculate_trade_plan(side, entry, last10, signal_lr_mid, signal_slope_log)
            if plan.get("stop_status") != "معتبر":
                logging.info("%s: signal continues with invalid stop metadata", symbol)
            if plan.get("tp_status") != "معتبر":
                logging.info("%s: signal continues with invalid 24h LogReg target metadata", symbol)
            if plan.get("leverage") is None:
                logging.info("%s: signal continues without a calculable leverage", symbol)
            return {
                "symbol": symbol, "side": side, "hour_candle": candidate["hour_candle"],
                "rank_score": candidate["rank_score"], "logreg_slope_pct": latest_slope,
                "price": entry, **signal_indicators,
                "hourly_fatigue_score": fatigue.get("score"),
                "hourly_fatigue_status": fatigue.get("status"),
                "hourly_fatigue_reason": fatigue.get("reason"),
                "hourly_fatigue_evidence_groups": fatigue.get("evidence_group_count"),
                "technical_ratings_all": candidate.get("technical_ratings_all", {}),
                "macd_setup_value": candidate.get("macd_setup_value", candidate.get("macd_value")),
                "macd_setup_signal": candidate.get("macd_setup_signal", candidate.get("macd_signal")),
                "macd_setup_hist_slope": candidate.get("macd_setup_hist_slope", candidate.get("macd_hist_slope")),
                "macd_cross": candidate.get("macd_cross"),
                "macd_cross_value": candidate.get("macd_cross_value"),
                "macd_cross_signal": candidate.get("macd_cross_signal"),
                "macd_cross_zero_position": candidate.get("macd_cross_zero_position"),
                "lr_mid": signal_lr_mid, "trigger_15m": t15, "trigger_5m": t5,
                "rsi_cross": candidate.get("rsi_cross"),
                "rsi_cross_price": candidate.get("rsi_cross_price"),
                "rsi_cross_lr_mid": candidate.get("rsi_cross_lr_mid"),
                "rsi_cross_axis_position": candidate.get("rsi_cross_axis_position"),
                "zone_low": candidate.get("zone_low"), "zone_high": candidate.get("zone_high"),
                "zone_source": candidate.get("zone_source", "unavailable_during_grace"),                "setup_time": candidate.get("setup_time"), "margin_loss_pct": 30.0, **plan,
            }
        except Exception as exc:
            logging.warning("Entry trigger %s: %s", symbol, exc)
            return None


def chart_keyboard(symbols):
    rows = []
    for i in range(0, len(symbols), 2):
        rows.append([{"text": f"📊 {s.replace('PF_', '')}", "callback_data": f"chart|{s}"} for s in symbols[i:i+2]])
    return {"inline_keyboard": rows}


async def send_chart(session, symbol, state=None):
    h1, m30, m15, btc = await asyncio.gather(
        candles(session, symbol, "1h", 480), candles(session, symbol, "30m", 480),
        candles(session, symbol, "15m", 480), candles(session, "PF_XBTUSD", "1h", 480))
    now = pd.Timestamp.now(tz="UTC")
    def rows(frame, seconds):
        frame = closed_candles(frame, seconds, now)
        if frame is None: return []
        data = frame.reset_index()
        data["time"] = data["time"].astype("int64") // 10**6
        return data.to_dict("records")
    active = (state if state is not None else load_state()).get("active_setups", {}).get(symbol, {})
    zone = None
    if active.get("zone_low") is not None and active.get("zone_high") is not None:
        zone = {
            "side": active.get("side"), "low": float(active["zone_low"]),
            "high": float(active["zone_high"]), "source": active.get("zone_source", "last_10x1h"),
            "created_at": active.get("box_created_at") or active.get("zone_created_at"),
            "valid_until": active.get("zone_valid_until", "34h from box creation"),
        }
    png = render_chart(symbol, rows(h1,3600), rows(m30,1800), rows(m15,900), rows(btc,3600), zone=zone)
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    form = aiohttp.FormData()
    form.add_field("chat_id", chat); form.add_field("caption", f"نمودار درخواستی | {symbol}")
    form.add_field("photo", png, filename=f"{symbol}.png", content_type="image/png")
    current_symbols = [x.get("symbol") for x in load_candidates().get("candidates", []) if x.get("symbol")]
    form.add_field("reply_markup", json.dumps(report_menu_keyboard(current_symbols), ensure_ascii=False))
    async with session.post(f"https://api.telegram.org/bot{token}/sendPhoto", data=form,
                            timeout=aiohttp.ClientTimeout(total=90)) as response:
        response.raise_for_status()
        result = await response.json()
        if not result.get("ok"): raise RuntimeError(f"Telegram sendPhoto failed: {result}")


async def process_telegram_callbacks(session, state):
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), str(os.getenv("TELEGRAM_CHAT_ID", ""))
    if not token or not chat:
        return
    try:
        data = await get_json(
            session, f"https://api.telegram.org/bot{token}/getUpdates",
            {"offset": int(state.get("telegram_offset", 0)), "timeout": 0,
             "allowed_updates": '["message","callback_query"]'}
        )
        for update in sorted(data.get("result", []), key=lambda x: x.get("update_id", 0)):
            state["telegram_offset"] = int(update["update_id"]) + 1
            callback = update.get("callback_query")
            if callback:
                message = callback.get("message") or {}
                if str((message.get("chat") or {}).get("id", "")) != chat:
                    continue
                async with session.post(
                    f"https://api.telegram.org/bot{token}/answerCallbackQuery",
                    json={"callback_query_id": callback.get("id"), "text": "درخواست دریافت شد."},
                    timeout=20
                ) as response:
                    response.raise_for_status()
                action = str(callback.get("data") or "")
                if action.startswith("asset|"):
                    symbol = action.split("|", 1)[1]
                    await handle_asset_callback(session, state, symbol)
                elif action.startswith("chart|"):
                    # Backward compatibility for already-delivered chart buttons.
                    symbol = action.split("|", 1)[1]
                    if symbol.startswith("PF_"):
                        try:
                            await send_chart(session, symbol, state)
                        except Exception as exc:
                            await telegram(session, f"⚠️ ساخت تصویر {symbol} ناموفق بود: {type(exc).__name__}: {str(exc)[:250]}")
                elif action.startswith("report|"):
                    await handle_report_callback(session, state, action.split("|", 1)[1])
                continue

    except Exception as exc:
        logging.warning("Telegram update polling failed: %s", exc)

async def dispatch_scanner_successor(session):
    token = os.getenv("GITHUB_TOKEN")
    repository = os.getenv("GITHUB_REPOSITORY")
    if not token or not repository:
        logging.error("Cannot chain scanner run: GITHUB_TOKEN or GITHUB_REPOSITORY is missing.")
        return False
    url = f"https://api.github.com/repos/{repository}/actions/workflows/scanner.yml/dispatches"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    for attempt in range(5):
        try:
            async with session.post(
                url, json={"ref": "main"}, headers=headers,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as response:
                if response.status in (201, 204):
                    logging.info("Next continuous scanner run dispatched.")
                    return True
                body = await response.text()
                raise RuntimeError(f"GitHub dispatch HTTP {response.status}: {body[:300]}")
        except Exception as exc:
            logging.warning("Scanner successor dispatch attempt %d/5 failed: %s", attempt + 1, exc)
            if attempt < 4:
                await asyncio.sleep(min(30, 2 ** (attempt + 1)))
    logging.error("Scanner successor was not dispatched; guardian will recover it.")
    return False


def tehran_now():
    return datetime.now(timezone.utc).astimezone(TEHRAN).strftime("%Y-%m-%d %H:%M:%S")


async def main():
    connector = aiohttp.TCPConnector(limit=WORKERS)
    runtime = max(60, int(os.getenv("SCAN_RUNTIME_SECONDS", "210")))
    deadline = time.monotonic() + runtime
    async with aiohttp.ClientSession(connector=connector) as session:
        symbols = await instruments(session)
        logging.info("Loaded %d active PF futures contracts", len(symbols))
        state = load_state()
        # Telegram polling is owned by the independent long-poll listener workflow.
        # The scanner only publishes snapshots and signal reports; it never competes for getUpdates.
        sem = asyncio.Semaphore(WORKERS)
        cycle = 0
        last_top10_publish = 0.0
        last_state_publish = 0.0
        last_top10_signature = None
        while time.monotonic() < deadline:
            cycle += 1
            # The active PF futures universe is loaded once above; every symbol is scanned each cycle.
            logging.info("Cycle %d: scanning all %d active PF futures contracts for 1h crosses", cycle, len(symbols))
            market_prices = await current_market_prices(session)
            logging.info("Received live prices for %d/%d PF contracts", len(market_prices), len(symbols))
            ratings = await fetch_local_technical_ratings(session, symbols, candles, closed_candles, sem, timeframes=("1h",))
            rating_ok = sum(1 for x in ratings.values() if x.get("ratings", {}).get("1h") is not None)
            logging.info("Kraken local Technical Rating 1h available: %d/%d", rating_ok, len(symbols))
            btc_hourly = None
            try:
                btc_frame = await candles(session, 'PF_XBTUSD', '1h', LOOKBACK + 35)
                btc_closed = closed_candles(btc_frame, 3600)
                btc_data = indicators(btc_closed) if btc_closed is not None and len(btc_closed) >= LOOKBACK else None
                btc_hourly = build_btc_signal_context(btc_data, ratings.get('PF_XBTUSD', {}))
            except Exception as exc:
                logging.warning('BTC 1h signal context unavailable: %s', exc)
                btc_hourly = build_btc_signal_context(None, ratings.get('PF_XBTUSD', {}))
            state["filter_diagnostics"] = {}
            hourly = await asyncio.gather(*(
                scan_hourly_symbol(session, sem, s, state, market_prices, ratings) for s in symbols
            ))
            filter_summary = summarize_filter_diagnostics(state.get("filter_diagnostics", {}))
            for side in ("BUY", "SELL"):
                logging.info("1h FILTER %s: %s", side, json.dumps(filter_summary[side], ensure_ascii=False))
            # Rank the complete eligible universe once; only the first ten are displayed.
            # Former Top-10 members displaced by ranking may enter a separate signal-only reserve.
            ranked_all = rank_candidates(hourly, limit=max(1, len(hourly)))
            candidates = ranked_all[:TOP_N]
            reserve_candidates = update_top10_reserve(
                state, ranked_all, candidates
            )
            candidates = await refresh_candidate_triggers(session, sem, candidates)
            save_candidates._diagnostics = filter_summary
            save_candidates(candidates, btc_hourly, reserve_candidates=reserve_candidates)
            snapshot = load_candidates()
            snapshot_signature = "|".join(
                f"{c.get('symbol')}:{c.get('side')}:{c.get('setup_time')}:{c.get('zone_low')}:{c.get('zone_high')}"
                for c in candidates
            )
            publish_clock = time.monotonic()
            if snapshot_signature != last_top10_signature or publish_clock - last_top10_publish >= 300:
                try:
                    published = await publish_repo_json(
                        session, "top10.json", snapshot, "Refresh live top-10 scanner snapshot"
                    )
                    if published is not None:
                        last_top10_signature = snapshot_signature
                        last_top10_publish = time.monotonic()
                except Exception as exc:
                    logging.warning("Top-10 snapshot publish failed: %s", exc)
            # The latest top-10 snapshot is stored silently; the user requests its report from the Telegram button.
            signal_pool = list(candidates)
            signal_symbols = {item.get("symbol") for item in signal_pool}
            signal_pool.extend(
                item for item in reserve_candidates
                if item.get("symbol") not in signal_symbols
            )
            entries = await asyncio.gather(
                *(check_entry(session, sem, c, market_prices) for c in signal_pool)
            )
            daily_top10_symbols = {
                item.get("symbol") for item in candidates if item.get("symbol")
            }
            for entry in entries:
                if not entry:
                    continue
                # Preserve the daily Top-10 marker in the archived report metadata.
                entry["daily_top10"] = entry.get("symbol") in daily_top10_symbols
                setup_identity = entry.get("setup_time") or entry.get("rsi_cross") or entry["hour_candle"]
                key = f"{entry['symbol']}:{entry['side']}:{setup_identity}"
                if signal_already_sent(
                    state, entry["symbol"], key, entry["side"], setup_identity
                ):
                    continue
                message = format_signal_message(entry, btc_hourly)
                logging.info(message.replace("\n", " | "))
                signal_symbols = list(dict.fromkeys(
                    [x.get("symbol") for x in candidates if x.get("symbol")]
                    + [entry.get("symbol")]
                ))
                delivered = await telegram(session, message, report_menu_keyboard(signal_symbols))
                if delivered:
                    archive_signal(state, entry, key, btc_hourly)
                    state[entry["symbol"]] = key
                    save_state(state)
                    try:
                        published_state = await publish_repo_json(
                            session, "state.json", state, "Persist newly delivered scanner signal"
                        )
                        if published_state is not None:
                            state = published_state
                            save_state(state)
                            last_state_publish = time.monotonic()
                    except Exception as exc:
                        logging.warning("Signal state publish failed: %s", exc)
                    # Images are sent only when the user presses that asset's Telegram button.
            save_state(state)
            state_clock = time.monotonic()
            if state_clock - last_state_publish >= 300:
                try:
                    published_state = await publish_repo_json(
                        session, "state.json", state, "Refresh active scanner state and signal archive"
                    )
                    if published_state is not None:
                        state = published_state
                        save_state(state)
                        last_state_publish = time.monotonic()
                except Exception as exc:
                    logging.warning("Scanner state publish failed: %s", exc)
            remaining = deadline - time.monotonic()
            if remaining > 0:
                await asyncio.sleep(min(POLL_SECONDS, remaining))
        # Queue the next bounded GitHub Actions run before this runner exits.
        await dispatch_scanner_successor(session)



def aggregate_10m_candles(frame5, now=None):
    """Build complete 10m OHLCV bars from closed 5m Kraken candles."""
    if frame5 is None or frame5.empty:
        return None
    now = now or pd.Timestamp.now(tz="UTC")
    closed5 = closed_candles(frame5, 5 * 60, now)
    if closed5 is None or closed5.empty:
        return None
    grouped = closed5.resample("10min", label="left", closed="left", origin="epoch").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"),
        close_count=("close", "count"),
    )
    grouped = grouped[grouped["close_count"] == 2].drop(columns=["close_count"])
    grouped = closed_candles(grouped, 10 * 60, now)
    return grouped if grouped is not None and not grouped.empty else None


def trigger_10m(frame, side):
    """10m entry: close breaks the previous three-bar range with elevated volume and EMA alignment."""
    if frame is None or len(frame) < 30:
        return None
    d = indicators(frame).dropna(subset=["ema20", "ema9", "ema21"])
    if len(d) < 22:
        return None
    i = len(d) - 1
    prior = d.iloc[i - 3:i]
    baseline = float(d.volume.iloc[i - 20:i].mean())
    volume_ok = baseline <= 0 or d.volume.iloc[i] >= 1.2 * baseline
    if side == "BUY":
        breakout = d.close.iloc[i] > prior.high.max()
        trend = d.close.iloc[i] > d.ema20.iloc[i] and d.ema9.iloc[i] > d.ema21.iloc[i]
    else:
        breakout = d.close.iloc[i] < prior.low.min()
        trend = d.close.iloc[i] < d.ema20.iloc[i] and d.ema9.iloc[i] < d.ema21.iloc[i]
    if breakout and trend and volume_ok:
        return d.index[i].isoformat()
    return None



def trigger_mark(value):
    return "✓" if value else "✗"


def _percentile_scores(values, higher_is_better):
    """Map a metric to 0..100 percentile scores; tied values share their average rank."""
    count = len(values)
    if count <= 1:
        return [100.0] * count
    order = sorted(range(count), key=lambda i: values[i], reverse=higher_is_better)
    scores = [0.0] * count
    position = 0
    while position < count:
        end = position + 1
        value = values[order[position]]
        while end < count and values[order[end]] == value:
            end += 1
        average_rank = (position + end - 1) / 2.0
        score = 100.0 - 100.0 * average_rank / (count - 1)
        for offset in range(position, end):
            scores[order[offset]] = score
        position = end
    return scores



def rsi_position_matches_side(item):
    """Fail closed unless the latest closed 1h RSI lines agree with the setup side."""
    try:
        value = float(item["rsi_value"])
        signal = float(item["rsi_signal"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return False
    if not (np.isfinite(value) and np.isfinite(signal)):
        return False
    if side == "BUY":
        return value > signal
    if side == "SELL":
        return value < signal
    return False


def macd_position_matches_side(item):
    """Require only the connected last-two histogram-tip slope to match BUY/SELL."""
    side = item.get("side")
    try:
        slope = float(item.get("macd_setup_hist_slope", item.get("macd_hist_slope")))
    except (KeyError, TypeError, ValueError):
        return False
    if not np.isfinite(slope) or slope == 0:
        return False
    return slope > 0 if side == "BUY" else slope < 0 if side == "SELL" else False


def hourly_fatigue_allows_candidate(report):
    """Only a positively confirmed healthy 1h fatigue state may pass selection or signal checks."""
    return isinstance(report, dict) and report.get("status") == "healthy"


def hourly_box_reentry_matches_side(setup, hourly):
    """At the 1h box revisit, require live RSI ordering and the latest two histogram tips to align."""
    if not isinstance(setup, dict) or hourly is None or len(hourly) < 2:
        return False
    side = setup.get("side")
    if side not in ("BUY", "SELL") or "macd_hist" not in hourly:
        return False
    if not histogram_tip_slope_matches_side(hourly["macd_hist"].iloc[-2:].to_numpy(), side):
        return False
    live = indicator_line_snapshot(hourly)
    return rsi_position_matches_side({**setup, **live})


def rsi_cross_axis_matches_side(item):
    """Validate RSI at the exact RSI/Signal intersection against RSI 50 and signed LogReg slope."""
    try:
        rsi = float(item["rsi_cross_rsi"])
        slope = float(item["logreg_slope_pct"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return False
    if not np.isfinite(slope):
        return False
    rsi_ok = np.isfinite(rsi) and (
        rsi < 50 if side == "BUY" else rsi > 50 if side == "SELL" else False
    )
    candle_ok = False
    try:
        latest_close = float(item["price"])
        latest_mid = float(item["lr_mid"])
        if np.isfinite(latest_close) and np.isfinite(latest_mid):
            candle_ok = latest_close < latest_mid if side == "BUY" else latest_close > latest_mid if side == "SELL" else False
    except (KeyError, TypeError, ValueError):
        pass
    direction_ok = rsi_ok or candle_ok
    if side == "BUY":
        return direction_ok and slope > 0
    if side == "SELL":
        return direction_ok and slope < 0
    return False


def macd_cross_matches_side(item):
    """Validate the immutable MACD cross direction and its location relative to zero."""
    try:
        value = float(item["macd_cross_value"])
        signal = float(item["macd_cross_signal"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return False
    if not item.get("macd_cross") or not (np.isfinite(value) and np.isfinite(signal)):
        return False
    if side == "BUY":
        return value > signal and value < 0 and signal < 0
    if side == "SELL":
        return value < signal and value > 0 and signal > 0
    return False


def oscillator_positions_match_side(item):
    return rsi_position_matches_side(item) and macd_position_matches_side(item)


def candidate_report_eligible(item):
    """Keep a setup eligible from its confirmed RSI cross + 1h histogram-tip slope.
    Current oscillator movement does not erase the fixed box; the return-to-box
    stage separately rechecks live RSI ordering and the current two-tip slope.
    """
    if not isinstance(item, dict):
        return False
    if item.get("side") not in ("BUY", "SELL"):
        return False
    # Legacy snapshots have no immutable RSI-cross candle fields; keep their
    # previous strict live-oscillator validation during migration.
    rsi_discovery_fields = (
        "rsi_cross_price", "rsi_cross_lr_mid", "rsi_cross_rsi",
        "rsi_cross_signal", "logreg_slope_pct", "zone_low", "zone_high",
    )
    if any(item.get(field) is None for field in rsi_discovery_fields):
        return oscillator_positions_match_side(item)
    try:
        slope = float(item.get("logreg_slope_pct"))
        low, high = float(item.get("zone_low")), float(item.get("zone_high"))
    except (TypeError, ValueError):
        return False
    if not (np.isfinite(slope) and np.isfinite(low) and np.isfinite(high)
            and low > 0 and high > low):
        return False
    if item["side"] == "BUY" and slope <= 0:
        return False
    if item["side"] == "SELL" and slope >= 0:
        return False
    return (
        rsi_cross_axis_matches_side(item)
        and macd_position_matches_side(item)
    )


def macd_position_description(item):
    side = item.get("side")
    try:
        slope = float(item.get("macd_setup_hist_slope", item.get("macd_hist_slope")))
    except (KeyError, TypeError, ValueError):
        return "تأیید MACD نامشخص"
    if not np.isfinite(slope) or slope == 0:
        return "شیب خط اتصال دو نوک آخر هیستوگرام نامشخص یا صفر"
    histogram_text = "صعودی" if slope > 0 else "نزولی"
    aligned = (slope > 0 if side == "BUY" else slope < 0 if side == "SELL" else False)
    return f"شیب خط اتصال دو نوک آخر هیستوگرام {histogram_text} ({'همسو' if aligned else 'خلاف جهت'} {side})"


def rsi_position_description(item):
    """Build the displayed RSI relationship from numeric values, never stale text fields."""
    try:
        value = float(item["rsi_value"])
        signal = float(item["rsi_signal"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return "موقعیت RSI نامشخص"
    if not np.isfinite(value) or not np.isfinite(signal):
        return "موقعیت RSI نامشخص"
    relation = "RSI بالاتر از Signal" if value > signal else (
        "RSI پایین‌تر از Signal" if value < signal else "RSI برابر Signal"
    )
    if side in ("BUY", "SELL"):
        aligned = (value > signal) if side == "BUY" else (value < signal)
        return f"{relation} ({'همسو' if aligned else 'خلاف جهت'} {side})"
    return relation


def update_top10_reserve(state, ranked_all, current_top10, now=None):
    """Preserve displaced setups and their original three-hour / stage-two clocks."""
    now_value = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if now_value.tzinfo is None:
        now_value = now_value.tz_localize("UTC")
    now_value = now_value.tz_convert("UTC")
    now_text = now_value.isoformat()

    def same_setup(left, right):
        return (
            isinstance(left, dict) and isinstance(right, dict)
            and left.get("symbol") == right.get("symbol")
            and left.get("side") == right.get("side")
            and left.get("setup_time") == right.get("setup_time")
        )

    def timestamp(value):
        try:
            if value is None:
                return None
            parsed = pd.Timestamp(value)
            if pd.isna(parsed):
                return None
            if parsed.tzinfo is None:
                parsed = parsed.tz_localize("UTC")
            return parsed.tz_convert("UTC")
        except (TypeError, ValueError, OverflowError):
            return None

    def first_valid_timestamp(*values):
        for value in values:
            parsed = timestamp(value)
            if parsed is not None:
                return parsed
        return None

    def attach_lifecycle(item, previous=None):
        previous = previous if isinstance(previous, dict) else {}
        first_top10 = first_valid_timestamp(
            previous.get("last_top10_at"), item.get("last_top10_at")
        )
        if first_top10 is None:
            first_top10 = now_value
        reentry_at = first_valid_timestamp(
            previous.get("reentry_at"), item.get("reentry_at")
        )
        if reentry_at is not None and (now_value - reentry_at).total_seconds() >= 3 * 3600:
            reentry_at = None
        initial_active = (now_value - first_top10).total_seconds() < 3 * 3600
        stage2_active = (
            not initial_active and reentry_at is not None
            and (now_value - reentry_at).total_seconds() < 3 * 3600
        )
        phase = "initial" if initial_active else "stage2" if stage2_active else "stage2_waiting"
        item.update({
            "last_top10_at": first_top10.isoformat(),
            "reentry_at": reentry_at.isoformat() if reentry_at is not None else None,
            "stage2_last_in_zone": previous.get(
                "stage2_last_in_zone", item.get("stage2_last_in_zone", item.get("in_zone"))
            ),
            "stage2_return_seen": bool(previous.get(
                "stage2_return_seen", item.get("stage2_return_seen", False)
            )),
            "lifecycle_phase": phase,
            "signal_window_active": initial_active or stage2_active,
            "signal_window_start_at": (
                reentry_at.isoformat() if stage2_active
                else first_top10.isoformat() if initial_active else None
            ),
        })
        return item

    ranked_by_symbol = {
        item.get("symbol"): item for item in ranked_all
        if isinstance(item, dict) and item.get("symbol")
    }
    current_by_symbol = {
        item.get("symbol"): item for item in current_top10
        if isinstance(item, dict) and item.get("symbol")
    }
    previous_main = state.get("top10_members", [])
    previous_reserve = state.get("top10_reserve", [])
    previous_by_symbol = {
        item.get("symbol"): item for item in list(previous_main) + list(previous_reserve)
        if isinstance(item, dict) and item.get("symbol")
    }

    reserve_by_symbol = {}
    active_setups = state.get("active_setups", {})
    for previous in list(previous_main) + list(previous_reserve):
        if not isinstance(previous, dict):
            continue
        symbol = previous.get("symbol")
        if not symbol or symbol in current_by_symbol:
            continue
        latest = ranked_by_symbol.get(symbol)
        if latest is None:
            active = active_setups.get(symbol) if isinstance(active_setups, dict) else None
            if (
                isinstance(active, dict) and active.get("eligible")
                and same_setup(previous, active)
            ):
                latest = {**previous, **active, "symbol": symbol}
        if not latest or not same_setup(previous, latest):
            continue
        first_top10 = first_valid_timestamp(
            previous.get("last_top10_at"), latest.get("last_top10_at")
        )
        if first_top10 is None:
            continue
        reserve_item = attach_lifecycle(
            {**latest, "displaced_at": previous.get("displaced_at") or now_text},
            previous,
        )
        reserve_by_symbol[symbol] = reserve_item

    next_members = []
    for item in current_top10:
        symbol = item.get("symbol")
        previous = previous_by_symbol.get(symbol, {})
        if not same_setup(previous, item):
            previous = {}
        attach_lifecycle(item, previous)
        next_members.append({
            "symbol": symbol,
            "side": item.get("side"),
            "setup_time": item.get("setup_time"),
            "last_top10_at": item.get("last_top10_at"),
            "reentry_at": item.get("reentry_at"),
            "stage2_last_in_zone": item.get("stage2_last_in_zone"),
            "stage2_return_seen": item.get("stage2_return_seen", False),
        })

    reserve = sorted(
        reserve_by_symbol.values(),
        key=lambda item: item.get("last_top10_at") or "",
    )
    state["top10_members"] = next_members
    state["top10_reserve"] = reserve
    return reserve


def rank_candidates(items, limit=TOP_N):
    """Equal-weight ranking: BUY proximity to 24h low / SELL proximity to 24h high, plus directional slope."""
    valid = []
    for item in items:
        if not item:
            continue
        # The original RSI cross and MACD histogram-tip confirmation establish
        # the setup. Do not discard its fixed box when live oscillator lines move.
        if not candidate_report_eligible(item):
            continue
        distance = item.get("distance_from_24h_extreme_pct")
        if distance is None:
            # Backward compatibility for existing BUY-only snapshots/tests.
            distance = item.get("distance_from_day_low_pct")
        try:
            distance = float(distance)
            slope_strength = float(item.get("rank_score", 0) or 0)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(distance) or distance < 0 or not np.isfinite(slope_strength) or slope_strength <= 0:
            continue
        item["distance_from_24h_extreme_pct"] = distance
        valid.append(item)
    if not valid:
        return []
    proximity_scores = _percentile_scores(
        [float(x["distance_from_24h_extreme_pct"]) for x in valid],
        higher_is_better=False,
    )
    slope_scores = _percentile_scores(
        [float(x["rank_score"]) for x in valid],
        higher_is_better=True,
    )
    for item, proximity, slope in zip(valid, proximity_scores, slope_scores):
        item["proximity_score"] = proximity
        item["slope_score"] = slope
        item["average_score"] = (proximity + slope) / 2.0
    ranked = sorted(valid, key=lambda x: x["average_score"], reverse=True)[:limit]
    for rank, item in enumerate(ranked, 1):
        item["rank"] = rank
    return ranked


async def get_json(session, url, params=None):
    async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=20)) as response:
        response.raise_for_status()
        return await response.json()


async def instruments(session):
    data = await get_json(session, BASE + "/derivatives/api/v3/instruments")
    return sorted({
        item.get("symbol") for item in data.get("instruments", [])
        if item.get("symbol", "").startswith("PF_")
        and item.get("tradeable", True)
        and item.get("suspended", False) is False
    })


def ticker_market_price(ticker, now=None):
    """Use a fresh last fill; fall back to the live bid/ask midpoint or mark price."""
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    last = pd.to_numeric(ticker.get("last"), errors="coerce")
    stamp = pd.to_datetime(ticker.get("lastTime"), utc=True, errors="coerce")
    if pd.notna(last) and float(last) > 0 and pd.notna(stamp):
        age = (now.tz_convert("UTC") - stamp).total_seconds()
        if -30 <= age <= 120:
            return float(last)
    bid = pd.to_numeric(ticker.get("bid"), errors="coerce")
    ask = pd.to_numeric(ticker.get("ask"), errors="coerce")
    if pd.notna(bid) and pd.notna(ask) and 0 < float(bid) <= float(ask):
        return (float(bid) + float(ask)) / 2.0
    mark = pd.to_numeric(ticker.get("markPrice"), errors="coerce")
    return float(mark) if pd.notna(mark) and float(mark) > 0 else None


async def current_market_prices(session):
    """Fetch one batch of live Kraken Futures prices for all PF contracts."""
    try:
        data = await get_json(session, BASE + "/derivatives/api/v3/tickers")
    except Exception as exc:
        logging.warning("Live ticker snapshot unavailable: %s", exc)
        return {}
    prices = {}
    for ticker in data.get("tickers", []):
        symbol = str(ticker.get("symbol") or "").upper()
        if not symbol.startswith("PF_"):
            continue
        price = ticker_market_price(ticker)
        if price is not None:
            prices[symbol] = price
    return prices


async def candles(session, symbol, timeframe, count):
    data = await get_json(
        session, f"{BASE}/api/charts/v1/trade/{symbol}/{timeframe}", {"count": count}
    )
    rows = data.get("candles", [])
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    df = df.set_index("time").sort_index()
    for col in ("open", "high", "low", "close", "volume"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["close"])


async def telegram(session, message, reply_markup=None):
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:
        logging.warning("Telegram secrets are not configured; message not delivered.")
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": chat, "text": message}
    # Inline controls are attached to this message, so the latest bot message owns the buttons.
    payload["reply_markup"] = reply_markup or report_menu_keyboard()
    # Telegram can reset transient connections; never let a report outage stop Kraken scanning.
    for attempt in range(1, 4):
        try:
            async with session.post(url, json=payload, timeout=20) as response:
                response.raise_for_status()
                result = await response.json()
                if not result.get("ok"):
                    logging.warning("Telegram rejected message: %s", result)
                    return False
                return True
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            logging.warning("Telegram send attempt %d/3 failed: %s", attempt, exc)
            if attempt < 3:
                await asyncio.sleep(attempt)
    return False


def load_state():
    try:
        state = json.loads(STATE.read_text())
        if not isinstance(state, dict):
            return {}
    except (OSError, ValueError):
        return {}
    # Migrate historical delivered-signal identities to the original 1h setup
    # timestamp. This keeps deduplication intact even after the archive is cleared.
    stable_keys = set(state.get("sent_setup_keys", []))
    for item in state.get("saved_signals", []):
        if not isinstance(item, dict):
            continue
        stamp = item.get("setup_time") or item.get("rsi_cross")
        if item.get("symbol") and item.get("side") and stamp:
            stable_keys.add(f"{item['symbol']}:{item['side']}:{stamp}")
    state["sent_setup_keys"] = sorted(stable_keys)
    return state


def save_state(state):
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2))


def save_candidates(candidates, btc_context=None, market_window=None, reserve_candidates=None):
    valid = [item for item in candidates if isinstance(item, dict) and candidate_report_eligible(item)]
    reserve = [item for item in (reserve_candidates or []) if isinstance(item, dict) and candidate_report_eligible(item)]
    snapshot = {"updated_at_tehran": tehran_now(), "count": len(valid), "candidates": valid,
                "reserve_count": len(reserve), "reserve_candidates": reserve,
                "filter_diagnostics": getattr(save_candidates, "_diagnostics", {}),
                "btc_context": btc_context or {},
                "market_window": market_window or (btc_context or {}).get("market_window", {})}
    CANDIDATES_FILE.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2))


def load_candidates():
    try:
        data = json.loads(CANDIDATES_FILE.read_text())
        if isinstance(data, list):
            snapshot = {"updated_at_tehran": "نامشخص", "candidates": data}
        else:
            snapshot = data if isinstance(data, dict) else {"candidates": []}
        # Telegram reports must never expose stale/legacy rows whose RSI ordering
        # is missing or now conflicts with their BUY/SELL direction.
        snapshot["candidates"] = [
            item for item in snapshot.get("candidates", [])
            if isinstance(item, dict) and candidate_report_eligible(item)
        ]
        snapshot["count"] = len(snapshot["candidates"])
        snapshot["reserve_candidates"] = [
            item for item in snapshot.get("reserve_candidates", [])
            if isinstance(item, dict) and candidate_report_eligible(item)
        ]
        snapshot["reserve_count"] = len(snapshot["reserve_candidates"])
        return snapshot
    except (OSError, ValueError):
        return {"candidates": []}


def merge_persisted_state(local, remote):
    """Merge scanner state with listener updates without undoing a user archive clear."""
    merged = {**remote, **local}
    local_clear = local.get("saved_signals_cleared_at")
    remote_clear = remote.get("saved_signals_cleared_at")
    clear_at = max((x for x in (local_clear, remote_clear) if x), default=None)
    local_was_cleared = bool(remote_clear and (not local_clear or remote_clear > local_clear))

    if local_was_cleared:
        signals = list(remote.get("saved_signals", [])) + [
            item for item in local.get("saved_signals", [])
            if item.get("created_at_utc") and item["created_at_utc"] > remote_clear
        ]
    else:
        signals = list(remote.get("saved_signals", [])) + list(local.get("saved_signals", []))
        if clear_at:            signals = [
                item for item in signals
                if item.get("created_at_utc") and item["created_at_utc"] > clear_at
            ]
    unique = {}
    for item in signals:
        key = item.get("signal_key")
        if key:
            unique[key] = item
    merged["saved_signals"] = list(unique.values())
    merged["saved_signals_cleared_at"] = clear_at
    merged["sent_signal_keys"] = sorted(
        set(remote.get("sent_signal_keys", [])) | set(local.get("sent_signal_keys", []))
    )
    stable_keys = set(remote.get("sent_setup_keys", [])) | set(local.get("sent_setup_keys", []))
    for item in merged.get("saved_signals", []):
        if isinstance(item, dict):
            stamp = item.get("setup_time") or item.get("rsi_cross")
            if item.get("symbol") and item.get("side") and stamp:
                stable_keys.add(f"{item['symbol']}:{item['side']}:{stamp}")
    merged["sent_setup_keys"] = sorted(stable_keys)
    if remote.get("telegram_offset") is not None or local.get("telegram_offset") is not None:
        merged["telegram_offset"] = max(            int(remote.get("telegram_offset", 0) or 0),
            int(local.get("telegram_offset", 0) or 0),
        )
    return merged


async def publish_repo_json(session, path, value, message):
    """Persist live snapshots/state to main through the GitHub contents API."""
    token = os.getenv("GITHUB_TOKEN")
    repository = os.getenv("GITHUB_REPOSITORY")
    if not token or not repository:
        logging.warning("Cannot publish %s: GitHub token/repository is missing", path)
        return None
    url = f"https://api.github.com/repos/{repository}/contents/{path}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    for attempt in range(4):
        async with session.get(url, headers=headers, params={"ref": "main"},
                               timeout=aiohttp.ClientTimeout(total=30)) as response:
            if response.status == 404:
                current = None
            else:
                response.raise_for_status()
                current = await response.json()

        outgoing = value
        if path == "state.json" and current:
            try:
                remote_raw = base64.b64decode(current.get("content", "")).decode("utf-8")
                remote_state = json.loads(remote_raw) if remote_raw else {}
            except (ValueError, json.JSONDecodeError):
                remote_state = {}
            outgoing = merge_persisted_state(value, remote_state)

        encoded = base64.b64encode(
            json.dumps(outgoing, ensure_ascii=False, indent=2).encode("utf-8")
        ).decode("ascii")
        payload = {"message": message, "content": encoded, "branch": "main"}
        if current and current.get("sha"):
            payload["sha"] = current["sha"]
        async with session.put(url, headers=headers, json=payload,
                               timeout=aiohttp.ClientTimeout(total=30)) as response:
            if response.status in (409, 422):
                if attempt < 3:
                    await asyncio.sleep(1 + attempt)
                    continue
                raise RuntimeError(f"GitHub write conflict for {path}")
            response.raise_for_status()
            await response.json()
            return outgoing
    return None


def report_menu_keyboard(symbols=None):
    """NEXUS-style inline controls: each asset opens its saved details and chart on demand."""
    symbols = list(dict.fromkeys(str(s) for s in (symbols or []) if str(s).startswith("PF_")))
    rows = []
    for i in range(0, len(symbols), 2):
        rows.append([
            {"text": f"📈 ارز | {s.replace('PF_', '')}", "callback_data": f"asset|{s}"}
            for s in symbols[i:i+2]
        ])
    rows.append([
        {"text": "₿ آخرین وضعیت بیت‌کوین", "callback_data": "report|btc"},
        {"text": "🟡 آخرین وضعیت طلا XAUT", "callback_data": "report|xaut"},
    ])
    rows.append([
        {"text": "🏆 ده ارز برتر", "callback_data": "report|top10"},
        {"text": "🧪 گزارش فیلترهای اسکن", "callback_data": "report|filters"},
    ])
    rows.append([{"text": "🧺 ارزهای سبد (برتر + رزرو)", "callback_data": "report|basket"}])
    rows.append([{"text": "🗂 سیگنال‌های ذخیره‌شده", "callback_data": "report|signals"}])
    rows.append([{"text": "🧹 پاک کردن سیگنال‌های ذخیره‌شده", "callback_data": "report|clear"}])
    return {"inline_keyboard": rows}


def format_filter_report(snapshot):
    """Show the latest scan's independent filter counts for BUY and SELL."""
    diagnostics = snapshot.get("filter_diagnostics", {})
    lines = [
        "🧪 گزارش فیلترهای اسکن یک‌ساعته",
        f"آخرین چرخه: {snapshot.get('updated_at_tehran', 'نامشخص')} تهران",
        f"تعداد ارزهای دارای جهت LogReg: {sum(int(v.get('logreg_direction', 0)) for v in diagnostics.values() if isinstance(v, dict))}",
        "اعداد هر جهت مستقل هستند؛ هر مرحله تعداد عبور/رد/داده نامشخص را نشان می‌دهد.",
    ]
    for side, title in (("BUY", "🟢 BUY | شیب مثبت LogReg"), ("SELL", "🔴 SELL | شیب منفی LogReg")):
        x = diagnostics.get(side, {})
        lines.extend([
            "",
            f"{title}",
            f"ارزهای دارای این جهت: {x.get('logreg_direction', 0)}",
            f"RSI آخرین کندل همسو: {x.get('rsi_position_aligned', 0)} | مخالف: {x.get('rsi_position_opposed', 0)} | نامشخص: {x.get('rsi_position_unknown', 0)}",
            f"شرط دو موقعیت RSI در چهار کندل و وضعیت نهایی: قبول {x.get('rsi_cross_formed', 0)} | رد {x.get('rsi_cross_not_formed', 0)} | نامشخص {x.get('rsi_cross_unknown', 0)}",
            f"عبور از مرحله RSI: {x.get('rsi_passed', 0)}",
            f"مرحله دوم MACD (فقط روی قبول‌شده‌های RSI) — همسو: {x.get('macd_aligned', 0)} | مخالف: {x.get('macd_opposed', 0)} | نامشخص: {x.get('macd_unknown', 0)}",
            f"Technical Rating همسو: {x.get('technical_rating_aligned', 0)} | مخالف: {x.get('technical_rating_opposed', 0)} | نامشخص: {x.get('technical_rating_unknown', 0)}",
            f"عبور از تمام فیلترهای 1h: {x.get('all_oscillator_filters_pass', 0)}",
        ])
    if not diagnostics:
        lines.append("\n⚠️ هنوز گزارش تشخیصی معتبری در snapshot ذخیره نشده است.")
    return "\n".join(lines)


def technical_rating_dot(value):
    """Match NEXUS SMC: green bullish, red bearish, yellow neutral, white unavailable."""
    return {"BULLISH": "🟢", "BEARISH": "🔴", "NEUTRAL": "🟡"}.get(value, "⚪")


def format_candidate_report(snapshot, now=None):
    candidates = [
        item for item in snapshot.get("candidates", [])
        if isinstance(item, dict) and candidate_report_eligible(item)
    ]
    lines = [f"🏆 ده ارز برتر | آخرین به‌روزرسانی: {snapshot.get('updated_at_tehran', 'نامشخص')} تهران",
             f"تعداد واجد شرایط: {len(candidates)}",
             "راهنمای دایره‌ها: 🟢 صعودی | 🔴 نزولی | 🟡 خنثی | ⚪ داده ناموجود",
             format_btc_signal_context(snapshot.get("btc_context") or {}, now)]
    for n, x in enumerate(candidates, 1):
        side = "🟢 BUY" if x.get("side") == "BUY" else "🔴 SELL"
        fatigue = x.get("hourly_fatigue_score")
        fatigue_text = f"{fatigue}/100" if fatigue is not None else (
            f"نامشخص ({x.get('hourly_fatigue_reason') or 'علت ثبت نشده'})"
        )
        ratings = x.get("technical_ratings_all") or {}
        rating_text = " | ".join(
            f"{tf} {technical_rating_dot(ratings.get(tf))}"
            for tf in ("5m", "15m", "30m", "1h", "4h", "1d")
        )
        lines.append(
            f"{n}. {side} {x.get('symbol', '?')} | امتیاز میانگین: {_display_number(x.get('average_score'), 1)}/100\n"
            f"خستگی 1h: {fatigue_text}\n"
            f"Technical Rating: {rating_text}\n"
            f"تریگر 15m: {trigger_mark(x.get('trigger_15m_pass', bool(x.get('trigger_15m'))))} | "
            f"تریگر 5m: {trigger_mark(x.get('trigger_5m_pass', bool(x.get('trigger_5m'))))}"
        )
    if not candidates:
        lines.append("در آخرین چرخه ارز واجد شرایطی پیدا نشد.")
    return "\n".join(lines)


def elapsed_duration(timestamp, now=None):
    if not timestamp: return 'نامشخص'
    try:
        event = pd.Timestamp(timestamp)
        event = event.tz_localize('UTC') if event.tzinfo is None else event.tz_convert('UTC')
        current = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz='UTC')
        current = current.tz_localize('UTC') if current.tzinfo is None else current.tz_convert('UTC')
        seconds = max(0, int((current - event).total_seconds()))
    except (TypeError, ValueError, OverflowError): return 'نامشخص'
    hours, remainder = divmod(seconds, 3600)
    minutes = remainder // 60
    return f'{hours} ساعت و {minutes} دقیقه' if hours else f'{minutes} دقیقه'

def latest_rsi_cross_index(d):
    """Return the positional index of the latest adjacent, valid RSI/Signal cross."""
    if d is None or len(d) < 2 or not {'rsi', 'rsi_sig'}.issubset(d.columns):
        return None
    diff = (
        pd.to_numeric(d['rsi'], errors='coerce')
        - pd.to_numeric(d['rsi_sig'], errors='coerce')
    ).to_numpy(dtype=float)
    for i in range(len(diff) - 1, 0, -1):
        previous, current = diff[i - 1], diff[i]
        if not (np.isfinite(previous) and np.isfinite(current)):
            continue
        if previous == 0 or current == 0:
            continue
        if (previous < 0 < current) or (previous > 0 > current):
            return i
    return None


def latest_rsi_cross_time(d):
    index = latest_rsi_cross_index(d)
    return d.index[index].isoformat() if index is not None else None


def build_btc_signal_context(d, technical_rating=None):
    result = {
        'btc_rsi_direction': 'نامشخص',
        'btc_rsi_relation': 'نامشخص',
        'btc_rsi_value': None,
        'btc_rsi_signal': None,
        'btc_rsi_cross_time': None,
        'btc_rsi_cross_axis_position': 'نامشخص',
        'btc_rsi_cross_price': None,
        'btc_rsi_cross_lr_mid': None,
        'btc_lr_mid': None,
        'btc_lr_slope_pct': None,
        'btc_lr_slope_direction': 'نامشخص',
        'btc_last_close': None,
        'btc_last_close_lr_mid': None,
        'btc_last_close_axis_position': 'نامشخص',
        'btc_macd_value': None,
        'btc_macd_signal': None,
        'btc_macd_relation': 'نامشخص',
        'btc_macd_hist': None,
        'btc_macd_hist_slope': None,
        'btc_macd_zero_position': 'نامشخص',
        'btc_technical_ratings_all': (technical_rating or {}).get('ratings', {}) or {},
    }
    if d is None or d.empty:
        return result
    try:
        latest = d.iloc[-1]
        rsi, signal = float(latest['rsi']), float(latest['rsi_sig'])
        if np.isfinite(rsi) and np.isfinite(signal):
            result['btc_rsi_value'] = rsi
            result['btc_rsi_signal'] = signal
            result['btc_rsi_relation'] = (
                'RSI بالاتر از Signal' if rsi > signal
                else 'RSI پایین‌تر از Signal' if rsi < signal
                else 'RSI برابر Signal'
            )
            if rsi != signal:
                result['btc_rsi_direction'] = 'صعودی' if rsi > signal else 'نزولی'
    except (KeyError, TypeError, ValueError):
        pass
    try:
        mid, slope = float(latest['lr_mid']), float(latest['lr_slope_pct'])
        if np.isfinite(mid):
            result['btc_lr_mid'] = mid
        if np.isfinite(slope):
            result['btc_lr_slope_pct'] = slope
            result['btc_lr_slope_direction'] = (
                'مثبت و رو به بالا' if slope > 0
                else 'منفی و رو به پایین' if slope < 0
                else 'تقریباً افقی'
            )
    except (KeyError, TypeError, ValueError):
        pass
    # Latest closed 1h candle position versus the current LogReg midline.
    try:
        last_close, last_mid = float(latest['close']), float(latest['lr_mid'])
        if np.isfinite(last_close) and np.isfinite(last_mid):
            result['btc_last_close'] = last_close
            result['btc_last_close_lr_mid'] = last_mid
            result['btc_last_close_axis_position'] = (
                'بالاتر از خط میانی' if last_close > last_mid
                else 'پایین‌تر از خط میانی' if last_close < last_mid
                else 'روی خط میانی'
            )
    except (KeyError, TypeError, ValueError):
        pass
    try:
        macd_value, macd_signal = float(latest['macd']), float(latest['macd_sig'])
        hist = float(latest['macd_hist'])
        previous_hist = float(d['macd_hist'].iloc[-2]) if len(d) >= 2 else float('nan')
        if all(np.isfinite(v) for v in (macd_value, macd_signal, hist)):
            result.update({
                'btc_macd_value': macd_value,
                'btc_macd_signal': macd_signal,
                'btc_macd_relation': (
                    'MACD بالاتر از Signal' if macd_value > macd_signal
                    else 'MACD پایین‌تر از Signal' if macd_value < macd_signal
                    else 'MACD برابر Signal'
                ),
                'btc_macd_hist': hist,
                'btc_macd_zero_position': (
                    'مثبت' if hist > 0 else 'منفی' if hist < 0 else 'صفر'
                ),
            })
            if np.isfinite(previous_hist):
                result['btc_macd_hist_slope'] = hist - previous_hist
    except (KeyError, TypeError, ValueError):
        pass
    cross_index = latest_rsi_cross_index(d)
    if cross_index is not None:
        result['btc_rsi_cross_time'] = d.index[cross_index].isoformat()
        try:
            cross = d.iloc[cross_index]
            price, mid = float(cross['close']), float(cross['lr_mid'])
            if np.isfinite(price) and np.isfinite(mid):
                result['btc_rsi_cross_price'] = price
                result['btc_rsi_cross_lr_mid'] = mid
                result['btc_rsi_cross_axis_position'] = (
                    'بالای محور میانی' if price > mid
                    else 'زیر محور میانی' if price < mid
                    else 'روی محور میانی'
                )
        except (KeyError, TypeError, ValueError):
            pass
    return result


def format_btc_signal_context(btc, now=None):
    btc = btc or {}
    slope = btc.get('btc_lr_slope_pct')
    slope_text = (
        f"{float(slope):+.5f}% ({btc.get('btc_lr_slope_direction', 'نامشخص')})"
        if isinstance(slope, (int, float)) and np.isfinite(float(slope))
        else "ناموجود"
    )
    cross_position = btc.get('btc_rsi_cross_axis_position', 'نامشخص')
    cross_price = _display_number(btc.get('btc_rsi_cross_price'), 8)
    cross_mid = _display_number(btc.get('btc_rsi_cross_lr_mid'), 8)
    return (
        "━━ وضعیت بیت‌کوین | 1h ━━\n"
        f"آخرین تقاطع RSI: {elapsed_duration(btc.get('btc_rsi_cross_time'), now)} قبل"
        f" | محل تقاطع: {cross_position} (قیمت {cross_price} / محور {cross_mid})\n"
        f"وضعیت فعلی دو خط RSI: RSI {_display_number(btc.get('btc_rsi_value'), 2)} در برابر Signal {_display_number(btc.get('btc_rsi_signal'), 2)}؛ {btc.get('btc_rsi_relation', btc.get('btc_rsi_direction', 'نامشخص'))}\n"
        f"موقعیت آخرین کندل بسته‌شده 1h: قیمت {_display_number(btc.get('btc_last_close'), 8)} در برابر خط میانی LogReg {_display_number(btc.get('btc_last_close_lr_mid'), 8)}؛ {btc.get('btc_last_close_axis_position', 'نامشخص')}\n"
        f"شیب محور میانی LogReg: {slope_text}\n"
        f"━━ MACD بیت‌کوین | 1h ━━\n"
        f"MACD: {_display_number(btc.get('btc_macd_value'), 8)} | Signal: {_display_number(btc.get('btc_macd_signal'), 8)}؛ {btc.get('btc_macd_relation', 'نامشخص')}\n"
        f"هیستوگرام: {_display_number(btc.get('btc_macd_hist'), 8)} ({btc.get('btc_macd_zero_position', 'نامشخص')})"
        + (
            f" | تغییر نسبت به کندل قبل: {float(btc['btc_macd_hist_slope']):+.8g}"
            if isinstance(btc.get('btc_macd_hist_slope'), (int, float))
            and np.isfinite(float(btc['btc_macd_hist_slope'])) else ""
        )
    )

async def send_btc_status(session, state=None):
    """Send a fresh BTC 1h context report followed by the standard BTC chart."""
    btc_frame = await candles(session, "PF_XBTUSD", "1h", LOOKBACK + 35)
    btc_closed = closed_candles(btc_frame, 3600)
    btc_data = (
        indicators(btc_closed)
        if btc_closed is not None and len(btc_closed) >= LOOKBACK else None
    )
    try:
        btc_ratings = await fetch_local_technical_ratings(session, ["PF_XBTUSD"], candles, closed_candles, asyncio.Semaphore(6))
    except Exception as exc:
        logging.warning("BTC Technical Rating unavailable for manual status: %s", exc)
        btc_ratings = {}
    context = build_btc_signal_context(
        btc_data, btc_ratings.get("PF_XBTUSD", {})
    )
    message = (
        "₿ آخرین وضعیت بیت‌کوین | PF_XBTUSD\n"
        + format_btc_signal_context(context)
        + "\nTechnical Rating بیت‌کوین (5m، 15m، 30m، 1h، 4h، 1d): "
        + " ".join(
            technical_rating_dot((context.get("btc_technical_ratings_all") or {}).get(tf))
            for tf in ("5m", "15m", "30m", "1h", "4h", "1d")
        )
    )
    delivered = await telegram(
        session, message,
        report_menu_keyboard([
            item.get("symbol") for item in load_candidates().get("candidates", [])
            if item.get("symbol")
        ]),
    )
    if not delivered:
        raise RuntimeError("ارسال گزارش وضعیت بیت‌کوین در تلگرام ناموفق بود.")
    await send_chart(session, "PF_XBTUSD", state)
    return context


def format_signal_message(entry, btc_context=None, now=None):
    btc = btc_context or {}
    side = entry.get('side')
    side_label = 'BUY' if side == 'BUY' else 'SELL'
    ratings = entry.get('technical_ratings_all') or {}
    rating_text = ' '.join(technical_rating_dot(ratings.get(tf)) for tf in ('5m', '15m', '30m', '1h', '4h', '1d'))
    btc_ratings = btc.get('btc_technical_ratings_all') or {}
    btc_rating_text = ' '.join(technical_rating_dot(btc_ratings.get(tf)) for tf in ('5m', '15m', '30m', '1h', '4h', '1d'))
    zone_text = (f"{float(entry['zone_low']):.8g} تا {float(entry['zone_high']):.8g}"
                 if entry.get('zone_low') is not None and entry.get('zone_high') is not None else 'باکس حمایت/مقاومت در دسترس نیست')
    return (
        f'📣 سیگنال خودکار\n'
        f'{rating_text} | {entry.get("symbol", "?")} | ستاپ {side_label}\n'
        f'قیمت ورود: {float(entry["price"]):.8g}\n'
        f'حد ضرر: {float(entry["stop_loss"]):.8g}\n'
        f'فاصله استاپ: {float(entry["stop_distance_pct"]):.3f}%\n'
        f'اهرم محاسباتی: {float(entry["leverage"]):.2f}x (زیان مارجین در استاپ ≈ 30%)\n'
        f'حد سود تخمینی 24h: {float(entry["tp_24h"]):.8g}\n'
        f'نسبت سود به زیان: 1:{float(entry["risk_reward"]):.2f}\n'
        f'شیب علامت‌دار محور میانی LogReg یک‌ساعته: {float(entry["logreg_slope_pct"]):+.5f}%\n'
        f'باکس حمایت/مقاومت ۱۰ کندل 1h: {zone_text}\n'
        f'محور میانی LogReg: {float(entry["lr_mid"]):.8g}\n'
        f'موقعیت RSI 1h: RSI {float(entry["rsi_value"]):.2f} در برابر Signal {float(entry["rsi_signal"]):.2f}؛ {rsi_position_description(entry)}\n'
        f'تقاطع RSI 1h: قیمت کندل تقاطع {float(entry["rsi_cross_price"]):.8g} | محور همان کندل {float(entry["rsi_cross_lr_mid"]):.8g} | {entry["rsi_cross_axis_position"]}\n'
        f'تقاطع MACD 1h: {elapsed_duration(entry.get("macd_cross"), now)} قبل؛ محل تقاطع {entry.get("macd_cross_zero_position", "نامشخص")} (MACD { _display_number(entry.get("macd_cross_value"), 6)} / Signal {_display_number(entry.get("macd_cross_signal"), 6)})\n'
        f'موقعیت MACD 1h: شیب هیستوگرام {float(entry.get("macd_hist_slope", float("nan"))):+.6g}؛ {macd_position_description(entry)}\n'
        f'خستگی جهت‌دار 1h: {entry.get("hourly_fatigue_score", "ناموجود")}/100 | وضعیت: {entry.get("hourly_fatigue_status", "نامشخص")} | گروه شواهد: {entry.get("hourly_fatigue_evidence_groups", "ناموجود")}\n'
        f'زمان تهران: {tehran_now()}\n'
        'اهرم نظری است؛ کارمزد، فاندینگ، لغزش و سقف اهرم صرافی لحاظ نشده است.\n'
        f'مدت گذشته از تریگر 15m: {elapsed_duration(entry.get("trigger_15m"), now)}\n'
        f'مدت گذشته از تریگر 5m: {elapsed_duration(entry.get("trigger_5m"), now)}\n'
        f'مدت گذشته از تقاطع RSI یک‌ساعته ارز: {elapsed_duration(entry.get("rsi_cross"), now)}\n'
        f'{format_btc_signal_context(btc, now)}\nشش دایره Technical Rating بیت‌کوین (5m، 15m، 30m، 1h، 4h، 1d): {btc_rating_text}'
    )

def signal_already_sent(state, symbol, key, side=None, setup_time=None):
    """Deduplicate by the original RSI-cross setup, not the changing scan candle."""
    if state.get(symbol) == key or key in state.get("sent_signal_keys", []):
        return True
    if setup_time and side:
        stable_key = f"{symbol}:{side}:{setup_time}"
        if stable_key in state.get("sent_setup_keys", []):
            return True
        if any(
            isinstance(item, dict)
            and item.get("symbol") == symbol
            and item.get("side") == side
            and (item.get("setup_time") or item.get("rsi_cross")) == setup_time
            for item in state.get("saved_signals", [])
        ):
            return True
    return any(
        isinstance(item, dict) and item.get("signal_key") == key
        for item in state.get("saved_signals", [])
    )


def archive_signal(state, entry, key, btc_context=None):
    """Store an immutable copy of the exact trade plan and BTC context delivered."""
    history = state.setdefault("saved_signals", [])
    setup_time = entry.get("setup_time") or entry.get("rsi_cross")
    stable_key = (
        f"{entry.get('symbol')}:{entry.get('side')}:{setup_time}"
        if entry.get("symbol") and entry.get("side") and setup_time else None
    )
    if any(x.get("signal_key") == key for x in history):
        return False
    if stable_key and stable_key in state.setdefault("sent_setup_keys", []):
        return False
    saved = dict(entry)
    saved["btc_context"] = dict(btc_context or {})
    saved["created_at_tehran"] = tehran_now()
    saved["created_at_utc"] = datetime.now(timezone.utc).isoformat()
    saved["signal_key"] = key
    history.append(saved)
    keys = state.setdefault("sent_signal_keys", [])
    if key not in keys:
        keys.append(key)
    if stable_key:
        stable_keys = state.setdefault("sent_setup_keys", [])
        if stable_key not in stable_keys:
            stable_keys.append(stable_key)
    return True


def _saved_checkpoint_price(signal, hours):
    """Read an archived price checkpoint without deriving or fabricating missing data."""
    checks = signal.get("price_checks") or signal.get("checkpoints") or {}
    if isinstance(checks, dict):
        for key in (f"{hours}h", str(hours), f"{hours}_hour"):
            value = checks.get(key)
            if isinstance(value, dict):
                value = value.get("price")
            if value is not None:
                return value
    for key in (
        f"price_{hours}h", f"price_after_{hours}h",
        f"price_at_{hours}h", f"price_{hours}_hours",
    ):
        if signal.get(key) is not None:
            return signal[key]
    return None


def _saved_first_touch(signal):
    value = (
        signal.get("first_touch")
        or signal.get("first_touch_result")
        or signal.get("first_hit")
        or signal.get("first_result")
    )
    if isinstance(value, dict):
        value = value.get("type") or value.get("result") or value.get("status")
    normalized = str(value or "").strip().upper()
    if normalized in ("SL", "STOP", "STOP_LOSS", "STOPLOSS", "LOSS") or "🟥 SL" in normalized or normalized.startswith("SL "):
        return "🟥 SL (حد ضرر زودتر لمس شد)"
    if normalized in ("TP", "TAKE_PROFIT", "TAKEPROFIT", "PROFIT", "TARGET") or "🟩 TP" in normalized or normalized.startswith("TP "):
        return "🟩 TP (حد سود زودتر لمس شد)"
    return "⏳ هنوز هیچ‌کدام لمس نشده"


def _saved_signal_marker(signal):
    direction = "🟢🟢" if signal.get("side") == "BUY" else "🔴🔴"
    if any(signal.get(key) is True for key in (
        "daily_top10", "is_daily_top10", "daily_top10_member",
    )):
        direction += "🟣"
    return direction


def format_saved_signal(x, n=None, btc_fallback=None):
    """NEXUS-style compact archived-signal line; keep missing checkpoints as dashes."""
    checkpoints = []
    for hours, label in ((1, "۱ساعت"), (6, "۶ساعت"), (12, "۱۲ساعت"), (24, "۲۴ساعت")):
        value = _saved_checkpoint_price(x, hours)
        price = "—" if value is None else _display_number(value, 8).rstrip("0").rstrip(".")
        checkpoints.append(f"{label}: {price}")
    return (
        f"{_saved_signal_marker(x)} {x.get('symbol', '?')} | "
        f"صدور: {_display_number(x.get('price'), 8).rstrip('0').rstrip('.')} | "
        f"SL: {_display_number(x.get('stop_loss'), 8).rstrip('0').rstrip('.')} | "
        f"TP: {_display_number(x.get('tp_24h'), 10).rstrip('0').rstrip('.')} | "
        + " | ".join(checkpoints)
        + f" | اولین برخورد: {_saved_first_touch(x)}"
    )


def format_latest_saved_signal(signal):
    return (
        f"آخرین سیگنال ذخیره‌شده:\n"
        f"{_saved_signal_marker(signal)} {signal.get('symbol', '?')} | "
        f"SL: {_display_number(signal.get('stop_loss'), 8).rstrip('0').rstrip('.')} | "
        f"TP: {_display_number(signal.get('tp_24h'), 10).rstrip('0').rstrip('.')} | "
        f"نتیجه اولین برخورد: "
        f"{'🟩 TP' if '🟩 TP' in _saved_first_touch(signal) else '🟥 SL' if '🟥 SL' in _saved_first_touch(signal) else '⏳ باز'}"
    )


async def send_saved_signals(session, state):
    saved = state.get("saved_signals", [])
    snapshot = load_candidates()
    current = snapshot.get("candidates", [])
    current_symbols = [x.get("symbol") for x in current if x.get("symbol")]
    if not saved:
        delivered = await telegram(
            session, "🗂 هنوز سیگنالی ذخیره نشده است.",
            report_menu_keyboard(current_symbols),
        )
        if not delivered:
            raise RuntimeError("Saved-signal empty report was not delivered")
        return
    for start in range(0, len(saved), 12):
        batch = saved[start:start+12]
        batch_symbols = [
            item.get("symbol") for item in batch
            if isinstance(item, dict) and item.get("symbol")
        ]
        keyboard = report_menu_keyboard(list(dict.fromkeys(current_symbols + batch_symbols)))
        lines = [format_saved_signal(item) for item in batch]
        if start + len(batch) >= len(saved):
            lines.extend(["", format_latest_saved_signal(saved[-1])])
        delivered = await telegram(
            session, "\n".join(lines), keyboard,
        )
        if not delivered:
            raise RuntimeError(f"Saved-signal report batch {start//12 + 1} was not delivered")


def format_candidate_detail(candidate, snapshot):
    side = "🟢 BUY" if candidate.get("side") == "BUY" else "🔴 SELL"
    low, high = candidate.get("zone_low"), candidate.get("zone_high")
    zone = f"{float(low):.8g} تا {float(high):.8g}" if low is not None and high is not None else "باکس حمایت/مقاومت در دسترس نیست"
    live_price = f"{float(candidate['last_price']):.8g}" if candidate.get("last_price") is not None else "در دسترس نیست"
    ratings = candidate.get("technical_ratings_all") or {}
    rating_text = " ".join(
        f"{tf} {technical_rating_dot(ratings.get(tf))}"
        for tf in ("5m", "15m", "30m", "1h", "4h", "1d")
    )
    return (
        f"📊 جزئیات {candidate.get('symbol', '?')} | {side}\n"
        f"Technical Rating: {rating_text}\n"
        f"رتبه در فهرست: {candidate.get('rank', '?')} از {snapshot.get('count', len(snapshot.get('candidates', [])))}\n"
        f"امتیاز میانگین رتبه‌بندی: {float(candidate.get('average_score', 0)):.1f}/100\n"
        f"امتیاز نزدیکی به {'کف' if candidate.get('side') == 'BUY' else 'سقف'} ۲۴ساعت: {float(candidate.get('proximity_score', 0)):.1f}/100 | فاصله: {float(candidate.get('distance_from_24h_extreme_pct', candidate.get('distance_from_day_low_pct', 0))):.3f}%\n"
        f"امتیاز شیب LogReg: {float(candidate.get('slope_score', 0)):.1f}/100 | قدرت شیب جهت‌دار: {float(candidate.get('rank_score', 0)):.5f}% (شیب علامت‌دار: {float(candidate.get('logreg_slope_pct', 0)):.5f}%)\n"
        f"کف/سقف قیمت ۲۴ساعت: {float(candidate.get('day_low_24h', 0)):.8g} / {float(candidate.get('day_high_24h', 0)):.8g}\n"
        f"قیمت آخرین کندل بسته‌شده: {float(candidate.get('price', 0)):.8g}\n"
        f"قیمت زنده بازار: {live_price}\n"
        f"محور میانی LogReg: {float(candidate.get('lr_mid', 0)):.8g}\n"
        f"موقعیت RSI 1h: RSI {_display_number(candidate.get('rsi_value'), 2)} در برابر Signal {_display_number(candidate.get('rsi_signal'), 2)}؛ {rsi_position_description(candidate)}\n"
        f"تقاطع RSI: {candidate.get('rsi_cross', '?')} | قیمت تقاطع: {_display_number(candidate.get('rsi_cross_price'), 8)} | محور میانی همان لحظه: {_display_number(candidate.get('rsi_cross_lr_mid'), 8)} ({candidate.get('rsi_cross_axis_position', 'نامشخص')})\n"
        f"RSI/Signal لحظه تقاطع: {_display_number(candidate.get('rsi_cross_rsi'), 2)} / {_display_number(candidate.get('rsi_cross_signal'), 2)}\n"
        f"تقاطع MACD 1h: {elapsed_duration(candidate.get('macd_cross'))} قبل؛ محل تقاطع {candidate.get('macd_cross_zero_position', 'نامشخص')} (MACD {_display_number(candidate.get('macd_cross_value'), 6)} / Signal {_display_number(candidate.get('macd_cross_signal'), 6)})\n"
        f"موقعیت MACD 1h: شیب هیستوگرام {_display_number(candidate.get('macd_hist_slope'), 6)}؛ {macd_position_description(candidate)}\n"
        f"باکس حمایت/مقاومت ۱۰ کندل 1h: {zone}\n"
        f"نمایش باکس تا: {candidate.get('zone_valid_until', 'نامشخص')} | اعتبار ورود تا: {candidate.get('signal_valid_until', 'نامشخص')}\n"
        f"{format_btc_signal_context(snapshot.get('btc_context') or {})}\n"
        f"آخرین ذخیره فهرست: {snapshot.get('updated_at_tehran', 'نامشخص')} تهران"
    )


async def handle_asset_callback(session, state, symbol):
    """NEXUS-style lazy detail action: read the saved top-10 row, then send its chart."""
    if not symbol.startswith("PF_") or len(symbol) > 32:
        await telegram(session, "⚠️ شناسه ارز معتبر نیست.")
        return
    snapshot = load_candidates()
    candidates = snapshot.get("candidates", [])
    candidate = next((item for item in candidates
                      if item.get("symbol") == symbol and candidate_report_eligible(item)), None)
    if candidate is not None:
        await telegram(session, format_candidate_detail(candidate, snapshot), report_menu_keyboard([symbol]))
    else:
        archived = next((
            item for item in state.get("saved_signals", [])
            if isinstance(item, dict) and item.get("symbol") == symbol
        ), None)
        if archived is None:
            await telegram(session, f"ℹ️ {symbol} از فهرست فعلی خارج شده است؛ تصویر بر اساس داده‌های جاری بازار ارسال می‌شود.")
        else:
            await telegram(session, format_saved_signal(archived, 1, snapshot.get("btc_context") or {}), report_menu_keyboard([symbol]))
    try:
        await send_chart(session, symbol, state)
    except Exception as exc:
        await telegram(session, f"⚠️ ساخت تصویر {symbol} ناموفق بود: {type(exc).__name__}: {str(exc)[:250]}")


async def handle_report_callback(session, state, action):
    if action == "basket":
        snap = load_candidates()
        basket = build_signal_basket(snap.get("candidates", []), snap.get("reserve_candidates", []))
        symbols = [x.get("symbol") for x in basket]
        await telegram(session, format_basket_report(snap), report_menu_keyboard(symbols))
    elif action == "top10":
        snap = load_candidates()
        symbols = [x.get("symbol") for x in snap.get("candidates", []) if x.get("symbol")]
        await telegram(session, format_candidate_report(snap), report_menu_keyboard(symbols))
    elif action == "filters":
        snap = load_candidates()
        symbols = [x.get("symbol") for x in snap.get("candidates", []) if x.get("symbol")]
        await telegram(session, format_filter_report(snap), report_menu_keyboard(symbols))
    elif action == "signals":
        await send_saved_signals(session, state)
    elif action == "clear":
        keyboard = {"inline_keyboard": [
            [{"text": "بله، پاک شود", "callback_data": "report|clear_yes"},
             {"text": "انصراف", "callback_data": "report|clear_no"}],
            [{"text": "🏆 ده ارز برتر", "callback_data": "report|top10"},
             {"text": "🗂 سیگنال‌های ذخیره‌شده", "callback_data": "report|signals"}],
            [{"text": "🧹 پاک کردن سیگنال‌های ذخیره‌شده", "callback_data": "report|clear"}],
        ]}
        await telegram(session, "⚠️ آیا تمام سوابق سیگنال‌های ذخیره‌شده پاک شوند؟ فهرست ده ارز و ستاپ‌های فعال حفظ می‌شوند.", keyboard)
    elif action == "clear_yes":
        removed = len(state.get("saved_signals", []))
        state["saved_signals"] = []
        await telegram(session, f"✅ سوابق {removed} سیگنال پاک شد. فهرست ده ارز و ستاپ‌های فعال حفظ شدند.", report_menu_keyboard())
    elif action == "clear_no":
        await telegram(session, "عملیات پاک کردن لغو شد.", report_menu_keyboard())


async def scan_hourly_symbol(session, sem, symbol, state, market_prices=None, technical_ratings=None):
    async with sem:
        try:
            frame = await candles(session, symbol, "1h", LOOKBACK + 35)
            if frame is None:
                return None
            closed = closed_candles(frame, 3600)
            if closed is None or len(closed) < LOOKBACK:
                return None
            d = indicators(closed)
            if d.empty or not np.isfinite(pd.to_numeric(pd.Series([d.lr_slope_pct.iloc[-1]]), errors="coerce").iloc[0]):
                return None
            rating = (technical_ratings or {}).get(symbol, {})
            state.setdefault("filter_diagnostics", {})[symbol] = hourly_filter_diagnostic(d, rating)
            # Keep the 1h close for signal math; use the live ticker only for zone eligibility.
            current_price = (
                (market_prices or {}).get(symbol)
                if market_prices is not None else float(closed.close.iloc[-1])
            )
            current_slope = float(d.lr_slope_pct.iloc[-1])
            # One-time migration of older SMC/pivot boxes to the fixed 10x1h candle box.
            prior = state.setdefault("active_setups", {}).get(symbol)
            if prior and not str(prior.get("zone_source", "")).startswith("last_10x1h_"):
                refreshed_zone = build_price_zone(closed, prior.get("side"), float(d.lr_mid.iloc[-1]))
                if refreshed_zone:
                    prior.update(refreshed_zone)
                    prior["box_created_at"] = refreshed_zone["zone_created_at"]
            detected = detect_hourly(closed, d)
            setup = update_active_setups(
                state, detected, symbol, current_price, current_slope,
                require_rsi=False, require_macd=False,
            )
            if not setup or not setup.get("eligible"):
                return None
            # Keep the RSI-cross setup for three hours even before a box touch.
            # Afterwards require a live box touch and both directional triggers
            # on closed 15m/5m candles before it can remain in the ranked universe.
            cross_age = setup_timestamp_age_hours(setup.get("setup_time"))
            if cross_age >= 3.0:
                if not setup.get("in_zone"):
                    return None
                # On the later return to the fixed 1h box, re-check the same
                # two-closed-bar histogram-tip slope and current RSI line order.
                # This is separate from, and does not alter, the 15m/5m triggers.
                if not hourly_box_reentry_matches_side(setup, d):
                    return None
                try:
                    frame15 = await candles(session, symbol, "15m", 100)
                    trigger_now = pd.Timestamp.now(tz="UTC")
                    if not trigger_15m(frame15, setup.get("side"), rsi_cross_time=setup.get("rsi_cross")):
                        return None
                    frame5 = await candles(session, symbol, "5m", 100)
                    frame5 = closed_candles(frame5, 5 * 60, pd.Timestamp.now(tz="UTC"))
                    if not trigger_5m(frame5, setup.get("side")):
                        return None
                except Exception as exc:
                    logging.warning("%s retained setup box-trigger check failed: %s", symbol, exc)
                    return None
            # Technical Rating is report-only: retain its value and diagnostic
            # classification, but never use it to include/exclude a candidate.
            rating_1h = rating.get("ratings", {}).get("1h")
            setup["technical_rating_1h"] = rating_1h
            setup["technical_ratings_all"] = dict(rating.get("ratings", {}))
            setup["technical_rating_source"] = rating.get("source", "Kraken OHLCV local 26-vote")
            setup["technical_rating_status"] = rating.get("status", "unavailable")
            # Backfill cross-candle values for setups created before those report
            # fields existed; recover only from the exact stored closed-candle timestamp.
            if setup.get("rsi_cross") and not setup.get("rsi_cross_price"):
                setup.update(cross_snapshot_from_indicators(
                    d, setup.get("side"), setup.get("rsi_cross")
                ))
            # Refresh live oscillator values for display only. The original
            # qualifying RSI cross and MACD histogram-tip evidence remain immutable;
            # a later oscillator wiggle must not erase the stored support/resistance box.
            live_rsi = indicator_line_snapshot(d)
            for field in ("rsi_value", "rsi_signal", "macd_value", "macd_signal"):
                if live_rsi.get(field) is not None:
                    setup[field] = live_rsi[field]
            # Compare BUYs with the 24h low and SELLs with the 24h high,
            # using the last 24 CLOSED 1h candles and the live market price.
            day_window = closed.iloc[-24:]
            day_low = float(day_window.low.astype(float).min())
            day_high = float(day_window.high.astype(float).max())
            if (current_price is None or not np.isfinite(float(current_price))
                    or float(current_price) <= 0 or day_low <= 0 or day_high <= 0):
                return None
            side = setup.get("side")
            # Report the exact NEXUS SMC 1H fatigue score for this candidate.
            # It is informational in top-10; the signal stage rechecks and blocks it.
            fatigue_report = evaluate_hourly_fatigue(
                closed.reset_index().to_dict("records"),
                "bullish" if side == "BUY" else "bearish",
            )
            setup["hourly_fatigue_score"] = fatigue_report.get("score")
            setup["hourly_fatigue_status"] = fatigue_report.get("status", "unknown")
            if not hourly_fatigue_allows_candidate(fatigue_report):
                logging.info("%s %s candidate rejected: 1h fatigue status=%s",
                             symbol, side, fatigue_report.get("status", "unknown"))
                return None
            setup["hourly_fatigue_reason"] = fatigue_report.get("reason")
            setup["hourly_fatigue_evidence_groups"] = fatigue_report.get("evidence_group_count")
            if fatigue_report.get("status") == "unknown":
                logging.warning("%s %s 1h fatigue unknown: %s (closed_candles=%d)",
                                symbol, side, fatigue_report.get("reason"), len(closed))
            # Convert signed LogReg slope into directional strength: positive BUY
            # slope, or increasingly negative SELL slope, earns a higher score.
            directional_slope = current_slope if side == "BUY" else -current_slope
            if not np.isfinite(directional_slope) or directional_slope <= 0:
                return None
            # Set the live signed LogReg slope before the final eligibility gate:
            # the fixed RSI-cross evidence is checked against this current slope.
            setup["logreg_slope_pct"] = float(current_slope)
            # Ranking uses immutable discovery RSI/MACD evidence plus the
            # still-aligned live LogReg slope; later oscillator wiggles do not erase the box.
            if not candidate_report_eligible(setup):
                return None
            setup["rank_score"] = float(directional_slope)
            reference_24h = day_low if side == "BUY" else day_high
            distance_from_extreme_pct = (
                max(0.0, (float(current_price) - day_low) / day_low * 100.0)
                if side == "BUY"
                else max(0.0, (day_high - float(current_price)) / day_high * 100.0)
            )
            setup["day_low_24h"] = day_low
            setup["day_high_24h"] = day_high
            setup["reference_24h_price"] = reference_24h
            setup["distance_from_24h_extreme_pct"] = distance_from_extreme_pct
            # Keep the legacy field populated for older report consumers.
            setup["distance_from_day_low_pct"] = distance_from_extreme_pct
            return {**setup, "symbol": symbol}
        except Exception as exc:
            logging.warning("1h %s: %s", symbol, exc)
            return None


def calculate_trade_plan(side, entry, hourly_last10, lr_mid, lr_slope_log):
    """Build a stop/target/leverage plan; 30% is margin loss at stop, before costs."""
    if not hourly_last10 or entry <= 0:
        return None
    stop = min(float(x["low"]) for x in hourly_last10) if side == "BUY" else max(float(x["high"]) for x in hourly_last10)
    risk = entry - stop if side == "BUY" else stop - entry
    if risk <= 0:
        return None
    tp = float(lr_mid) * float(np.exp(float(lr_slope_log) * 24))
    if (side == "BUY" and tp <= entry) or (side == "SELL" and tp >= entry):
        return None
    risk_fraction = risk / entry
    reward = tp - entry if side == "BUY" else entry - tp
    return {
        "stop_loss": stop, "tp_24h": tp, "leverage": 0.30 / risk_fraction,
        "stop_distance_pct": risk_fraction * 100.0,
        "risk_reward": reward / risk,
        "stop_reference": "lowest_10x1h" if side == "BUY" else "highest_10x1h",
    }


async def check_entry(session, sem, candidate, market_prices=None):
    symbol, side = candidate["symbol"], candidate["side"]
    async with sem:
        try:
            frame1, frame15 = await asyncio.gather(
                candles(session, symbol, "1h", LOOKBACK + 35),
                candles(session, symbol, "15m", 100),
            )
            now = pd.Timestamp.now(tz="UTC")
            frame1 = closed_candles(frame1, 60 * 60, now)
            if frame1 is None or len(frame1) < 10:
                return None
            # Preserve the actual latest CLOSED candle. Dropping NaN rows here
            # would silently backfill RSI/MACD confirmation from an older candle.
            latest_lr = indicators(frame1)
            if latest_lr.empty:
                return None
            latest_row = latest_lr.iloc[-1]
            required_latest = ("lr_mid", "lr_slope_pct", "rsi_sig", "macd_sig")
            if any(
                col not in latest_row or not np.isfinite(float(latest_row[col]))
                for col in required_latest
            ):
                return None
            # NEXUS SMC directional fatigue guard: closed 1h candles only.
            # Unknown fatigue data fails closed so no unchecked signal is emitted.
            fatigue = evaluate_hourly_fatigue(
                frame1.reset_index().to_dict("records"),
                "bullish" if side == "BUY" else "bearish",
            )
            if not hourly_fatigue_allows_candidate(fatigue):
                logging.info("%s %s entry rejected: 1h fatigue status=%s (%s)",
                             symbol, side, fatigue.get("status", "unknown"), fatigue.get("reason"))
                return None
            # Recheck the original 1h RSI crossover candle against its own LogReg
            # midline. BUY must have crossed below it; SELL must have crossed above it.
            if not rsi_cross_axis_matches_side(candidate):
                logging.info(
                    "%s %s entry rejected: 1h RSI crossover candle is missing or on the wrong LogReg side",
                    symbol, side,
                )
                return None
            # Recheck the signed 1h LogReg slope at signal time. The stored
            # RSI-cross/MACD discovery event remains valid while its fixed box lives;
            # a later oscillator-line recross does not erase a return-to-box setup.
            signal_indicators = indicator_line_snapshot(latest_lr)
            latest_slope = float(latest_lr.lr_slope_pct.iloc[-1])
            if not np.isfinite(latest_slope) or (
                latest_slope <= 0 if side == "BUY" else latest_slope >= 0
            ):
                logging.info("%s %s entry rejected: 1h LogReg slope no longer aligned", symbol, side)
                return None
            t15 = trigger_15m(frame15, side, rsi_cross_time=candidate.get("rsi_cross"))
            if not t15:
                return None
            frame5 = await candles(session, symbol, "5m", 100)
            frame5 = closed_candles(frame5, 5 * 60, pd.Timestamp.now(tz="UTC"))
            t5 = trigger_5m(frame5, side)
            if not t5:
                return None
            # Entry and zone eligibility use the fresh live Kraken ticker snapshot,
            # never the last completed 10m candle close.
            live_entry = (market_prices or {}).get(symbol)
            if live_entry is None or not np.isfinite(float(live_entry)) or float(live_entry) <= 0:
                logging.info("%s %s entry rejected: live market price unavailable", symbol, side)
                return None
            entry = float(live_entry)
            # The live price must have touched the stored 10x1h support/resistance box;
            # both touch and entry trigger must occur within 24h of box creation.
            if not entry_zone_allowed(candidate, entry, now):
                return None
            signal_lr_mid = float(latest_lr.lr_mid.iloc[-1])
            signal_slope_log = float(np.log1p(float(latest_lr.lr_slope_pct.iloc[-1]) / 100.0))
            last10 = frame1.iloc[-10:].to_dict("records")
            # Project the next 24h from the regression state at signal time, not the old discovery candle.
            plan = calculate_trade_plan(side, entry, last10, signal_lr_mid, signal_slope_log)
            if plan.get("stop_status") != "معتبر":
                logging.info("%s: signal continues with invalid stop metadata", symbol)
            if plan.get("tp_status") != "معتبر":
                logging.info("%s: signal continues with invalid 24h LogReg target metadata", symbol)
            if plan.get("leverage") is None:
                logging.info("%s: signal continues without a calculable leverage", symbol)
            return {
                "symbol": symbol, "side": side, "hour_candle": candidate["hour_candle"],
                "rank_score": candidate["rank_score"], "logreg_slope_pct": latest_slope,
                "price": entry, **signal_indicators,
                "hourly_fatigue_score": fatigue.get("score"),
                "hourly_fatigue_status": fatigue.get("status"),
                "hourly_fatigue_reason": fatigue.get("reason"),
                "hourly_fatigue_evidence_groups": fatigue.get("evidence_group_count"),
                "technical_ratings_all": candidate.get("technical_ratings_all", {}),
                "macd_setup_value": candidate.get("macd_setup_value", candidate.get("macd_value")),
                "macd_setup_signal": candidate.get("macd_setup_signal", candidate.get("macd_signal")),
                "macd_setup_hist_slope": candidate.get("macd_setup_hist_slope", candidate.get("macd_hist_slope")),
                "macd_cross": candidate.get("macd_cross"),
                "macd_cross_value": candidate.get("macd_cross_value"),
                "macd_cross_signal": candidate.get("macd_cross_signal"),
                "macd_cross_zero_position": candidate.get("macd_cross_zero_position"),
                "lr_mid": signal_lr_mid, "trigger_15m": t15, "trigger_5m": t5,
                "rsi_cross": candidate.get("rsi_cross"),
                "rsi_cross_price": candidate.get("rsi_cross_price"),
                "rsi_cross_lr_mid": candidate.get("rsi_cross_lr_mid"),
                "rsi_cross_axis_position": candidate.get("rsi_cross_axis_position"),
                "zone_low": candidate.get("zone_low"), "zone_high": candidate.get("zone_high"),
                "zone_source": candidate.get("zone_source", "unavailable_during_grace"),                "setup_time": candidate.get("setup_time"), "margin_loss_pct": 30.0, **plan,
            }
        except Exception as exc:
            logging.warning("Entry trigger %s: %s", symbol, exc)
            return None


def chart_keyboard(symbols):
    rows = []
    for i in range(0, len(symbols), 2):
        rows.append([{"text": f"📊 {s.replace('PF_', '')}", "callback_data": f"chart|{s}"} for s in symbols[i:i+2]])
    return {"inline_keyboard": rows}


async def send_chart(session, symbol, state=None):
    h1, m30, m15, btc = await asyncio.gather(
        candles(session, symbol, "1h", 480), candles(session, symbol, "30m", 480),
        candles(session, symbol, "15m", 480), candles(session, "PF_XBTUSD", "1h", 480))
    now = pd.Timestamp.now(tz="UTC")
    def rows(frame, seconds):
        frame = closed_candles(frame, seconds, now)
        if frame is None: return []
        data = frame.reset_index()
        data["time"] = data["time"].astype("int64") // 10**6
        return data.to_dict("records")
    active = (state if state is not None else load_state()).get("active_setups", {}).get(symbol, {})
    zone = None
    if active.get("zone_low") is not None and active.get("zone_high") is not None:
        zone = {
            "side": active.get("side"), "low": float(active["zone_low"]),
            "high": float(active["zone_high"]), "source": active.get("zone_source", "last_10x1h"),
            "created_at": active.get("box_created_at") or active.get("zone_created_at"),
            "valid_until": active.get("zone_valid_until", "34h from box creation"),
        }
    png = render_chart(symbol, rows(h1,3600), rows(m30,1800), rows(m15,900), rows(btc,3600), zone=zone)
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    form = aiohttp.FormData()
    form.add_field("chat_id", chat); form.add_field("caption", f"نمودار درخواستی | {symbol}")
    form.add_field("photo", png, filename=f"{symbol}.png", content_type="image/png")
    current_symbols = [x.get("symbol") for x in load_candidates().get("candidates", []) if x.get("symbol")]
    form.add_field("reply_markup", json.dumps(report_menu_keyboard(current_symbols), ensure_ascii=False))
    async with session.post(f"https://api.telegram.org/bot{token}/sendPhoto", data=form,
                            timeout=aiohttp.ClientTimeout(total=90)) as response:
        response.raise_for_status()
        result = await response.json()
        if not result.get("ok"): raise RuntimeError(f"Telegram sendPhoto failed: {result}")


async def process_telegram_callbacks(session, state):
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), str(os.getenv("TELEGRAM_CHAT_ID", ""))
    if not token or not chat:
        return
    try:
        data = await get_json(
            session, f"https://api.telegram.org/bot{token}/getUpdates",
            {"offset": int(state.get("telegram_offset", 0)), "timeout": 0,
             "allowed_updates": '["message","callback_query"]'}
        )
        for update in sorted(data.get("result", []), key=lambda x: x.get("update_id", 0)):
            state["telegram_offset"] = int(update["update_id"]) + 1
            callback = update.get("callback_query")
            if callback:
                message = callback.get("message") or {}
                if str((message.get("chat") or {}).get("id", "")) != chat:
                    continue
                async with session.post(
                    f"https://api.telegram.org/bot{token}/answerCallbackQuery",
                    json={"callback_query_id": callback.get("id"), "text": "درخواست دریافت شد."},
                    timeout=20
                ) as response:
                    response.raise_for_status()
                action = str(callback.get("data") or "")
                if action.startswith("asset|"):
                    symbol = action.split("|", 1)[1]
                    await handle_asset_callback(session, state, symbol)
                elif action.startswith("chart|"):
                    # Backward compatibility for already-delivered chart buttons.
                    symbol = action.split("|", 1)[1]
                    if symbol.startswith("PF_"):
                        try:
                            await send_chart(session, symbol, state)
                        except Exception as exc:
                            await telegram(session, f"⚠️ ساخت تصویر {symbol} ناموفق بود: {type(exc).__name__}: {str(exc)[:250]}")
                elif action.startswith("report|"):
                    await handle_report_callback(session, state, action.split("|", 1)[1])
                continue

    except Exception as exc:
        logging.warning("Telegram update polling failed: %s", exc)

async def dispatch_scanner_successor(session):
    token = os.getenv("GITHUB_TOKEN")
    repository = os.getenv("GITHUB_REPOSITORY")
    if not token or not repository:
        logging.error("Cannot chain scanner run: GITHUB_TOKEN or GITHUB_REPOSITORY is missing.")
        return False
    url = f"https://api.github.com/repos/{repository}/actions/workflows/scanner.yml/dispatches"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    for attempt in range(5):
        try:
            async with session.post(
                url, json={"ref": "main"}, headers=headers,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as response:
                if response.status in (201, 204):
                    logging.info("Next continuous scanner run dispatched.")
                    return True
                body = await response.text()
                raise RuntimeError(f"GitHub dispatch HTTP {response.status}: {body[:300]}")
        except Exception as exc:
            logging.warning("Scanner successor dispatch attempt %d/5 failed: %s", attempt + 1, exc)
            if attempt < 4:
                await asyncio.sleep(min(30, 2 ** (attempt + 1)))
    logging.error("Scanner successor was not dispatched; guardian will recover it.")
    return False


def tehran_now():
    return datetime.now(timezone.utc).astimezone(TEHRAN).strftime("%Y-%m-%d %H:%M:%S")


async def main():
    connector = aiohttp.TCPConnector(limit=WORKERS)
    runtime = max(60, int(os.getenv("SCAN_RUNTIME_SECONDS", "210")))
    deadline = time.monotonic() + runtime
    async with aiohttp.ClientSession(connector=connector) as session:
        symbols = await instruments(session)
        logging.info("Loaded %d active PF futures contracts", len(symbols))
        state = load_state()
        # Telegram polling is owned by the independent long-poll listener workflow.
        # The scanner only publishes snapshots and signal reports; it never competes for getUpdates.
        sem = asyncio.Semaphore(WORKERS)
        cycle = 0
        last_top10_publish = 0.0
        last_state_publish = 0.0
        last_top10_signature = None
        while time.monotonic() < deadline:
            cycle += 1
            # The active PF futures universe is loaded once above; every symbol is scanned each cycle.
            logging.info("Cycle %d: scanning all %d active PF futures contracts for 1h crosses", cycle, len(symbols))
            market_prices = await current_market_prices(session)
            logging.info("Received live prices for %d/%d PF contracts", len(market_prices), len(symbols))
            ratings = await fetch_local_technical_ratings(session, symbols, candles, closed_candles, sem, timeframes=("1h",))
            rating_ok = sum(1 for x in ratings.values() if x.get("ratings", {}).get("1h") is not None)
            logging.info("Kraken local Technical Rating 1h available: %d/%d", rating_ok, len(symbols))
            btc_hourly = None
            try:
                btc_frame = await candles(session, 'PF_XBTUSD', '1h', LOOKBACK + 35)
                btc_closed = closed_candles(btc_frame, 3600)
                btc_data = indicators(btc_closed) if btc_closed is not None and len(btc_closed) >= LOOKBACK else None
                btc_hourly = build_btc_signal_context(btc_data, ratings.get('PF_XBTUSD', {}))
            except Exception as exc:
                logging.warning('BTC 1h signal context unavailable: %s', exc)
                btc_hourly = build_btc_signal_context(None, ratings.get('PF_XBTUSD', {}))
            state["filter_diagnostics"] = {}
            hourly = await asyncio.gather(*(
                scan_hourly_symbol(session, sem, s, state, market_prices, ratings) for s in symbols
            ))
            filter_summary = summarize_filter_diagnostics(state.get("filter_diagnostics", {}))
            for side in ("BUY", "SELL"):
                logging.info("1h FILTER %s: %s", side, json.dumps(filter_summary[side], ensure_ascii=False))
            # Rank the complete eligible universe once; only the first ten are displayed.
            # Former Top-10 members displaced by ranking may enter a separate signal-only reserve.
            ranked_all = rank_candidates(hourly, limit=max(1, len(hourly)))
            candidates = ranked_all[:TOP_N]
            reserve_candidates = update_top10_reserve(
                state, ranked_all, candidates
            )
            candidates = await refresh_candidate_triggers(session, sem, candidates)
            save_candidates._diagnostics = filter_summary
            save_candidates(candidates, btc_hourly, reserve_candidates=reserve_candidates)
            snapshot = load_candidates()
            snapshot_signature = "|".join(
                f"{c.get('symbol')}:{c.get('side')}:{c.get('setup_time')}:{c.get('zone_low')}:{c.get('zone_high')}"
                for c in candidates
            )
            publish_clock = time.monotonic()
            if snapshot_signature != last_top10_signature or publish_clock - last_top10_publish >= 300:
                try:
                    published = await publish_repo_json(
                        session, "top10.json", snapshot, "Refresh live top-10 scanner snapshot"
                    )
                    if published is not None:
                        last_top10_signature = snapshot_signature
                        last_top10_publish = time.monotonic()
                except Exception as exc:
                    logging.warning("Top-10 snapshot publish failed: %s", exc)
            # The latest top-10 snapshot is stored silently; the user requests its report from the Telegram button.
            signal_pool = list(candidates)
            signal_symbols = {item.get("symbol") for item in signal_pool}
            signal_pool.extend(
                item for item in reserve_candidates
                if item.get("symbol") not in signal_symbols
            )
            entries = await asyncio.gather(
                *(check_entry(session, sem, c, market_prices) for c in signal_pool)
            )
            daily_top10_symbols = {
                item.get("symbol") for item in candidates if item.get("symbol")
            }
            for entry in entries:
                if not entry:
                    continue
                # Preserve the daily Top-10 marker in the archived report metadata.
                entry["daily_top10"] = entry.get("symbol") in daily_top10_symbols
                setup_identity = entry.get("setup_time") or entry.get("rsi_cross") or entry["hour_candle"]
                key = f"{entry['symbol']}:{entry['side']}:{setup_identity}"
                if signal_already_sent(
                    state, entry["symbol"], key, entry["side"], setup_identity
                ):
                    continue
                message = format_signal_message(entry, btc_hourly)
                logging.info(message.replace("\n", " | "))
                signal_symbols = list(dict.fromkeys(
                    [x.get("symbol") for x in candidates if x.get("symbol")]
                    + [entry.get("symbol")]
                ))
                delivered = await telegram(session, message, report_menu_keyboard(signal_symbols))
                if delivered:
                    archive_signal(state, entry, key, btc_hourly)
                    state[entry["symbol"]] = key
                    save_state(state)
                    try:
                        published_state = await publish_repo_json(
                            session, "state.json", state, "Persist newly delivered scanner signal"
                        )
                        if published_state is not None:
                            state = published_state
                            save_state(state)
                            last_state_publish = time.monotonic()
                    except Exception as exc:
                        logging.warning("Signal state publish failed: %s", exc)
                    # Images are sent only when the user presses that asset's Telegram button.
            save_state(state)
            state_clock = time.monotonic()
            if state_clock - last_state_publish >= 300:
                try:
                    published_state = await publish_repo_json(
                        session, "state.json", state, "Refresh active scanner state and signal archive"
                    )
                    if published_state is not None:
                        state = published_state
                        save_state(state)
                        last_state_publish = time.monotonic()
                except Exception as exc:
                    logging.warning("Scanner state publish failed: %s", exc)
            remaining = deadline - time.monotonic()
            if remaining > 0:
                await asyncio.sleep(min(POLL_SECONDS, remaining))
        # Queue the next bounded GitHub Actions run before this runner exits.
        await dispatch_scanner_successor(session)



def trigger_mark(value):
    return "✓" if value else "✗"


def _percentile_scores(values, higher_is_better):
    """Map a metric to 0..100 percentile scores; tied values share their average rank."""
    count = len(values)
    if count <= 1:
        return [100.0] * count
    order = sorted(range(count), key=lambda i: values[i], reverse=higher_is_better)
    scores = [0.0] * count
    position = 0
    while position < count:
        end = position + 1
        value = values[order[position]]
        while end < count and values[order[end]] == value:
            end += 1
        average_rank = (position + end - 1) / 2.0
        score = 100.0 - 100.0 * average_rank / (count - 1)
        for offset in range(position, end):
            scores[order[offset]] = score
        position = end
    return scores



def rsi_position_matches_side(item):
    """Fail closed unless the latest closed 1h RSI lines agree with the setup side."""
    try:
        value = float(item["rsi_value"])
        signal = float(item["rsi_signal"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return False
    if not (np.isfinite(value) and np.isfinite(signal)):
        return False
    if side == "BUY":
        return value > signal
    if side == "SELL":
        return value < signal
    return False


def macd_position_matches_side(item):
    """Require only the connected last-two histogram-tip slope to match BUY/SELL."""
    side = item.get("side")
    try:
        slope = float(item.get("macd_setup_hist_slope", item.get("macd_hist_slope")))
    except (KeyError, TypeError, ValueError):
        return False
    if not np.isfinite(slope) or slope == 0:
        return False
    return slope > 0 if side == "BUY" else slope < 0 if side == "SELL" else False


def hourly_fatigue_allows_candidate(report):
    """Only a positively confirmed healthy 1h fatigue state may pass selection or signal checks."""
    return isinstance(report, dict) and report.get("status") == "healthy"


def hourly_box_reentry_matches_side(setup, hourly):
    """At the 1h box revisit, require live RSI ordering and the latest two histogram tips to align."""
    if not isinstance(setup, dict) or hourly is None or len(hourly) < 2:
        return False
    side = setup.get("side")
    if side not in ("BUY", "SELL") or "macd_hist" not in hourly:
        return False
    if not histogram_tip_slope_matches_side(hourly["macd_hist"].iloc[-2:].to_numpy(), side):
        return False
    live = indicator_line_snapshot(hourly)
    return rsi_position_matches_side({**setup, **live})


def rsi_cross_axis_matches_side(item):
    """Validate RSI at the exact RSI/Signal intersection against RSI 50 and signed LogReg slope."""
    try:
        rsi = float(item["rsi_cross_rsi"])
        slope = float(item["logreg_slope_pct"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return False
    if not np.isfinite(slope):
        return False
    rsi_ok = np.isfinite(rsi) and (
        rsi < 50 if side == "BUY" else rsi > 50 if side == "SELL" else False
    )
    candle_ok = False
    try:
        latest_close = float(item["price"])
        latest_mid = float(item["lr_mid"])
        if np.isfinite(latest_close) and np.isfinite(latest_mid):
            candle_ok = latest_close < latest_mid if side == "BUY" else latest_close > latest_mid if side == "SELL" else False
    except (KeyError, TypeError, ValueError):
        pass
    direction_ok = rsi_ok or candle_ok
    if side == "BUY":
        return direction_ok and slope > 0
    if side == "SELL":
        return direction_ok and slope < 0
    return False


def macd_cross_matches_side(item):
    """Validate the immutable MACD cross direction and its location relative to zero."""
    try:
        value = float(item["macd_cross_value"])
        signal = float(item["macd_cross_signal"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return False
    if not item.get("macd_cross") or not (np.isfinite(value) and np.isfinite(signal)):
        return False
    if side == "BUY":
        return value > signal and value < 0 and signal < 0
    if side == "SELL":
        return value < signal and value > 0 and signal > 0
    return False


def oscillator_positions_match_side(item):
    return rsi_position_matches_side(item) and macd_position_matches_side(item)


def candidate_report_eligible(item):
    """Keep a setup eligible from its confirmed RSI cross + 1h histogram-tip slope.
    Current oscillator movement does not erase the fixed box; the return-to-box
    stage separately rechecks live RSI ordering and the current two-tip slope.
    """
    if not isinstance(item, dict):
        return False
    if item.get("side") not in ("BUY", "SELL"):
        return False
    # Legacy snapshots have no immutable RSI-cross candle fields; keep their
    # previous strict live-oscillator validation during migration.
    rsi_discovery_fields = (
        "rsi_cross_price", "rsi_cross_lr_mid", "rsi_cross_rsi",
        "rsi_cross_signal", "logreg_slope_pct", "zone_low", "zone_high",
    )
    if any(item.get(field) is None for field in rsi_discovery_fields):
        return oscillator_positions_match_side(item)
    try:
        slope = float(item.get("logreg_slope_pct"))
        low, high = float(item.get("zone_low")), float(item.get("zone_high"))
    except (TypeError, ValueError):
        return False
    if not (np.isfinite(slope) and np.isfinite(low) and np.isfinite(high)
            and low > 0 and high > low):
        return False
    if item["side"] == "BUY" and slope <= 0:
        return False
    if item["side"] == "SELL" and slope >= 0:
        return False
    return (
        rsi_cross_axis_matches_side(item)
        and macd_position_matches_side(item)
    )


def macd_position_description(item):
    side = item.get("side")
    try:
        slope = float(item.get("macd_setup_hist_slope", item.get("macd_hist_slope")))
    except (KeyError, TypeError, ValueError):
        return "تأیید MACD نامشخص"
    if not np.isfinite(slope) or slope == 0:
        return "شیب خط اتصال دو نوک آخر هیستوگرام نامشخص یا صفر"
    histogram_text = "صعودی" if slope > 0 else "نزولی"
    aligned = (slope > 0 if side == "BUY" else slope < 0 if side == "SELL" else False)
    return f"شیب خط اتصال دو نوک آخر هیستوگرام {histogram_text} ({'همسو' if aligned else 'خلاف جهت'} {side})"


def rsi_position_description(item):
    """Build the displayed RSI relationship from numeric values, never stale text fields."""
    try:
        value = float(item["rsi_value"])
        signal = float(item["rsi_signal"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return "موقعیت RSI نامشخص"
    if not np.isfinite(value) or not np.isfinite(signal):
        return "موقعیت RSI نامشخص"
    relation = "RSI بالاتر از Signal" if value > signal else (
        "RSI پایین‌تر از Signal" if value < signal else "RSI برابر Signal"
    )
    if side in ("BUY", "SELL"):
        aligned = (value > signal) if side == "BUY" else (value < signal)
        return f"{relation} ({'همسو' if aligned else 'خلاف جهت'} {side})"
    return relation


def update_top10_reserve(state, ranked_all, current_top10, now=None):
    """Preserve displaced setups and their original three-hour / stage-two clocks."""
    now_value = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if now_value.tzinfo is None:
        now_value = now_value.tz_localize("UTC")
    now_value = now_value.tz_convert("UTC")
    now_text = now_value.isoformat()

    def same_setup(left, right):
        return (
            isinstance(left, dict) and isinstance(right, dict)
            and left.get("symbol") == right.get("symbol")
            and left.get("side") == right.get("side")
            and left.get("setup_time") == right.get("setup_time")
        )

    def timestamp(value):
        try:
            if value is None:
                return None
            parsed = pd.Timestamp(value)
            if pd.isna(parsed):
                return None
            if parsed.tzinfo is None:
                parsed = parsed.tz_localize("UTC")
            return parsed.tz_convert("UTC")
        except (TypeError, ValueError, OverflowError):
            return None

    def first_valid_timestamp(*values):
        for value in values:
            parsed = timestamp(value)
            if parsed is not None:
                return parsed
        return None

    def attach_lifecycle(item, previous=None):
        previous = previous if isinstance(previous, dict) else {}
        first_top10 = first_valid_timestamp(
            previous.get("last_top10_at"), item.get("last_top10_at")
        )
        if first_top10 is None:
            first_top10 = now_value
        reentry_at = first_valid_timestamp(
            previous.get("reentry_at"), item.get("reentry_at")
        )
        if reentry_at is not None and (now_value - reentry_at).total_seconds() >= 3 * 3600:
            reentry_at = None
        initial_active = (now_value - first_top10).total_seconds() < 3 * 3600
        stage2_active = (
            not initial_active and reentry_at is not None
            and (now_value - reentry_at).total_seconds() < 3 * 3600
        )
        phase = "initial" if initial_active else "stage2" if stage2_active else "stage2_waiting"
        item.update({
            "last_top10_at": first_top10.isoformat(),
            "reentry_at": reentry_at.isoformat() if reentry_at is not None else None,
            "stage2_last_in_zone": previous.get(
                "stage2_last_in_zone", item.get("stage2_last_in_zone", item.get("in_zone"))
            ),
            "stage2_return_seen": bool(previous.get(
                "stage2_return_seen", item.get("stage2_return_seen", False)
            )),
            "lifecycle_phase": phase,
            "signal_window_active": initial_active or stage2_active,
            "signal_window_start_at": (
                reentry_at.isoformat() if stage2_active
                else first_top10.isoformat() if initial_active else None
            ),
        })
        return item

    ranked_by_symbol = {
        item.get("symbol"): item for item in ranked_all
        if isinstance(item, dict) and item.get("symbol")
    }
    current_by_symbol = {
        item.get("symbol"): item for item in current_top10
        if isinstance(item, dict) and item.get("symbol")
    }
    previous_main = state.get("top10_members", [])
    previous_reserve = state.get("top10_reserve", [])
    previous_by_symbol = {
        item.get("symbol"): item for item in list(previous_main) + list(previous_reserve)
        if isinstance(item, dict) and item.get("symbol")
    }

    reserve_by_symbol = {}
    active_setups = state.get("active_setups", {})
    for previous in list(previous_main) + list(previous_reserve):
        if not isinstance(previous, dict):
            continue
        symbol = previous.get("symbol")
        if not symbol or symbol in current_by_symbol:
            continue
        latest = ranked_by_symbol.get(symbol)
        if latest is None:
            active = active_setups.get(symbol) if isinstance(active_setups, dict) else None
            if (
                isinstance(active, dict) and active.get("eligible")
                and same_setup(previous, active)
            ):
                latest = {**previous, **active, "symbol": symbol}
        if not latest or not same_setup(previous, latest):
            continue
        first_top10 = first_valid_timestamp(
            previous.get("last_top10_at"), latest.get("last_top10_at")
        )
        if first_top10 is None:
            continue
        reserve_item = attach_lifecycle(
            {**latest, "displaced_at": previous.get("displaced_at") or now_text},
            previous,
        )
        reserve_by_symbol[symbol] = reserve_item

    next_members = []
    for item in current_top10:
        symbol = item.get("symbol")
        previous = previous_by_symbol.get(symbol, {})
        if not same_setup(previous, item):
            previous = {}
        attach_lifecycle(item, previous)
        next_members.append({
            "symbol": symbol,
            "side": item.get("side"),
            "setup_time": item.get("setup_time"),
            "last_top10_at": item.get("last_top10_at"),
            "reentry_at": item.get("reentry_at"),
            "stage2_last_in_zone": item.get("stage2_last_in_zone"),
            "stage2_return_seen": item.get("stage2_return_seen", False),
        })

    reserve = sorted(
        reserve_by_symbol.values(),
        key=lambda item: item.get("last_top10_at") or "",
    )
    state["top10_members"] = next_members
    state["top10_reserve"] = reserve
    return reserve


def rank_candidates(items, limit=TOP_N):
    """Equal-weight ranking: BUY proximity to 24h low / SELL proximity to 24h high, plus directional slope."""
    valid = []
    for item in items:
        if not item:
            continue
        # The original RSI cross and MACD histogram-tip confirmation establish
        # the setup. Do not discard its fixed box when live oscillator lines move.
        if not candidate_report_eligible(item):
            continue
        distance = item.get("distance_from_24h_extreme_pct")
        if distance is None:
            # Backward compatibility for existing BUY-only snapshots/tests.
            distance = item.get("distance_from_day_low_pct")
        try:
            distance = float(distance)
            slope_strength = float(item.get("rank_score", 0) or 0)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(distance) or distance < 0 or not np.isfinite(slope_strength) or slope_strength <= 0:
            continue
        item["distance_from_24h_extreme_pct"] = distance
        valid.append(item)
    if not valid:
        return []
    proximity_scores = _percentile_scores(
        [float(x["distance_from_24h_extreme_pct"]) for x in valid],
        higher_is_better=False,
    )
    slope_scores = _percentile_scores(
        [float(x["rank_score"]) for x in valid],
        higher_is_better=True,
    )
    for item, proximity, slope in zip(valid, proximity_scores, slope_scores):
        item["proximity_score"] = proximity
        item["slope_score"] = slope
        item["average_score"] = (proximity + slope) / 2.0
    ranked = sorted(valid, key=lambda x: x["average_score"], reverse=True)[:limit]
    for rank, item in enumerate(ranked, 1):
        item["rank"] = rank
    return ranked


async def get_json(session, url, params=None):
    async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=20)) as response:
        response.raise_for_status()
        return await response.json()


async def instruments(session):
    data = await get_json(session, BASE + "/derivatives/api/v3/instruments")
    return sorted({
        item.get("symbol") for item in data.get("instruments", [])
        if item.get("symbol", "").startswith("PF_")
        and item.get("tradeable", True)
        and item.get("suspended", False) is False
    })


def ticker_market_price(ticker, now=None):
    """Use a fresh last fill; fall back to the live bid/ask midpoint or mark price."""
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    last = pd.to_numeric(ticker.get("last"), errors="coerce")
    stamp = pd.to_datetime(ticker.get("lastTime"), utc=True, errors="coerce")
    if pd.notna(last) and float(last) > 0 and pd.notna(stamp):
        age = (now.tz_convert("UTC") - stamp).total_seconds()
        if -30 <= age <= 120:
            return float(last)
    bid = pd.to_numeric(ticker.get("bid"), errors="coerce")
    ask = pd.to_numeric(ticker.get("ask"), errors="coerce")
    if pd.notna(bid) and pd.notna(ask) and 0 < float(bid) <= float(ask):
        return (float(bid) + float(ask)) / 2.0
    mark = pd.to_numeric(ticker.get("markPrice"), errors="coerce")
    return float(mark) if pd.notna(mark) and float(mark) > 0 else None


async def current_market_prices(session):
    """Fetch one batch of live Kraken Futures prices for all PF contracts."""
    try:
        data = await get_json(session, BASE + "/derivatives/api/v3/tickers")
    except Exception as exc:
        logging.warning("Live ticker snapshot unavailable: %s", exc)
        return {}
    prices = {}
    for ticker in data.get("tickers", []):
        symbol = str(ticker.get("symbol") or "").upper()
        if not symbol.startswith("PF_"):
            continue
        price = ticker_market_price(ticker)
        if price is not None:
            prices[symbol] = price
    return prices


async def candles(session, symbol, timeframe, count):
    data = await get_json(
        session, f"{BASE}/api/charts/v1/trade/{symbol}/{timeframe}", {"count": count}
    )
    rows = data.get("candles", [])
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    df = df.set_index("time").sort_index()
    for col in ("open", "high", "low", "close", "volume"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["close"])


async def telegram(session, message, reply_markup=None):
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:
        logging.warning("Telegram secrets are not configured; message not delivered.")
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": chat, "text": message}
    # Inline controls are attached to this message, so the latest bot message owns the buttons.
    payload["reply_markup"] = reply_markup or report_menu_keyboard()
    # Telegram can reset transient connections; never let a report outage stop Kraken scanning.
    for attempt in range(1, 4):
        try:
            async with session.post(url, json=payload, timeout=20) as response:
                response.raise_for_status()
                result = await response.json()
                if not result.get("ok"):
                    logging.warning("Telegram rejected message: %s", result)
                    return False
                return True
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            logging.warning("Telegram send attempt %d/3 failed: %s", attempt, exc)
            if attempt < 3:
                await asyncio.sleep(attempt)
    return False


def load_state():
    try:
        state = json.loads(STATE.read_text())
        if not isinstance(state, dict):
            return {}
    except (OSError, ValueError):
        return {}
    # Migrate historical delivered-signal identities to the original 1h setup
    # timestamp. This keeps deduplication intact even after the archive is cleared.
    stable_keys = set(state.get("sent_setup_keys", []))
    for item in state.get("saved_signals", []):
        if not isinstance(item, dict):
            continue
        stamp = item.get("setup_time") or item.get("rsi_cross")
        if item.get("symbol") and item.get("side") and stamp:
            stable_keys.add(f"{item['symbol']}:{item['side']}:{stamp}")
    state["sent_setup_keys"] = sorted(stable_keys)
    return state


def save_state(state):
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2))


def save_candidates(candidates, btc_context=None, market_window=None, reserve_candidates=None):
    valid = [item for item in candidates if isinstance(item, dict) and candidate_report_eligible(item)]
    reserve = [item for item in (reserve_candidates or []) if isinstance(item, dict) and candidate_report_eligible(item)]
    snapshot = {"updated_at_tehran": tehran_now(), "count": len(valid), "candidates": valid,
                "reserve_count": len(reserve), "reserve_candidates": reserve,
                "filter_diagnostics": getattr(save_candidates, "_diagnostics", {}),
                "btc_context": btc_context or {},
                "market_window": market_window or (btc_context or {}).get("market_window", {})}
    CANDIDATES_FILE.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2))


def load_candidates():
    try:
        data = json.loads(CANDIDATES_FILE.read_text())
        if isinstance(data, list):
            snapshot = {"updated_at_tehran": "نامشخص", "candidates": data}
        else:
            snapshot = data if isinstance(data, dict) else {"candidates": []}
        # Telegram reports must never expose stale/legacy rows whose RSI ordering
        # is missing or now conflicts with their BUY/SELL direction.
        snapshot["candidates"] = [
            item for item in snapshot.get("candidates", [])
            if isinstance(item, dict) and candidate_report_eligible(item)
        ]
        snapshot["count"] = len(snapshot["candidates"])
        snapshot["reserve_candidates"] = [
            item for item in snapshot.get("reserve_candidates", [])
            if isinstance(item, dict) and candidate_report_eligible(item)
        ]
        snapshot["reserve_count"] = len(snapshot["reserve_candidates"])
        return snapshot
    except (OSError, ValueError):
        return {"candidates": []}


def merge_persisted_state(local, remote):
    """Merge scanner state with listener updates without undoing a user archive clear."""
    merged = {**remote, **local}
    local_clear = local.get("saved_signals_cleared_at")
    remote_clear = remote.get("saved_signals_cleared_at")
    clear_at = max((x for x in (local_clear, remote_clear) if x), default=None)
    local_was_cleared = bool(remote_clear and (not local_clear or remote_clear > local_clear))

    if local_was_cleared:
        signals = list(remote.get("saved_signals", [])) + [
            item for item in local.get("saved_signals", [])
            if item.get("created_at_utc") and item["created_at_utc"] > remote_clear
        ]
    else:
        signals = list(remote.get("saved_signals", [])) + list(local.get("saved_signals", []))
        if clear_at:            signals = [
                item for item in signals
                if item.get("created_at_utc") and item["created_at_utc"] > clear_at
            ]
    unique = {}
    for item in signals:
        key = item.get("signal_key")
        if key:
            unique[key] = item
    merged["saved_signals"] = list(unique.values())
    merged["saved_signals_cleared_at"] = clear_at
    merged["sent_signal_keys"] = sorted(
        set(remote.get("sent_signal_keys", [])) | set(local.get("sent_signal_keys", []))
    )
    stable_keys = set(remote.get("sent_setup_keys", [])) | set(local.get("sent_setup_keys", []))
    for item in merged.get("saved_signals", []):
        if isinstance(item, dict):
            stamp = item.get("setup_time") or item.get("rsi_cross")
            if item.get("symbol") and item.get("side") and stamp:
                stable_keys.add(f"{item['symbol']}:{item['side']}:{stamp}")
    merged["sent_setup_keys"] = sorted(stable_keys)
    if remote.get("telegram_offset") is not None or local.get("telegram_offset") is not None:
        merged["telegram_offset"] = max(            int(remote.get("telegram_offset", 0) or 0),
            int(local.get("telegram_offset", 0) or 0),
        )
    return merged


async def publish_repo_json(session, path, value, message):
    """Persist live snapshots/state to main through the GitHub contents API."""
    token = os.getenv("GITHUB_TOKEN")
    repository = os.getenv("GITHUB_REPOSITORY")
    if not token or not repository:
        logging.warning("Cannot publish %s: GitHub token/repository is missing", path)
        return None
    url = f"https://api.github.com/repos/{repository}/contents/{path}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    for attempt in range(4):
        async with session.get(url, headers=headers, params={"ref": "main"},
                               timeout=aiohttp.ClientTimeout(total=30)) as response:
            if response.status == 404:
                current = None
            else:
                response.raise_for_status()
                current = await response.json()

        outgoing = value
        if path == "state.json" and current:
            try:
                remote_raw = base64.b64decode(current.get("content", "")).decode("utf-8")
                remote_state = json.loads(remote_raw) if remote_raw else {}
            except (ValueError, json.JSONDecodeError):
                remote_state = {}
            outgoing = merge_persisted_state(value, remote_state)

        encoded = base64.b64encode(
            json.dumps(outgoing, ensure_ascii=False, indent=2).encode("utf-8")
        ).decode("ascii")
        payload = {"message": message, "content": encoded, "branch": "main"}
        if current and current.get("sha"):
            payload["sha"] = current["sha"]
        async with session.put(url, headers=headers, json=payload,
                               timeout=aiohttp.ClientTimeout(total=30)) as response:
            if response.status in (409, 422):
                if attempt < 3:
                    await asyncio.sleep(1 + attempt)
                    continue
                raise RuntimeError(f"GitHub write conflict for {path}")
            response.raise_for_status()
            await response.json()
            return outgoing
    return None


def report_menu_keyboard(symbols=None):
    """NEXUS-style inline controls: each asset opens its saved details and chart on demand."""
    symbols = list(dict.fromkeys(str(s) for s in (symbols or []) if str(s).startswith("PF_")))
    rows = []
    for i in range(0, len(symbols), 2):
        rows.append([
            {"text": f"📈 ارز | {s.replace('PF_', '')}", "callback_data": f"asset|{s}"}
            for s in symbols[i:i+2]
        ])
    rows.append([
        {"text": "₿ آخرین وضعیت بیت‌کوین", "callback_data": "report|btc"},
        {"text": "🟡 آخرین وضعیت طلا XAUT", "callback_data": "report|xaut"},
    ])
    rows.append([
        {"text": "🏆 ده ارز برتر", "callback_data": "report|top10"},
        {"text": "🧪 گزارش فیلترهای اسکن", "callback_data": "report|filters"},
    ])
    rows.append([{"text": "🧺 ارزهای سبد (برتر + رزرو)", "callback_data": "report|basket"}])
    rows.append([{"text": "🗂 سیگنال‌های ذخیره‌شده", "callback_data": "report|signals"}])
    rows.append([{"text": "🧹 پاک کردن سیگنال‌های ذخیره‌شده", "callback_data": "report|clear"}])
    return {"inline_keyboard": rows}


def format_filter_report(snapshot):
    """Show the latest scan's independent filter counts for BUY and SELL."""
    diagnostics = snapshot.get("filter_diagnostics", {})
    lines = [
        "🧪 گزارش فیلترهای اسکن یک‌ساعته",
        f"آخرین چرخه: {snapshot.get('updated_at_tehran', 'نامشخص')} تهران",
        f"تعداد ارزهای دارای جهت LogReg: {sum(int(v.get('logreg_direction', 0)) for v in diagnostics.values() if isinstance(v, dict))}",
        "اعداد هر جهت مستقل هستند؛ هر مرحله تعداد عبور/رد/داده نامشخص را نشان می‌دهد.",
    ]
    for side, title in (("BUY", "🟢 BUY | شیب مثبت LogReg"), ("SELL", "🔴 SELL | شیب منفی LogReg")):
        x = diagnostics.get(side, {})
        lines.extend([
            "",
            f"{title}",
            f"ارزهای دارای این جهت: {x.get('logreg_direction', 0)}",
            f"RSI آخرین کندل همسو: {x.get('rsi_position_aligned', 0)} | مخالف: {x.get('rsi_position_opposed', 0)} | نامشخص: {x.get('rsi_position_unknown', 0)}",
            f"شرط دو موقعیت RSI در چهار کندل و وضعیت نهایی: قبول {x.get('rsi_cross_formed', 0)} | رد {x.get('rsi_cross_not_formed', 0)} | نامشخص {x.get('rsi_cross_unknown', 0)}",
            f"عبور از مرحله RSI: {x.get('rsi_passed', 0)}",
            f"مرحله دوم MACD (فقط روی قبول‌شده‌های RSI) — همسو: {x.get('macd_aligned', 0)} | مخالف: {x.get('macd_opposed', 0)} | نامشخص: {x.get('macd_unknown', 0)}",
            f"Technical Rating همسو: {x.get('technical_rating_aligned', 0)} | مخالف: {x.get('technical_rating_opposed', 0)} | نامشخص: {x.get('technical_rating_unknown', 0)}",
            f"عبور از تمام فیلترهای 1h: {x.get('all_oscillator_filters_pass', 0)}",
        ])
    if not diagnostics:
        lines.append("\n⚠️ هنوز گزارش تشخیصی معتبری در snapshot ذخیره نشده است.")
    return "\n".join(lines)


def technical_rating_dot(value):
    """Match NEXUS SMC: green bullish, red bearish, yellow neutral, white unavailable."""
    return {"BULLISH": "🟢", "BEARISH": "🔴", "NEUTRAL": "🟡"}.get(value, "⚪")


def format_candidate_report(snapshot, now=None):
    candidates = [
        item for item in snapshot.get("candidates", [])
        if isinstance(item, dict) and candidate_report_eligible(item)
    ]
    lines = [f"🏆 ده ارز برتر | آخرین به‌روزرسانی: {snapshot.get('updated_at_tehran', 'نامشخص')} تهران",
             f"تعداد واجد شرایط: {len(candidates)}",
             "راهنمای دایره‌ها: 🟢 صعودی | 🔴 نزولی | 🟡 خنثی | ⚪ داده ناموجود",
             format_btc_signal_context(snapshot.get("btc_context") or {}, now)]
    for n, x in enumerate(candidates, 1):
        side = "🟢 BUY" if x.get("side") == "BUY" else "🔴 SELL"
        fatigue = x.get("hourly_fatigue_score")
        fatigue_text = f"{fatigue}/100" if fatigue is not None else (
            f"نامشخص ({x.get('hourly_fatigue_reason') or 'علت ثبت نشده'})"
        )
        ratings = x.get("technical_ratings_all") or {}
        rating_text = " | ".join(
            f"{tf} {technical_rating_dot(ratings.get(tf))}"
            for tf in ("5m", "15m", "30m", "1h", "4h", "1d")
        )
        lines.append(
            f"{n}. {side} {x.get('symbol', '?')} | امتیاز میانگین: {_display_number(x.get('average_score'), 1)}/100\n"
            f"خستگی 1h: {fatigue_text}\n"
            f"Technical Rating: {rating_text}\n"
            f"تریگر 15m: {trigger_mark(x.get('trigger_15m_pass', bool(x.get('trigger_15m'))))} | "
            f"تریگر 5m: {trigger_mark(x.get('trigger_5m_pass', bool(x.get('trigger_5m'))))}"
        )
    if not candidates:
        lines.append("در آخرین چرخه ارز واجد شرایطی پیدا نشد.")
    return "\n".join(lines)


def elapsed_duration(timestamp, now=None):
    if not timestamp: return 'نامشخص'
    try:
        event = pd.Timestamp(timestamp)
        event = event.tz_localize('UTC') if event.tzinfo is None else event.tz_convert('UTC')
        current = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz='UTC')
        current = current.tz_localize('UTC') if current.tzinfo is None else current.tz_convert('UTC')
        seconds = max(0, int((current - event).total_seconds()))
    except (TypeError, ValueError, OverflowError): return 'نامشخص'
    hours, remainder = divmod(seconds, 3600)
    minutes = remainder // 60
    return f'{hours} ساعت و {minutes} دقیقه' if hours else f'{minutes} دقیقه'

def latest_rsi_cross_index(d):
    """Return the positional index of the latest adjacent, valid RSI/Signal cross."""
    if d is None or len(d) < 2 or not {'rsi', 'rsi_sig'}.issubset(d.columns):
        return None
    diff = (
        pd.to_numeric(d['rsi'], errors='coerce')
        - pd.to_numeric(d['rsi_sig'], errors='coerce')
    ).to_numpy(dtype=float)
    for i in range(len(diff) - 1, 0, -1):
        previous, current = diff[i - 1], diff[i]
        if not (np.isfinite(previous) and np.isfinite(current)):
            continue
        if previous == 0 or current == 0:
            continue
        if (previous < 0 < current) or (previous > 0 > current):
            return i
    return None


def latest_rsi_cross_time(d):
    index = latest_rsi_cross_index(d)
    return d.index[index].isoformat() if index is not None else None


def build_btc_signal_context(d, technical_rating=None):
    result = {
        'btc_rsi_direction': 'نامشخص',
        'btc_rsi_relation': 'نامشخص',
        'btc_rsi_value': None,
        'btc_rsi_signal': None,
        'btc_rsi_cross_time': None,
        'btc_rsi_cross_axis_position': 'نامشخص',
        'btc_rsi_cross_price': None,
        'btc_rsi_cross_lr_mid': None,
        'btc_lr_mid': None,
        'btc_lr_slope_pct': None,
        'btc_lr_slope_direction': 'نامشخص',
        'btc_last_close': None,
        'btc_last_close_lr_mid': None,
        'btc_last_close_axis_position': 'نامشخص',
        'btc_macd_value': None,
        'btc_macd_signal': None,
        'btc_macd_relation': 'نامشخص',
        'btc_macd_hist': None,
        'btc_macd_hist_slope': None,
        'btc_macd_zero_position': 'نامشخص',
        'btc_technical_ratings_all': (technical_rating or {}).get('ratings', {}) or {},
    }
    if d is None or d.empty:
        return result
    try:
        latest = d.iloc[-1]
        rsi, signal = float(latest['rsi']), float(latest['rsi_sig'])
        if np.isfinite(rsi) and np.isfinite(signal):
            result['btc_rsi_value'] = rsi
            result['btc_rsi_signal'] = signal
            result['btc_rsi_relation'] = (
                'RSI بالاتر از Signal' if rsi > signal
                else 'RSI پایین‌تر از Signal' if rsi < signal
                else 'RSI برابر Signal'
            )
            if rsi != signal:
                result['btc_rsi_direction'] = 'صعودی' if rsi > signal else 'نزولی'
    except (KeyError, TypeError, ValueError):
        pass
    try:
        mid, slope = float(latest['lr_mid']), float(latest['lr_slope_pct'])
        if np.isfinite(mid):
            result['btc_lr_mid'] = mid
        if np.isfinite(slope):
            result['btc_lr_slope_pct'] = slope
            result['btc_lr_slope_direction'] = (
                'مثبت و رو به بالا' if slope > 0
                else 'منفی و رو به پایین' if slope < 0
                else 'تقریباً افقی'
            )
    except (KeyError, TypeError, ValueError):
        pass
    # Latest closed 1h candle position versus the current LogReg midline.
    try:
        last_close, last_mid = float(latest['close']), float(latest['lr_mid'])
        if np.isfinite(last_close) and np.isfinite(last_mid):
            result['btc_last_close'] = last_close
            result['btc_last_close_lr_mid'] = last_mid
            result['btc_last_close_axis_position'] = (
                'بالاتر از خط میانی' if last_close > last_mid
                else 'پایین‌تر از خط میانی' if last_close < last_mid
                else 'روی خط میانی'
            )
    except (KeyError, TypeError, ValueError):
        pass
    try:
        macd_value, macd_signal = float(latest['macd']), float(latest['macd_sig'])
        hist = float(latest['macd_hist'])
        previous_hist = float(d['macd_hist'].iloc[-2]) if len(d) >= 2 else float('nan')
        if all(np.isfinite(v) for v in (macd_value, macd_signal, hist)):
            result.update({
                'btc_macd_value': macd_value,
                'btc_macd_signal': macd_signal,
                'btc_macd_relation': (
                    'MACD بالاتر از Signal' if macd_value > macd_signal
                    else 'MACD پایین‌تر از Signal' if macd_value < macd_signal
                    else 'MACD برابر Signal'
                ),
                'btc_macd_hist': hist,
                'btc_macd_zero_position': (
                    'مثبت' if hist > 0 else 'منفی' if hist < 0 else 'صفر'
                ),
            })
            if np.isfinite(previous_hist):
                result['btc_macd_hist_slope'] = hist - previous_hist
    except (KeyError, TypeError, ValueError):
        pass
    cross_index = latest_rsi_cross_index(d)
    if cross_index is not None:
        result['btc_rsi_cross_time'] = d.index[cross_index].isoformat()
        try:
            cross = d.iloc[cross_index]
            price, mid = float(cross['close']), float(cross['lr_mid'])
            if np.isfinite(price) and np.isfinite(mid):
                result['btc_rsi_cross_price'] = price
                result['btc_rsi_cross_lr_mid'] = mid
                result['btc_rsi_cross_axis_position'] = (
                    'بالای محور میانی' if price > mid
                    else 'زیر محور میانی' if price < mid
                    else 'روی محور میانی'
                )
        except (KeyError, TypeError, ValueError):
            pass
    return result


def format_btc_signal_context(btc, now=None):
    btc = btc or {}
    slope = btc.get('btc_lr_slope_pct')
    slope_text = (
        f"{float(slope):+.5f}% ({btc.get('btc_lr_slope_direction', 'نامشخص')})"
        if isinstance(slope, (int, float)) and np.isfinite(float(slope))
        else "ناموجود"
    )
    cross_position = btc.get('btc_rsi_cross_axis_position', 'نامشخص')
    cross_price = _display_number(btc.get('btc_rsi_cross_price'), 8)
    cross_mid = _display_number(btc.get('btc_rsi_cross_lr_mid'), 8)
    return (
        "━━ وضعیت بیت‌کوین | 1h ━━\n"
        f"آخرین تقاطع RSI: {elapsed_duration(btc.get('btc_rsi_cross_time'), now)} قبل"
        f" | محل تقاطع: {cross_position} (قیمت {cross_price} / محور {cross_mid})\n"
        f"وضعیت فعلی دو خط RSI: RSI {_display_number(btc.get('btc_rsi_value'), 2)} در برابر Signal {_display_number(btc.get('btc_rsi_signal'), 2)}؛ {btc.get('btc_rsi_relation', btc.get('btc_rsi_direction', 'نامشخص'))}\n"
        f"موقعیت آخرین کندل بسته‌شده 1h: قیمت {_display_number(btc.get('btc_last_close'), 8)} در برابر خط میانی LogReg {_display_number(btc.get('btc_last_close_lr_mid'), 8)}؛ {btc.get('btc_last_close_axis_position', 'نامشخص')}\n"
        f"شیب محور میانی LogReg: {slope_text}\n"
        f"━━ MACD بیت‌کوین | 1h ━━\n"
        f"MACD: {_display_number(btc.get('btc_macd_value'), 8)} | Signal: {_display_number(btc.get('btc_macd_signal'), 8)}؛ {btc.get('btc_macd_relation', 'نامشخص')}\n"
        f"هیستوگرام: {_display_number(btc.get('btc_macd_hist'), 8)} ({btc.get('btc_macd_zero_position', 'نامشخص')})"
        + (
            f" | تغییر نسبت به کندل قبل: {float(btc['btc_macd_hist_slope']):+.8g}"
            if isinstance(btc.get('btc_macd_hist_slope'), (int, float))
            and np.isfinite(float(btc['btc_macd_hist_slope'])) else ""
        )
    )

async def send_btc_status(session, state=None):
    """Send a fresh BTC 1h context report followed by the standard BTC chart."""
    btc_frame = await candles(session, "PF_XBTUSD", "1h", LOOKBACK + 35)
    btc_closed = closed_candles(btc_frame, 3600)
    btc_data = (
        indicators(btc_closed)
        if btc_closed is not None and len(btc_closed) >= LOOKBACK else None
    )
    try:
        btc_ratings = await fetch_local_technical_ratings(session, ["PF_XBTUSD"], candles, closed_candles, asyncio.Semaphore(6))
    except Exception as exc:
        logging.warning("BTC Technical Rating unavailable for manual status: %s", exc)
        btc_ratings = {}
    context = build_btc_signal_context(
        btc_data, btc_ratings.get("PF_XBTUSD", {})
    )
    message = (
        "₿ آخرین وضعیت بیت‌کوین | PF_XBTUSD\n"
        + format_btc_signal_context(context)
        + "\nTechnical Rating بیت‌کوین (5m، 15m، 30m، 1h، 4h، 1d): "
        + " ".join(
            technical_rating_dot((context.get("btc_technical_ratings_all") or {}).get(tf))
            for tf in ("5m", "15m", "30m", "1h", "4h", "1d")
        )
    )
    delivered = await telegram(
        session, message,
        report_menu_keyboard([
            item.get("symbol") for item in load_candidates().get("candidates", [])
            if item.get("symbol")
        ]),
    )
    if not delivered:
        raise RuntimeError("ارسال گزارش وضعیت بیت‌کوین در تلگرام ناموفق بود.")
    await send_chart(session, "PF_XBTUSD", state)
    return context


def format_signal_message(entry, btc_context=None, now=None):
    btc = btc_context or {}
    side = entry.get('side')
    side_label = 'BUY' if side == 'BUY' else 'SELL'
    ratings = entry.get('technical_ratings_all') or {}
    rating_text = ' '.join(technical_rating_dot(ratings.get(tf)) for tf in ('5m', '15m', '30m', '1h', '4h', '1d'))
    btc_ratings = btc.get('btc_technical_ratings_all') or {}
    btc_rating_text = ' '.join(technical_rating_dot(btc_ratings.get(tf)) for tf in ('5m', '15m', '30m', '1h', '4h', '1d'))
    zone_text = (f"{float(entry['zone_low']):.8g} تا {float(entry['zone_high']):.8g}"
                 if entry.get('zone_low') is not None and entry.get('zone_high') is not None else 'باکس حمایت/مقاومت در دسترس نیست')
    return (
        f'📣 سیگنال خودکار\n'
        f'{rating_text} | {entry.get("symbol", "?")} | ستاپ {side_label}\n'
        f'قیمت ورود: {float(entry["price"]):.8g}\n'
        f'حد ضرر: {float(entry["stop_loss"]):.8g}\n'
        f'فاصله استاپ: {float(entry["stop_distance_pct"]):.3f}%\n'
        f'اهرم محاسباتی: {float(entry["leverage"]):.2f}x (زیان مارجین در استاپ ≈ 30%)\n'
        f'حد سود تخمینی 24h: {float(entry["tp_24h"]):.8g}\n'
        f'نسبت سود به زیان: 1:{float(entry["risk_reward"]):.2f}\n'
        f'شیب علامت‌دار محور میانی LogReg یک‌ساعته: {float(entry["logreg_slope_pct"]):+.5f}%\n'
        f'باکس حمایت/مقاومت ۱۰ کندل 1h: {zone_text}\n'
        f'محور میانی LogReg: {float(entry["lr_mid"]):.8g}\n'
        f'موقعیت RSI 1h: RSI {float(entry["rsi_value"]):.2f} در برابر Signal {float(entry["rsi_signal"]):.2f}؛ {rsi_position_description(entry)}\n'
        f'تقاطع RSI 1h: قیمت کندل تقاطع {float(entry["rsi_cross_price"]):.8g} | محور همان کندل {float(entry["rsi_cross_lr_mid"]):.8g} | {entry["rsi_cross_axis_position"]}\n'
        f'تقاطع MACD 1h: {elapsed_duration(entry.get("macd_cross"), now)} قبل؛ محل تقاطع {entry.get("macd_cross_zero_position", "نامشخص")} (MACD { _display_number(entry.get("macd_cross_value"), 6)} / Signal {_display_number(entry.get("macd_cross_signal"), 6)})\n'
        f'موقعیت MACD 1h: شیب هیستوگرام {float(entry.get("macd_hist_slope", float("nan"))):+.6g}؛ {macd_position_description(entry)}\n'
        f'خستگی جهت‌دار 1h: {entry.get("hourly_fatigue_score", "ناموجود")}/100 | وضعیت: {entry.get("hourly_fatigue_status", "نامشخص")} | گروه شواهد: {entry.get("hourly_fatigue_evidence_groups", "ناموجود")}\n'
        f'زمان تهران: {tehran_now()}\n'
        'اهرم نظری است؛ کارمزد، فاندینگ، لغزش و سقف اهرم صرافی لحاظ نشده است.\n'
        f'مدت گذشته از تریگر 15m: {elapsed_duration(entry.get("trigger_15m"), now)}\n'
        f'مدت گذشته از تریگر 5m: {elapsed_duration(entry.get("trigger_5m"), now)}\n'
        f'مدت گذشته از تقاطع RSI یک‌ساعته ارز: {elapsed_duration(entry.get("rsi_cross"), now)}\n'
        f'{format_btc_signal_context(btc, now)}\nشش دایره Technical Rating بیت‌کوین (5m، 15m، 30m، 1h، 4h، 1d): {btc_rating_text}'
    )

def signal_already_sent(state, symbol, key, side=None, setup_time=None):
    """Deduplicate by the original RSI-cross setup, not the changing scan candle."""
    if state.get(symbol) == key or key in state.get("sent_signal_keys", []):
        return True
    if setup_time and side:
        stable_key = f"{symbol}:{side}:{setup_time}"
        if stable_key in state.get("sent_setup_keys", []):
            return True
        if any(
            isinstance(item, dict)
            and item.get("symbol") == symbol
            and item.get("side") == side
            and (item.get("setup_time") or item.get("rsi_cross")) == setup_time
            for item in state.get("saved_signals", [])
        ):
            return True
    return any(
        isinstance(item, dict) and item.get("signal_key") == key
        for item in state.get("saved_signals", [])
    )


def archive_signal(state, entry, key, btc_context=None):
    """Store an immutable copy of the exact trade plan and BTC context delivered."""
    history = state.setdefault("saved_signals", [])
    setup_time = entry.get("setup_time") or entry.get("rsi_cross")
    stable_key = (
        f"{entry.get('symbol')}:{entry.get('side')}:{setup_time}"
        if entry.get("symbol") and entry.get("side") and setup_time else None
    )
    if any(x.get("signal_key") == key for x in history):
        return False
    if stable_key and stable_key in state.setdefault("sent_setup_keys", []):
        return False
    saved = dict(entry)
    saved["btc_context"] = dict(btc_context or {})
    saved["created_at_tehran"] = tehran_now()
    saved["created_at_utc"] = datetime.now(timezone.utc).isoformat()
    saved["signal_key"] = key
    history.append(saved)
    keys = state.setdefault("sent_signal_keys", [])
    if key not in keys:
        keys.append(key)
    if stable_key:
        stable_keys = state.setdefault("sent_setup_keys", [])
        if stable_key not in stable_keys:
            stable_keys.append(stable_key)
    return True


def _saved_checkpoint_price(signal, hours):
    """Read an archived price checkpoint without deriving or fabricating missing data."""
    checks = signal.get("price_checks") or signal.get("checkpoints") or {}
    if isinstance(checks, dict):
        for key in (f"{hours}h", str(hours), f"{hours}_hour"):
            value = checks.get(key)
            if isinstance(value, dict):
                value = value.get("price")
            if value is not None:
                return value
    for key in (
        f"price_{hours}h", f"price_after_{hours}h",
        f"price_at_{hours}h", f"price_{hours}_hours",
    ):
        if signal.get(key) is not None:
            return signal[key]
    return None


def _saved_first_touch(signal):
    value = (
        signal.get("first_touch")
        or signal.get("first_touch_result")
        or signal.get("first_hit")
        or signal.get("first_result")
    )
    if isinstance(value, dict):
        value = value.get("type") or value.get("result") or value.get("status")
    normalized = str(value or "").strip().upper()
    if normalized in ("SL", "STOP", "STOP_LOSS", "STOPLOSS", "LOSS") or "🟥 SL" in normalized or normalized.startswith("SL "):
        return "🟥 SL (حد ضرر زودتر لمس شد)"
    if normalized in ("TP", "TAKE_PROFIT", "TAKEPROFIT", "PROFIT", "TARGET") or "🟩 TP" in normalized or normalized.startswith("TP "):
        return "🟩 TP (حد سود زودتر لمس شد)"
    return "⏳ هنوز هیچ‌کدام لمس نشده"


def _saved_signal_marker(signal):
    direction = "🟢🟢" if signal.get("side") == "BUY" else "🔴🔴"
    if any(signal.get(key) is True for key in (
        "daily_top10", "is_daily_top10", "daily_top10_member",
    )):
        direction += "🟣"
    return direction


def format_saved_signal(x, n=None, btc_fallback=None):
    """NEXUS-style compact archived-signal line; keep missing checkpoints as dashes."""
    checkpoints = []
    for hours, label in ((1, "۱ساعت"), (6, "۶ساعت"), (12, "۱۲ساعت"), (24, "۲۴ساعت")):
        value = _saved_checkpoint_price(x, hours)
        price = "—" if value is None else _display_number(value, 8).rstrip("0").rstrip(".")
        checkpoints.append(f"{label}: {price}")
    return (
        f"{_saved_signal_marker(x)} {x.get('symbol', '?')} | "
        f"صدور: {_display_number(x.get('price'), 8).rstrip('0').rstrip('.')} | "
        f"SL: {_display_number(x.get('stop_loss'), 8).rstrip('0').rstrip('.')} | "
        f"TP: {_display_number(x.get('tp_24h'), 10).rstrip('0').rstrip('.')} | "
        + " | ".join(checkpoints)
        + f" | اولین برخورد: {_saved_first_touch(x)}"
    )


def format_latest_saved_signal(signal):
    return (
        f"آخرین سیگنال ذخیره‌شده:\n"
        f"{_saved_signal_marker(signal)} {signal.get('symbol', '?')} | "
        f"SL: {_display_number(signal.get('stop_loss'), 8).rstrip('0').rstrip('.')} | "
        f"TP: {_display_number(signal.get('tp_24h'), 10).rstrip('0').rstrip('.')} | "
        f"نتیجه اولین برخورد: "
        f"{'🟩 TP' if '🟩 TP' in _saved_first_touch(signal) else '🟥 SL' if '🟥 SL' in _saved_first_touch(signal) else '⏳ باز'}"
    )


async def send_saved_signals(session, state):
    saved = state.get("saved_signals", [])
    snapshot = load_candidates()
    current = snapshot.get("candidates", [])
    current_symbols = [x.get("symbol") for x in current if x.get("symbol")]
    if not saved:
        delivered = await telegram(
            session, "🗂 هنوز سیگنالی ذخیره نشده است.",
            report_menu_keyboard(current_symbols),
        )
        if not delivered:
            raise RuntimeError("Saved-signal empty report was not delivered")
        return
    for start in range(0, len(saved), 12):
        batch = saved[start:start+12]
        batch_symbols = [
            item.get("symbol") for item in batch
            if isinstance(item, dict) and item.get("symbol")
        ]
        keyboard = report_menu_keyboard(list(dict.fromkeys(current_symbols + batch_symbols)))
        lines = [format_saved_signal(item) for item in batch]
        if start + len(batch) >= len(saved):
            lines.extend(["", format_latest_saved_signal(saved[-1])])
        delivered = await telegram(
            session, "\n".join(lines), keyboard,
        )
        if not delivered:
            raise RuntimeError(f"Saved-signal report batch {start//12 + 1} was not delivered")


def format_candidate_detail(candidate, snapshot):
    side = "🟢 BUY" if candidate.get("side") == "BUY" else "🔴 SELL"
    low, high = candidate.get("zone_low"), candidate.get("zone_high")
    zone = f"{float(low):.8g} تا {float(high):.8g}" if low is not None and high is not None else "باکس حمایت/مقاومت در دسترس نیست"
    live_price = f"{float(candidate['last_price']):.8g}" if candidate.get("last_price") is not None else "در دسترس نیست"
    ratings = candidate.get("technical_ratings_all") or {}
    rating_text = " ".join(
        f"{tf} {technical_rating_dot(ratings.get(tf))}"
        for tf in ("5m", "15m", "30m", "1h", "4h", "1d")
    )
    return (
        f"📊 جزئیات {candidate.get('symbol', '?')} | {side}\n"
        f"Technical Rating: {rating_text}\n"
        f"رتبه در فهرست: {candidate.get('rank', '?')} از {snapshot.get('count', len(snapshot.get('candidates', [])))}\n"
        f"امتیاز میانگین رتبه‌بندی: {float(candidate.get('average_score', 0)):.1f}/100\n"
        f"امتیاز نزدیکی به {'کف' if candidate.get('side') == 'BUY' else 'سقف'} ۲۴ساعت: {float(candidate.get('proximity_score', 0)):.1f}/100 | فاصله: {float(candidate.get('distance_from_24h_extreme_pct', candidate.get('distance_from_day_low_pct', 0))):.3f}%\n"
        f"امتیاز شیب LogReg: {float(candidate.get('slope_score', 0)):.1f}/100 | قدرت شیب جهت‌دار: {float(candidate.get('rank_score', 0)):.5f}% (شیب علامت‌دار: {float(candidate.get('logreg_slope_pct', 0)):.5f}%)\n"
        f"کف/سقف قیمت ۲۴ساعت: {float(candidate.get('day_low_24h', 0)):.8g} / {float(candidate.get('day_high_24h', 0)):.8g}\n"
        f"قیمت آخرین کندل بسته‌شده: {float(candidate.get('price', 0)):.8g}\n"
        f"قیمت زنده بازار: {live_price}\n"
        f"محور میانی LogReg: {float(candidate.get('lr_mid', 0)):.8g}\n"
        f"موقعیت RSI 1h: RSI {_display_number(candidate.get('rsi_value'), 2)} در برابر Signal {_display_number(candidate.get('rsi_signal'), 2)}؛ {rsi_position_description(candidate)}\n"
        f"تقاطع RSI: {candidate.get('rsi_cross', '?')} | قیمت تقاطع: {_display_number(candidate.get('rsi_cross_price'), 8)} | محور میانی همان لحظه: {_display_number(candidate.get('rsi_cross_lr_mid'), 8)} ({candidate.get('rsi_cross_axis_position', 'نامشخص')})\n"
        f"RSI/Signal لحظه تقاطع: {_display_number(candidate.get('rsi_cross_rsi'), 2)} / {_display_number(candidate.get('rsi_cross_signal'), 2)}\n"
        f"تقاطع MACD 1h: {elapsed_duration(candidate.get('macd_cross'))} قبل؛ محل تقاطع {candidate.get('macd_cross_zero_position', 'نامشخص')} (MACD {_display_number(candidate.get('macd_cross_value'), 6)} / Signal {_display_number(candidate.get('macd_cross_signal'), 6)})\n"
        f"موقعیت MACD 1h: شیب هیستوگرام {_display_number(candidate.get('macd_hist_slope'), 6)}؛ {macd_position_description(candidate)}\n"
        f"باکس حمایت/مقاومت ۱۰ کندل 1h: {zone}\n"
        f"نمایش باکس تا: {candidate.get('zone_valid_until', 'نامشخص')} | اعتبار ورود تا: {candidate.get('signal_valid_until', 'نامشخص')}\n"
        f"{format_btc_signal_context(snapshot.get('btc_context') or {})}\n"
        f"آخرین ذخیره فهرست: {snapshot.get('updated_at_tehran', 'نامشخص')} تهران"
    )


async def handle_asset_callback(session, state, symbol):
    """NEXUS-style lazy detail action: read the saved top-10 row, then send its chart."""
    if not symbol.startswith("PF_") or len(symbol) > 32:
        await telegram(session, "⚠️ شناسه ارز معتبر نیست.")
        return
    snapshot = load_candidates()
    candidates = snapshot.get("candidates", [])
    candidate = next((item for item in candidates
                      if item.get("symbol") == symbol and candidate_report_eligible(item)), None)
    if candidate is not None:
        await telegram(session, format_candidate_detail(candidate, snapshot), report_menu_keyboard([symbol]))
    else:
        archived = next((
            item for item in state.get("saved_signals", [])
            if isinstance(item, dict) and item.get("symbol") == symbol
        ), None)
        if archived is None:
            await telegram(session, f"ℹ️ {symbol} از فهرست فعلی خارج شده است؛ تصویر بر اساس داده‌های جاری بازار ارسال می‌شود.")
        else:
            await telegram(session, format_saved_signal(archived, 1, snapshot.get("btc_context") or {}), report_menu_keyboard([symbol]))
    try:
        await send_chart(session, symbol, state)
    except Exception as exc:
        await telegram(session, f"⚠️ ساخت تصویر {symbol} ناموفق بود: {type(exc).__name__}: {str(exc)[:250]}")


async def handle_report_callback(session, state, action):
    if action == "basket":
        snap = load_candidates()
        basket = build_signal_basket(snap.get("candidates", []), snap.get("reserve_candidates", []))
        symbols = [x.get("symbol") for x in basket]
        await telegram(session, format_basket_report(snap), report_menu_keyboard(symbols))
    elif action == "top10":
        snap = load_candidates()
        symbols = [x.get("symbol") for x in snap.get("candidates", []) if x.get("symbol")]
        await telegram(session, format_candidate_report(snap), report_menu_keyboard(symbols))
    elif action == "filters":
        snap = load_candidates()
        symbols = [x.get("symbol") for x in snap.get("candidates", []) if x.get("symbol")]
        await telegram(session, format_filter_report(snap), report_menu_keyboard(symbols))
    elif action == "signals":
        await send_saved_signals(session, state)
    elif action == "clear":
        keyboard = {"inline_keyboard": [
            [{"text": "بله، پاک شود", "callback_data": "report|clear_yes"},
             {"text": "انصراف", "callback_data": "report|clear_no"}],
            [{"text": "🏆 ده ارز برتر", "callback_data": "report|top10"},
             {"text": "🗂 سیگنال‌های ذخیره‌شده", "callback_data": "report|signals"}],
            [{"text": "🧹 پاک کردن سیگنال‌های ذخیره‌شده", "callback_data": "report|clear"}],
        ]}
        await telegram(session, "⚠️ آیا تمام سوابق سیگنال‌های ذخیره‌شده پاک شوند؟ فهرست ده ارز و ستاپ‌های فعال حفظ می‌شوند.", keyboard)
    elif action == "clear_yes":
        removed = len(state.get("saved_signals", []))
        state["saved_signals"] = []
        await telegram(session, f"✅ سوابق {removed} سیگنال پاک شد. فهرست ده ارز و ستاپ‌های فعال حفظ شدند.", report_menu_keyboard())
    elif action == "clear_no":
        await telegram(session, "عملیات پاک کردن لغو شد.", report_menu_keyboard())


async def scan_hourly_symbol(session, sem, symbol, state, market_prices=None, technical_ratings=None):
    async with sem:
        try:
            frame = await candles(session, symbol, "1h", LOOKBACK + 35)
            if frame is None:
                return None
            closed = closed_candles(frame, 3600)
            if closed is None or len(closed) < LOOKBACK:
                return None
            d = indicators(closed)
            if d.empty or not np.isfinite(pd.to_numeric(pd.Series([d.lr_slope_pct.iloc[-1]]), errors="coerce").iloc[0]):
                return None
            rating = (technical_ratings or {}).get(symbol, {})
            state.setdefault("filter_diagnostics", {})[symbol] = hourly_filter_diagnostic(d, rating)
            # Keep the 1h close for signal math; use the live ticker only for zone eligibility.
            current_price = (
                (market_prices or {}).get(symbol)
                if market_prices is not None else float(closed.close.iloc[-1])
            )
            current_slope = float(d.lr_slope_pct.iloc[-1])
            # One-time migration of older SMC/pivot boxes to the fixed 10x1h candle box.
            prior = state.setdefault("active_setups", {}).get(symbol)
            if prior and not str(prior.get("zone_source", "")).startswith("last_10x1h_"):
                refreshed_zone = build_price_zone(closed, prior.get("side"), float(d.lr_mid.iloc[-1]))
                if refreshed_zone:
                    prior.update(refreshed_zone)
                    prior["box_created_at"] = refreshed_zone["zone_created_at"]
            detected = detect_hourly(closed, d)
            setup = update_active_setups(
                state, detected, symbol, current_price, current_slope,
                require_rsi=False, require_macd=False,
            )
            if not setup or not setup.get("eligible"):
                return None
            # Keep the RSI-cross setup for three hours even before a box touch.
            # Afterwards require a live box touch and both directional triggers
            # on closed 15m/5m candles before it can remain in the ranked universe.
            cross_age = setup_timestamp_age_hours(setup.get("setup_time"))
            if cross_age >= 3.0:
                if not setup.get("in_zone"):
                    return None
                # On the later return to the fixed 1h box, re-check the same
                # two-closed-bar histogram-tip slope and current RSI line order.
                # This is separate from, and does not alter, the 15m/5m triggers.
                if not hourly_box_reentry_matches_side(setup, d):
                    return None
                try:
                    frame15 = await candles(session, symbol, "15m", 100)
                    trigger_now = pd.Timestamp.now(tz="UTC")
                    if not trigger_15m(frame15, setup.get("side"), rsi_cross_time=setup.get("rsi_cross")):
                        return None
                    frame5 = await candles(session, symbol, "5m", 100)
                    frame5 = closed_candles(frame5, 5 * 60, pd.Timestamp.now(tz="UTC"))
                    if not trigger_5m(frame5, setup.get("side")):
                        return None
                except Exception as exc:
                    logging.warning("%s retained setup box-trigger check failed: %s", symbol, exc)
                    return None
            # Technical Rating is report-only: retain its value and diagnostic
            # classification, but never use it to include/exclude a candidate.
            rating_1h = rating.get("ratings", {}).get("1h")
            setup["technical_rating_1h"] = rating_1h
            setup["technical_ratings_all"] = dict(rating.get("ratings", {}))
            setup["technical_rating_source"] = rating.get("source", "Kraken OHLCV local 26-vote")
            setup["technical_rating_status"] = rating.get("status", "unavailable")
            # Backfill cross-candle values for setups created before those report
            # fields existed; recover only from the exact stored closed-candle timestamp.
            if setup.get("rsi_cross") and not setup.get("rsi_cross_price"):
                setup.update(cross_snapshot_from_indicators(
                    d, setup.get("side"), setup.get("rsi_cross")
                ))
            # Refresh live oscillator values for display only. The original
            # qualifying RSI cross and MACD histogram-tip evidence remain immutable;
            # a later oscillator wiggle must not erase the stored support/resistance box.
            live_rsi = indicator_line_snapshot(d)
            for field in ("rsi_value", "rsi_signal", "macd_value", "macd_signal"):
                if live_rsi.get(field) is not None:
                    setup[field] = live_rsi[field]
            # Compare BUYs with the 24h low and SELLs with the 24h high,
            # using the last 24 CLOSED 1h candles and the live market price.
            day_window = closed.iloc[-24:]
            day_low = float(day_window.low.astype(float).min())
            day_high = float(day_window.high.astype(float).max())
            if (current_price is None or not np.isfinite(float(current_price))
                    or float(current_price) <= 0 or day_low <= 0 or day_high <= 0):
                return None
            side = setup.get("side")
            # Report the exact NEXUS SMC 1H fatigue score for this candidate.
            # It is informational in top-10; the signal stage rechecks and blocks it.
            fatigue_report = evaluate_hourly_fatigue(
                closed.reset_index().to_dict("records"),
                "bullish" if side == "BUY" else "bearish",
            )
            setup["hourly_fatigue_score"] = fatigue_report.get("score")
            setup["hourly_fatigue_status"] = fatigue_report.get("status", "unknown")
            if not hourly_fatigue_allows_candidate(fatigue_report):
                logging.info("%s %s candidate rejected: 1h fatigue status=%s",
                             symbol, side, fatigue_report.get("status", "unknown"))
                return None
            setup["hourly_fatigue_reason"] = fatigue_report.get("reason")
            setup["hourly_fatigue_evidence_groups"] = fatigue_report.get("evidence_group_count")
            if fatigue_report.get("status") == "unknown":
                logging.warning("%s %s 1h fatigue unknown: %s (closed_candles=%d)",
                                symbol, side, fatigue_report.get("reason"), len(closed))
            # Convert signed LogReg slope into directional strength: positive BUY
            # slope, or increasingly negative SELL slope, earns a higher score.
            directional_slope = current_slope if side == "BUY" else -current_slope
            if not np.isfinite(directional_slope) or directional_slope <= 0:
                return None
            # Set the live signed LogReg slope before the final eligibility gate:
            # the fixed RSI-cross evidence is checked against this current slope.
            setup["logreg_slope_pct"] = float(current_slope)
            # Ranking uses immutable discovery RSI/MACD evidence plus the
            # still-aligned live LogReg slope; later oscillator wiggles do not erase the box.
            if not candidate_report_eligible(setup):
                return None
            setup["rank_score"] = float(directional_slope)
            reference_24h = day_low if side == "BUY" else day_high
            distance_from_extreme_pct = (
                max(0.0, (float(current_price) - day_low) / day_low * 100.0)
                if side == "BUY"
                else max(0.0, (day_high - float(current_price)) / day_high * 100.0)
            )
            setup["day_low_24h"] = day_low
            setup["day_high_24h"] = day_high
            setup["reference_24h_price"] = reference_24h
            setup["distance_from_24h_extreme_pct"] = distance_from_extreme_pct
            # Keep the legacy field populated for older report consumers.
            setup["distance_from_day_low_pct"] = distance_from_extreme_pct
            return {**setup, "symbol": symbol}
        except Exception as exc:
            logging.warning("1h %s: %s", symbol, exc)
            return None


def calculate_trade_plan(side, entry, hourly_last10, lr_mid, lr_slope_log):
    """Build a stop/target/leverage plan; 30% is margin loss at stop, before costs."""
    if not hourly_last10 or entry <= 0:
        return None
    stop = min(float(x["low"]) for x in hourly_last10) if side == "BUY" else max(float(x["high"]) for x in hourly_last10)
    risk = entry - stop if side == "BUY" else stop - entry
    if risk <= 0:
        return None
    tp = float(lr_mid) * float(np.exp(float(lr_slope_log) * 24))
    if (side == "BUY" and tp <= entry) or (side == "SELL" and tp >= entry):
        return None
    risk_fraction = risk / entry
    reward = tp - entry if side == "BUY" else entry - tp
    return {
        "stop_loss": stop, "tp_24h": tp, "leverage": 0.30 / risk_fraction,
        "stop_distance_pct": risk_fraction * 100.0,
        "risk_reward": reward / risk,
        "stop_reference": "lowest_10x1h" if side == "BUY" else "highest_10x1h",
    }


async def check_entry(session, sem, candidate, market_prices=None):
    symbol, side = candidate["symbol"], candidate["side"]
    async with sem:
        try:
            frame1, frame15 = await asyncio.gather(
                candles(session, symbol, "1h", LOOKBACK + 35),
                candles(session, symbol, "15m", 100),
            )
            now = pd.Timestamp.now(tz="UTC")
            frame1 = closed_candles(frame1, 60 * 60, now)
            if frame1 is None or len(frame1) < 10:
                return None
            # Preserve the actual latest CLOSED candle. Dropping NaN rows here
            # would silently backfill RSI/MACD confirmation from an older candle.
            latest_lr = indicators(frame1)
            if latest_lr.empty:
                return None
            latest_row = latest_lr.iloc[-1]
            required_latest = ("lr_mid", "lr_slope_pct", "rsi_sig", "macd_sig")
            if any(
                col not in latest_row or not np.isfinite(float(latest_row[col]))
                for col in required_latest
            ):
                return None
            # NEXUS SMC directional fatigue guard: closed 1h candles only.
            # Unknown fatigue data fails closed so no unchecked signal is emitted.
            fatigue = evaluate_hourly_fatigue(
                frame1.reset_index().to_dict("records"),
                "bullish" if side == "BUY" else "bearish",
            )
            if not hourly_fatigue_allows_candidate(fatigue):
                logging.info("%s %s entry rejected: 1h fatigue status=%s (%s)",
                             symbol, side, fatigue.get("status", "unknown"), fatigue.get("reason"))
                return None
            # Recheck the original 1h RSI crossover candle against its own LogReg
            # midline. BUY must have crossed below it; SELL must have crossed above it.
            if not rsi_cross_axis_matches_side(candidate):
                logging.info(
                    "%s %s entry rejected: 1h RSI crossover candle is missing or on the wrong LogReg side",
                    symbol, side,
                )
                return None
            # Recheck the signed 1h LogReg slope at signal time. The stored
            # RSI-cross/MACD discovery event remains valid while its fixed box lives;
            # a later oscillator-line recross does not erase a return-to-box setup.
            signal_indicators = indicator_line_snapshot(latest_lr)
            latest_slope = float(latest_lr.lr_slope_pct.iloc[-1])
            if not np.isfinite(latest_slope) or (
                latest_slope <= 0 if side == "BUY" else latest_slope >= 0
            ):
                logging.info("%s %s entry rejected: 1h LogReg slope no longer aligned", symbol, side)
                return None
            t15 = trigger_15m(frame15, side, rsi_cross_time=candidate.get("rsi_cross"))
            if not t15:
                return None
            frame5 = await candles(session, symbol, "5m", 100)
            frame5 = closed_candles(frame5, 5 * 60, pd.Timestamp.now(tz="UTC"))
            t5 = trigger_5m(frame5, side)
            if not t5:
                return None
            # Entry and zone eligibility use the fresh live Kraken ticker snapshot,
            # never the last completed 10m candle close.
            live_entry = (market_prices or {}).get(symbol)
            if live_entry is None or not np.isfinite(float(live_entry)) or float(live_entry) <= 0:
                logging.info("%s %s entry rejected: live market price unavailable", symbol, side)
                return None
            entry = float(live_entry)
            # The live price must have touched the stored 10x1h support/resistance box;
            # both touch and entry trigger must occur within 24h of box creation.
            if not entry_zone_allowed(candidate, entry, now):
                return None
            signal_lr_mid = float(latest_lr.lr_mid.iloc[-1])
            signal_slope_log = float(np.log1p(float(latest_lr.lr_slope_pct.iloc[-1]) / 100.0))
            last10 = frame1.iloc[-10:].to_dict("records")
            # Project the next 24h from the regression state at signal time, not the old discovery candle.
            plan = calculate_trade_plan(side, entry, last10, signal_lr_mid, signal_slope_log)
            if plan.get("stop_status") != "معتبر":
                logging.info("%s: signal continues with invalid stop metadata", symbol)
            if plan.get("tp_status") != "معتبر":
                logging.info("%s: signal continues with invalid 24h LogReg target metadata", symbol)
            if plan.get("leverage") is None:
                logging.info("%s: signal continues without a calculable leverage", symbol)
            return {
                "symbol": symbol, "side": side, "hour_candle": candidate["hour_candle"],
                "rank_score": candidate["rank_score"], "logreg_slope_pct": latest_slope,
                "price": entry, **signal_indicators,
                "hourly_fatigue_score": fatigue.get("score"),
                "hourly_fatigue_status": fatigue.get("status"),
                "hourly_fatigue_reason": fatigue.get("reason"),
                "hourly_fatigue_evidence_groups": fatigue.get("evidence_group_count"),
                "technical_ratings_all": candidate.get("technical_ratings_all", {}),
                "macd_setup_value": candidate.get("macd_setup_value", candidate.get("macd_value")),
                "macd_setup_signal": candidate.get("macd_setup_signal", candidate.get("macd_signal")),
                "macd_setup_hist_slope": candidate.get("macd_setup_hist_slope", candidate.get("macd_hist_slope")),
                "macd_cross": candidate.get("macd_cross"),
                "macd_cross_value": candidate.get("macd_cross_value"),
                "macd_cross_signal": candidate.get("macd_cross_signal"),
                "macd_cross_zero_position": candidate.get("macd_cross_zero_position"),
                "lr_mid": signal_lr_mid, "trigger_15m": t15, "trigger_5m": t5,
                "rsi_cross": candidate.get("rsi_cross"),
                "rsi_cross_price": candidate.get("rsi_cross_price"),
                "rsi_cross_lr_mid": candidate.get("rsi_cross_lr_mid"),
                "rsi_cross_axis_position": candidate.get("rsi_cross_axis_position"),
                "zone_low": candidate.get("zone_low"), "zone_high": candidate.get("zone_high"),
                "zone_source": candidate.get("zone_source", "unavailable_during_grace"),                "setup_time": candidate.get("setup_time"), "margin_loss_pct": 30.0, **plan,
            }
        except Exception as exc:
            logging.warning("Entry trigger %s: %s", symbol, exc)
            return None


def chart_keyboard(symbols):
    rows = []
    for i in range(0, len(symbols), 2):
        rows.append([{"text": f"📊 {s.replace('PF_', '')}", "callback_data": f"chart|{s}"} for s in symbols[i:i+2]])
    return {"inline_keyboard": rows}


async def send_chart(session, symbol, state=None):
    h1, m30, m15, btc = await asyncio.gather(
        candles(session, symbol, "1h", 480), candles(session, symbol, "30m", 480),
        candles(session, symbol, "15m", 480), candles(session, "PF_XBTUSD", "1h", 480))
    now = pd.Timestamp.now(tz="UTC")
    def rows(frame, seconds):
        frame = closed_candles(frame, seconds, now)
        if frame is None: return []
        data = frame.reset_index()
        data["time"] = data["time"].astype("int64") // 10**6
        return data.to_dict("records")
    active = (state if state is not None else load_state()).get("active_setups", {}).get(symbol, {})
    zone = None
    if active.get("zone_low") is not None and active.get("zone_high") is not None:
        zone = {
            "side": active.get("side"), "low": float(active["zone_low"]),
            "high": float(active["zone_high"]), "source": active.get("zone_source", "last_10x1h"),
            "created_at": active.get("box_created_at") or active.get("zone_created_at"),
            "valid_until": active.get("zone_valid_until", "34h from box creation"),
        }
    png = render_chart(symbol, rows(h1,3600), rows(m30,1800), rows(m15,900), rows(btc,3600), zone=zone)
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    form = aiohttp.FormData()
    form.add_field("chat_id", chat); form.add_field("caption", f"نمودار درخواستی | {symbol}")
    form.add_field("photo", png, filename=f"{symbol}.png", content_type="image/png")
    current_symbols = [x.get("symbol") for x in load_candidates().get("candidates", []) if x.get("symbol")]
    form.add_field("reply_markup", json.dumps(report_menu_keyboard(current_symbols), ensure_ascii=False))
    async with session.post(f"https://api.telegram.org/bot{token}/sendPhoto", data=form,
                            timeout=aiohttp.ClientTimeout(total=90)) as response:
        response.raise_for_status()
        result = await response.json()
        if not result.get("ok"): raise RuntimeError(f"Telegram sendPhoto failed: {result}")


async def process_telegram_callbacks(session, state):
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), str(os.getenv("TELEGRAM_CHAT_ID", ""))
    if not token or not chat:
        return
    try:
        data = await get_json(
            session, f"https://api.telegram.org/bot{token}/getUpdates",
            {"offset": int(state.get("telegram_offset", 0)), "timeout": 0,
             "allowed_updates": '["message","callback_query"]'}
        )
        for update in sorted(data.get("result", []), key=lambda x: x.get("update_id", 0)):
            state["telegram_offset"] = int(update["update_id"]) + 1
            callback = update.get("callback_query")
            if callback:
                message = callback.get("message") or {}
                if str((message.get("chat") or {}).get("id", "")) != chat:
                    continue
                async with session.post(
                    f"https://api.telegram.org/bot{token}/answerCallbackQuery",
                    json={"callback_query_id": callback.get("id"), "text": "درخواست دریافت شد."},
                    timeout=20
                ) as response:
                    response.raise_for_status()
                action = str(callback.get("data") or "")
                if action.startswith("asset|"):
                    symbol = action.split("|", 1)[1]
                    await handle_asset_callback(session, state, symbol)
                elif action.startswith("chart|"):
                    # Backward compatibility for already-delivered chart buttons.
                    symbol = action.split("|", 1)[1]
                    if symbol.startswith("PF_"):
                        try:
                            await send_chart(session, symbol, state)
                        except Exception as exc:
                            await telegram(session, f"⚠️ ساخت تصویر {symbol} ناموفق بود: {type(exc).__name__}: {str(exc)[:250]}")
                elif action.startswith("report|"):
                    await handle_report_callback(session, state, action.split("|", 1)[1])
                continue

    except Exception as exc:
        logging.warning("Telegram update polling failed: %s", exc)

async def dispatch_scanner_successor(session):
    token = os.getenv("GITHUB_TOKEN")
    repository = os.getenv("GITHUB_REPOSITORY")
    if not token or not repository:
        logging.error("Cannot chain scanner run: GITHUB_TOKEN or GITHUB_REPOSITORY is missing.")
        return False
    url = f"https://api.github.com/repos/{repository}/actions/workflows/scanner.yml/dispatches"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    for attempt in range(5):
        try:
            async with session.post(
                url, json={"ref": "main"}, headers=headers,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as response:
                if response.status in (201, 204):
                    logging.info("Next continuous scanner run dispatched.")
                    return True
                body = await response.text()
                raise RuntimeError(f"GitHub dispatch HTTP {response.status}: {body[:300]}")
        except Exception as exc:
            logging.warning("Scanner successor dispatch attempt %d/5 failed: %s", attempt + 1, exc)
            if attempt < 4:
                await asyncio.sleep(min(30, 2 ** (attempt + 1)))
    logging.error("Scanner successor was not dispatched; guardian will recover it.")
    return False


def tehran_now():
    return datetime.now(timezone.utc).astimezone(TEHRAN).strftime("%Y-%m-%d %H:%M:%S")


async def main():
    connector = aiohttp.TCPConnector(limit=WORKERS)
    runtime = max(60, int(os.getenv("SCAN_RUNTIME_SECONDS", "210")))
    deadline = time.monotonic() + runtime
    async with aiohttp.ClientSession(connector=connector) as session:
        symbols = await instruments(session)
        logging.info("Loaded %d active PF futures contracts", len(symbols))
        state = load_state()
        # Telegram polling is owned by the independent long-poll listener workflow.
        # The scanner only publishes snapshots and signal reports; it never competes for getUpdates.
        sem = asyncio.Semaphore(WORKERS)
        cycle = 0
        last_top10_publish = 0.0
        last_state_publish = 0.0
        last_top10_signature = None
        while time.monotonic() < deadline:
            cycle += 1
            # The active PF futures universe is loaded once above; every symbol is scanned each cycle.
            logging.info("Cycle %d: scanning all %d active PF futures contracts for 1h crosses", cycle, len(symbols))
            market_prices = await current_market_prices(session)
            logging.info("Received live prices for %d/%d PF contracts", len(market_prices), len(symbols))
            ratings = await fetch_local_technical_ratings(session, symbols, candles, closed_candles, sem, timeframes=("1h",))
            rating_ok = sum(1 for x in ratings.values() if x.get("ratings", {}).get("1h") is not None)
            logging.info("Kraken local Technical Rating 1h available: %d/%d", rating_ok, len(symbols))
            btc_hourly = None
            try:
                btc_frame = await candles(session, 'PF_XBTUSD', '1h', LOOKBACK + 35)
                btc_closed = closed_candles(btc_frame, 3600)
                btc_data = indicators(btc_closed) if btc_closed is not None and len(btc_closed) >= LOOKBACK else None
                btc_hourly = build_btc_signal_context(btc_data, ratings.get('PF_XBTUSD', {}))
            except Exception as exc:
                logging.warning('BTC 1h signal context unavailable: %s', exc)
                btc_hourly = build_btc_signal_context(None, ratings.get('PF_XBTUSD', {}))
            state["filter_diagnostics"] = {}
            hourly = await asyncio.gather(*(
                scan_hourly_symbol(session, sem, s, state, market_prices, ratings) for s in symbols
            ))
            filter_summary = summarize_filter_diagnostics(state.get("filter_diagnostics", {}))
            for side in ("BUY", "SELL"):
                logging.info("1h FILTER %s: %s", side, json.dumps(filter_summary[side], ensure_ascii=False))
            # Rank the complete eligible universe once; only the first ten are displayed.
            # Former Top-10 members displaced by ranking may enter a separate signal-only reserve.
            ranked_all = rank_candidates(hourly, limit=max(1, len(hourly)))
            candidates = ranked_all[:TOP_N]
            reserve_candidates = update_top10_reserve(
                state, ranked_all, candidates
            )
            candidates = await refresh_candidate_triggers(session, sem, candidates)
            save_candidates._diagnostics = filter_summary
            save_candidates(candidates, btc_hourly, reserve_candidates=reserve_candidates)
            snapshot = load_candidates()
            snapshot_signature = "|".join(
                f"{c.get('symbol')}:{c.get('side')}:{c.get('setup_time')}:{c.get('zone_low')}:{c.get('zone_high')}"
                for c in candidates
            )
            publish_clock = time.monotonic()
            if snapshot_signature != last_top10_signature or publish_clock - last_top10_publish >= 300:
                try:
                    published = await publish_repo_json(
                        session, "top10.json", snapshot, "Refresh live top-10 scanner snapshot"
                    )
                    if published is not None:
                        last_top10_signature = snapshot_signature
                        last_top10_publish = time.monotonic()
                except Exception as exc:
                    logging.warning("Top-10 snapshot publish failed: %s", exc)
            # The latest top-10 snapshot is stored silently; the user requests its report from the Telegram button.
            signal_pool = list(candidates)
            signal_symbols = {item.get("symbol") for item in signal_pool}
            signal_pool.extend(
                item for item in reserve_candidates
                if item.get("symbol") not in signal_symbols
            )
            entries = await asyncio.gather(
                *(check_entry(session, sem, c, market_prices) for c in signal_pool)
            )
            daily_top10_symbols = {
                item.get("symbol") for item in candidates if item.get("symbol")
            }
            for entry in entries:
                if not entry:
                    continue
                # Preserve the daily Top-10 marker in the archived report metadata.
                entry["daily_top10"] = entry.get("symbol") in daily_top10_symbols
                setup_identity = entry.get("setup_time") or entry.get("rsi_cross") or entry["hour_candle"]
                key = f"{entry['symbol']}:{entry['side']}:{setup_identity}"
                if signal_already_sent(
                    state, entry["symbol"], key, entry["side"], setup_identity
                ):
                    continue
                message = format_signal_message(entry, btc_hourly)
                logging.info(message.replace("\n", " | "))
                signal_symbols = list(dict.fromkeys(
                    [x.get("symbol") for x in candidates if x.get("symbol")]
                    + [entry.get("symbol")]
                ))
                delivered = await telegram(session, message, report_menu_keyboard(signal_symbols))
                if delivered:
                    archive_signal(state, entry, key, btc_hourly)
                    state[entry["symbol"]] = key
                    save_state(state)
                    try:
                        published_state = await publish_repo_json(
                            session, "state.json", state, "Persist newly delivered scanner signal"
                        )
                        if published_state is not None:
                            state = published_state
                            save_state(state)
                            last_state_publish = time.monotonic()
                    except Exception as exc:
                        logging.warning("Signal state publish failed: %s", exc)
                    # Images are sent only when the user presses that asset's Telegram button.
            save_state(state)
            state_clock = time.monotonic()
            if state_clock - last_state_publish >= 300:
                try:
                    published_state = await publish_repo_json(
                        session, "state.json", state, "Refresh active scanner state and signal archive"
                    )
                    if published_state is not None:
                        state = published_state
                        save_state(state)
                        last_state_publish = time.monotonic()
                except Exception as exc:
                    logging.warning("Scanner state publish failed: %s", exc)
            remaining = deadline - time.monotonic()
            if remaining > 0:
                await asyncio.sleep(min(POLL_SECONDS, remaining))
        # Queue the next bounded GitHub Actions run before this runner exits.
        await dispatch_scanner_successor(session)



def aggregate_10m_candles(frame5, now=None):
    """Build complete 10m OHLCV bars from closed 5m Kraken candles."""
    if frame5 is None or frame5.empty:
        return None
    now = now or pd.Timestamp.now(tz="UTC")
    closed5 = closed_candles(frame5, 5 * 60, now)
    if closed5 is None or closed5.empty:
        return None
    grouped = closed5.resample("10min", label="left", closed="left", origin="epoch").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"),
        close_count=("close", "count"),
    )
    grouped = grouped[grouped["close_count"] == 2].drop(columns=["close_count"])
    grouped = closed_candles(grouped, 10 * 60, now)
    return grouped if grouped is not None and not grouped.empty else None


def trigger_10m(frame, side):
    """10m entry: close breaks the previous three-bar range with elevated volume and EMA alignment."""
    if frame is None or len(frame) < 30:
        return None
    d = indicators(frame).dropna(subset=["ema20", "ema9", "ema21"])
    if len(d) < 22:
        return None
    i = len(d) - 1
    prior = d.iloc[i - 3:i]
    baseline = float(d.volume.iloc[i - 20:i].mean())
    volume_ok = baseline <= 0 or d.volume.iloc[i] >= 1.2 * baseline
    if side == "BUY":
        breakout = d.close.iloc[i] > prior.high.max()
        trend = d.close.iloc[i] > d.ema20.iloc[i] and d.ema9.iloc[i] > d.ema21.iloc[i]
    else:
        breakout = d.close.iloc[i] < prior.low.min()
        trend = d.close.iloc[i] < d.ema20.iloc[i] and d.ema9.iloc[i] < d.ema21.iloc[i]
    if breakout and trend and volume_ok:
        return d.index[i].isoformat()
    return None



def trigger_5m(frame, side, now=None):
    """5m trigger: MACD histogram-tip slope only."""
    return trigger_5m_filter_status(frame, side, now).get("trigger")


def trigger_15m_filter_status(frame, side, now=None):
    """15m trigger: exactly six closed MACD-histogram bars; V / inverted-V only."""
    status = {"data_ok": False, "histogram_pass": False, "trigger": None}
    if frame is None or side not in ("BUY", "SELL"):
        return status
    closed = closed_candles(frame, 15 * 60, now)
    if closed is None or len(closed) < 6:
        return status
    recent = macd_histogram_only(closed).iloc[-6:]
    if len(recent) != 6 or "macd_hist" not in recent:
        return status
    try:
        values = recent["macd_hist"].to_numpy(dtype=float)
    except (TypeError, ValueError):
        return status
    if not np.isfinite(values).all():
        return status
    status["data_ok"] = True
    status["histogram_pass"] = bool(histogram_pivot_confirmation(values, side))
    if status["histogram_pass"]:
        status["trigger"] = recent.index[-1].isoformat()
    return status


def trigger_5m_filter_status(frame, side, now=None):
    """5m trigger: direction of the line joining the last two closed MACD histogram tips."""
    status = {"data_ok": False, "histogram_pass": False, "trigger": None}
    if frame is None or side not in ("BUY", "SELL"):
        return status
    closed = closed_candles(frame, 5 * 60, now)
    if closed is None or len(closed) < 2:
        return status
    recent = macd_histogram_only(closed)
    if "macd_hist" not in recent:
        return status
    recent = recent.iloc[-2:]
    if len(recent) != 2:
        return status
    try:
        values = recent["macd_hist"].to_numpy(dtype=float)
    except (TypeError, ValueError):
        return status
    if not np.isfinite(values).all():
        return status
    status["data_ok"] = True
    status["histogram_pass"] = bool(histogram_tip_slope_matches_side(values, side))
    if status["histogram_pass"]:
        status["trigger"] = recent.index[-1].isoformat()
    return status


def summarize_trigger_filter_diagnostics(candidates):
    """Count only data availability and MACD histogram trigger outcomes."""
    summary = {}
    for side in ("BUY", "SELL"):
        rows = [x for x in (candidates or []) if isinstance(x, dict) and x.get("side") == side]
        fifteen = [x for x in rows if x.get("trigger_15m_data_ok")]
        fifteen_hist = [x for x in fifteen if x.get("trigger_15m_histogram_pass")]
        five_reached = [x for x in rows if x.get("trigger_5m_evaluated", x.get("trigger_15m_pass"))]
        five_data = [x for x in five_reached if x.get("trigger_5m_data_ok")]
        five_hist = [x for x in five_data if x.get("trigger_5m_histogram_pass")]
        summary[side] = {
            "basket_input": len(rows),
            "15m_data_pass": len(fifteen), "15m_data_fail": len(rows) - len(fifteen),
            "15m_histogram_pass": len(fifteen_hist), "15m_histogram_fail": len(fifteen) - len(fifteen_hist),
            "15m_final_pass": sum(bool(x.get("trigger_15m_pass")) for x in rows),
            "5m_input": len(five_reached), "5m_not_reached": len(rows) - len(five_reached),
            "5m_data_pass": len(five_data), "5m_data_fail": len(five_reached) - len(five_data),
            "5m_histogram_pass": len(five_hist), "5m_histogram_fail": len(five_data) - len(five_hist),
            "5m_final_pass": sum(bool(x.get("trigger_5m_pass")) for x in rows),
        }
    return summary


async def refresh_candidate_triggers(session, sem, candidates, state=None):
    """Record each 15m event once; monitor only the 5m MACD slope for two hours."""
    state = state if isinstance(state, dict) else {}
    now_utc = pd.Timestamp.now(tz="UTC")
    events = state.setdefault("trigger_15m_events", {})
    if not isinstance(events, dict):
        events = {}
    # Keep the first confirmation timestamp for this immutable setup even
    # after expiry; otherwise a still-visible 15m pattern could reopen a fresh
    # two-hour window on every scan cycle without a new setup.
    now_utc = pd.Timestamp.now(tz="UTC")
    # Keep expired confirmations long enough to prevent a persistent pattern
    # from reopening its window, but discard stale setup history after 48h.
    retained = {}
    for key, stamp in events.items():
        parsed = pd.to_datetime(stamp, utc=True, errors="coerce")
        if not pd.isna(parsed) and 0 <= (now_utc - parsed).total_seconds() < 48 * 3600:
            retained[key] = stamp
    events = retained
    state["trigger_15m_events"] = events
    async def one(candidate):
        symbol, side = candidate["symbol"], candidate["side"]
        async with sem:
            try:
                frame15 = await candles(session, symbol, "15m", 100)
                now = pd.Timestamp.now(tz="UTC")
                diag15 = trigger_15m_filter_status(frame15, side, now)
                current_t15 = trigger_15m(frame15, side, now=now)
                event_key = trigger_15m_event_key(candidate)
                confirmed_at = events.get(event_key) if event_key else None
                # Keep an expired event as a tombstone for this setup so a
                # still-visible 15m pattern cannot restart the two-hour clock.
                if current_t15 and not confirmed_at:
                    confirmed_at = now.isoformat()
                    if event_key:
                        events[event_key] = confirmed_at
                active_window = trigger_15m_event_active(confirmed_at, now)
                t5 = None
                diag5 = {"data_ok": False, "histogram_pass": False}
                five_evaluated = bool(active_window)
                if active_window:
                    frame5 = await candles(session, symbol, "5m", 100)
                    now5 = pd.Timestamp.now(tz="UTC")
                    diag5 = trigger_5m_filter_status(frame5, side, now5)
                    t5 = trigger_5m(frame5, side, now=now5)
                candidate.update({
                    "trigger_15m": confirmed_at if active_window else None,
                    "trigger_15m_confirmed_at": confirmed_at if active_window else None,
                    "trigger_15m_expires_at": (
                        (pd.to_datetime(confirmed_at, utc=True) + pd.Timedelta(seconds=TRIGGER_5M_WINDOW_SECONDS)).isoformat()
                        if active_window else None
                    ),
                    "trigger_5m": t5, "trigger_15m_pass": bool(active_window),
                    "trigger_5m_pass": bool(t5),
                    "trigger_15m_data_ok": diag15["data_ok"],
                    "trigger_15m_histogram_pass": diag15["histogram_pass"],
                    "trigger_5m_evaluated": five_evaluated,
                    "trigger_5m_data_ok": diag5["data_ok"],
                    "trigger_5m_histogram_pass": diag5["histogram_pass"],
                })
            except Exception as exc:
                logging.warning("Top-10 trigger status %s: %s", symbol, exc)
                candidate.update({
                    "trigger_15m": None, "trigger_5m": None,
                    "trigger_15m_pass": False, "trigger_5m_pass": False,
                    "trigger_15m_data_ok": False, "trigger_15m_histogram_pass": False, "trigger_5m_evaluated": False,
                    "trigger_5m_data_ok": False, "trigger_5m_histogram_pass": False,                })
        return candidate
    return await asyncio.gather(*(one(c) for c in candidates))



def build_signal_basket(candidates, reserve_candidates):
    """Return only the current Top-10 plus eligible reserve setups, without duplicates."""
    basket = []
    seen = set()
    for item in list(candidates or []) + list(reserve_candidates or []):
        if (
            not isinstance(item, dict)
            or not candidate_report_eligible(item)
            or not candidate_signal_window_active(item)
        ):
            continue
        symbol = item.get("symbol")
        if not isinstance(symbol, str) or not symbol.startswith("PF_") or symbol in seen:
            continue
        seen.add(symbol)
        basket.append(item)
    return basket


def trigger_mark(value):
    return "✓" if value else "✗"


def _percentile_scores(values, higher_is_better):
    """Map a metric to 0..100 percentile scores; tied values share their average rank."""
    count = len(values)
    if count <= 1:
        return [100.0] * count
    order = sorted(range(count), key=lambda i: values[i], reverse=higher_is_better)
    scores = [0.0] * count
    position = 0
    while position < count:
        end = position + 1
        value = values[order[position]]
        while end < count and values[order[end]] == value:
            end += 1
        average_rank = (position + end - 1) / 2.0
        score = 100.0 - 100.0 * average_rank / (count - 1)
        for offset in range(position, end):
            scores[order[offset]] = score
        position = end
    return scores



def rsi_position_matches_side(item):
    """Fail closed unless the latest closed 1h RSI lines agree with the setup side."""
    try:
        value = float(item["rsi_value"])
        signal = float(item["rsi_signal"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return False
    if not (np.isfinite(value) and np.isfinite(signal)):
        return False
    if side == "BUY":
        return value > signal
    if side == "SELL":
        return value < signal
    return False


def macd_position_matches_side(item):
    """Require only the connected last-two histogram-tip slope to match BUY/SELL."""
    side = item.get("side")
    try:
        slope = float(item.get("macd_setup_hist_slope", item.get("macd_hist_slope")))
    except (KeyError, TypeError, ValueError):
        return False
    if not np.isfinite(slope) or slope == 0:
        return False
    return slope > 0 if side == "BUY" else slope < 0 if side == "SELL" else False


def hourly_fatigue_allows_candidate(report):
    """Only a positively confirmed healthy 1h fatigue state may pass selection or signal checks."""
    return isinstance(report, dict) and report.get("status") == "healthy"


def hourly_box_reentry_matches_side(setup, hourly):
    """At the 1h box revisit, require live RSI ordering and the latest two histogram tips to align."""
    if not isinstance(setup, dict) or hourly is None or len(hourly) < 2:
        return False
    side = setup.get("side")
    if side not in ("BUY", "SELL") or "macd_hist" not in hourly:
        return False
    if not histogram_tip_slope_matches_side(hourly["macd_hist"].iloc[-2:].to_numpy(), side):
        return False
    live = indicator_line_snapshot(hourly)
    return rsi_position_matches_side({**setup, **live})


def rsi_cross_axis_matches_side(item):
    """Validate RSI/candle axis evidence; >10% directional movers waive only LogReg slope alignment."""
    try:
        rsi = float(item["rsi_cross_rsi"])
        slope = float(item["logreg_slope_pct"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return False
    if not np.isfinite(slope):
        return False
    rsi_ok = np.isfinite(rsi) and (rsi < 50 if side == "BUY" else rsi > 50 if side == "SELL" else False)
    candle_ok = False
    try:
        close, mid = float(item["price"]), float(item["lr_mid"])
        if np.isfinite(close) and np.isfinite(mid):
            candle_ok = close < mid if side == "BUY" else close > mid if side == "SELL" else False
    except (KeyError, TypeError, ValueError):
        pass
    if not (rsi_ok or candle_ok):
        return False
    if is_priority_48h_candidate(item):
        return True
    return slope > 0 if side == "BUY" else slope < 0 if side == "SELL" else False

def macd_cross_matches_side(item):
    """Validate the immutable MACD cross direction and its location relative to zero."""
    try:
        value = float(item["macd_cross_value"])
        signal = float(item["macd_cross_signal"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return False
    if not item.get("macd_cross") or not (np.isfinite(value) and np.isfinite(signal)):
        return False
    if side == "BUY":
        return value > signal and value < 0 and signal < 0
    if side == "SELL":
        return value < signal and value > 0 and signal > 0
    return False


def oscillator_positions_match_side(item):
    return rsi_position_matches_side(item) and macd_position_matches_side(item)


def candidate_report_eligible(item):
    """Keep all original setup gates; only matching >10% 48h movers waive LogReg slope direction."""
    if not isinstance(item, dict) or item.get("side") not in ("BUY", "SELL"):
        return False
    rsi_discovery_fields = (
        "rsi_cross_price", "rsi_cross_lr_mid", "rsi_cross_rsi",
        "rsi_cross_signal", "logreg_slope_pct", "zone_low", "zone_high",
    )
    if any(item.get(field) is None for field in rsi_discovery_fields):
        return oscillator_positions_match_side(item)
    try:
        slope = float(item.get("logreg_slope_pct"))
        low, high = float(item.get("zone_low")), float(item.get("zone_high"))
    except (TypeError, ValueError):
        return False
    if not (np.isfinite(slope) and np.isfinite(low) and np.isfinite(high) and low > 0 and high > low):
        return False
    if not is_priority_48h_candidate(item):
        if item["side"] == "BUY" and slope <= 0:
            return False
        if item["side"] == "SELL" and slope >= 0:
            return False
    return rsi_cross_axis_matches_side(item) and macd_position_matches_side(item)

def macd_position_description(item):
    side = item.get("side")
    try:
        slope = float(item.get("macd_setup_hist_slope", item.get("macd_hist_slope")))
    except (KeyError, TypeError, ValueError):
        return "تأیید MACD نامشخص"
    if not np.isfinite(slope) or slope == 0:
        return "شیب خط اتصال دو نوک آخر هیستوگرام نامشخص یا صفر"
    histogram_text = "صعودی" if slope > 0 else "نزولی"
    aligned = (slope > 0 if side == "BUY" else slope < 0 if side == "SELL" else False)
    return f"شیب خط اتصال دو نوک آخر هیستوگرام {histogram_text} ({'همسو' if aligned else 'خلاف جهت'} {side})"


def rsi_position_description(item):
    """Build the displayed RSI relationship from numeric values, never stale text fields."""
    try:
        value = float(item["rsi_value"])
        signal = float(item["rsi_signal"])
        side = item.get("side")
    except (KeyError, TypeError, ValueError):
        return "موقعیت RSI نامشخص"
    if not np.isfinite(value) or not np.isfinite(signal):
        return "موقعیت RSI نامشخص"
    relation = "RSI بالاتر از Signal" if value > signal else (
        "RSI پایین‌تر از Signal" if value < signal else "RSI برابر Signal"
    )
    if side in ("BUY", "SELL"):
        aligned = (value > signal) if side == "BUY" else (value < signal)
        return f"{relation} ({'همسو' if aligned else 'خلاف جهت'} {side})"
    return relation



def top10_membership_for_setup(state, setup):
    """Find the persistent first-Top-10 clock for this exact setup identity."""
    if not isinstance(state, dict) or not isinstance(setup, dict):
        return None
    symbol, side, setup_time = setup.get("symbol"), setup.get("side"), setup.get("setup_time")
    for item in list(state.get("top10_members", []) or []) + list(state.get("top10_reserve", []) or []):
        if (
            isinstance(item, dict)
            and item.get("symbol") == symbol
            and item.get("side") == side
            and item.get("setup_time") == setup_time
        ):
            return item
    return None


def candidate_signal_window_active(candidate, now=None):
    """A signal window lasts three hours from first Top-10 entry or stage-two box return."""
    if not isinstance(candidate, dict):
        return False
    phase = candidate.get("lifecycle_phase")
    if phase in ("awaiting_top10", "stage2_waiting"):
        return False
    if phase == "stage2":
        start = candidate.get("reentry_at")
    elif phase == "initial":
        start = candidate.get("last_top10_at")
    else:
        start = candidate.get("reentry_at") or candidate.get("last_top10_at")
        if not start:
            return bool(candidate.get("signal_window_active", True))
    return bool(start) and setup_timestamp_age_hours(start, now) < 3.0


def update_top10_reserve(state, ranked_all, current_top10, now=None):
    """Preserve displaced setups and their original three-hour / stage-two clocks."""
    now_value = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if now_value.tzinfo is None:
        now_value = now_value.tz_localize("UTC")
    now_value = now_value.tz_convert("UTC")
    now_text = now_value.isoformat()

    def same_setup(left, right):
        return (
            isinstance(left, dict) and isinstance(right, dict)
            and left.get("symbol") == right.get("symbol")
            and left.get("side") == right.get("side")
            and left.get("setup_time") == right.get("setup_time")
        )

    def timestamp(value):
        try:
            if value is None:
                return None
            parsed = pd.Timestamp(value)
            if pd.isna(parsed):
                return None
            if parsed.tzinfo is None:
                parsed = parsed.tz_localize("UTC")
            return parsed.tz_convert("UTC")
        except (TypeError, ValueError, OverflowError):
            return None

    def first_valid_timestamp(*values):
        for value in values:
            parsed = timestamp(value)
            if parsed is not None:
                return parsed
        return None

    def attach_lifecycle(item, previous=None):
        previous = previous if isinstance(previous, dict) else {}
        first_top10 = first_valid_timestamp(
            previous.get("last_top10_at"), item.get("last_top10_at")
        )
        if first_top10 is None:
            first_top10 = now_value
        reentry_at = first_valid_timestamp(
            previous.get("reentry_at"), item.get("reentry_at")
        )
        if reentry_at is not None and (now_value - reentry_at).total_seconds() >= 3 * 3600:
            reentry_at = None
        initial_active = (now_value - first_top10).total_seconds() < 3 * 3600
        stage2_active = (
            not initial_active and reentry_at is not None
            and (now_value - reentry_at).total_seconds() < 3 * 3600
        )
        phase = "initial" if initial_active else "stage2" if stage2_active else "stage2_waiting"
        item.update({
            "last_top10_at": first_top10.isoformat(),
            "reentry_at": reentry_at.isoformat() if reentry_at is not None else None,
            "stage2_last_in_zone": previous.get(
                "stage2_last_in_zone", item.get("stage2_last_in_zone", item.get("in_zone"))
            ),
            "stage2_return_seen": bool(previous.get(
                "stage2_return_seen", item.get("stage2_return_seen", False)
            )),
            "lifecycle_phase": phase,
            "signal_window_active": initial_active or stage2_active,
            "signal_window_start_at": (
                reentry_at.isoformat() if stage2_active
                else first_top10.isoformat() if initial_active else None
            ),
        })
        return item

    ranked_by_symbol = {
        item.get("symbol"): item for item in ranked_all
        if isinstance(item, dict) and item.get("symbol")
    }
    current_by_symbol = {
        item.get("symbol"): item for item in current_top10
        if isinstance(item, dict) and item.get("symbol")
    }
    previous_main = state.get("top10_members", [])
    previous_reserve = state.get("top10_reserve", [])
    previous_by_symbol = {
        item.get("symbol"): item for item in list(previous_main) + list(previous_reserve)
        if isinstance(item, dict) and item.get("symbol")
    }

    reserve_by_symbol = {}
    active_setups = state.get("active_setups", {})
    for previous in list(previous_main) + list(previous_reserve):
        if not isinstance(previous, dict):
            continue
        symbol = previous.get("symbol")
        if not symbol or symbol in current_by_symbol:
            continue
        latest = ranked_by_symbol.get(symbol)
        if latest is None:
            active = active_setups.get(symbol) if isinstance(active_setups, dict) else None
            if (
                isinstance(active, dict) and active.get("eligible")
                and same_setup(previous, active)
            ):
                latest = {**previous, **active, "symbol": symbol}
        if not latest or not same_setup(previous, latest):
            continue
        first_top10 = first_valid_timestamp(
            previous.get("last_top10_at"), latest.get("last_top10_at")
        )
        if first_top10 is None:
            continue
        reserve_item = attach_lifecycle(
            {**latest, "displaced_at": previous.get("displaced_at") or now_text},
            previous,
        )
        reserve_by_symbol[symbol] = reserve_item

    next_members = []
    for item in current_top10:
        symbol = item.get("symbol")
        previous = previous_by_symbol.get(symbol, {})
        if not same_setup(previous, item):
            previous = {}
        attach_lifecycle(item, previous)
        next_members.append({
            "symbol": symbol,
            "side": item.get("side"),
            "setup_time": item.get("setup_time"),
            "last_top10_at": item.get("last_top10_at"),
            "reentry_at": item.get("reentry_at"),
            "stage2_last_in_zone": item.get("stage2_last_in_zone"),
            "stage2_return_seen": item.get("stage2_return_seen", False),
        })

    reserve = sorted(
        reserve_by_symbol.values(),
        key=lambda item: item.get("last_top10_at") or "",
    )
    state["top10_members"] = next_members
    state["top10_reserve"] = reserve
    return reserve


def rank_candidates(items, limit=TOP_N):
    """Rank eligible candidates: 50% 24h-extreme proximity, 30% 1h ER, 20% 1h ADX."""
    valid = []
    for item in items:
        if not item or not candidate_report_eligible(item):
            continue
        distance = item.get("distance_from_24h_extreme_pct")
        if distance is None:
            distance = item.get("distance_from_day_low_pct")
        try:
            distance = float(distance)
            slope_strength = float(item.get("rank_score", 0) or 0)
        except (TypeError, ValueError):
            continue
        if (not np.isfinite(distance) or distance < 0 or not np.isfinite(slope_strength)
                or slope_strength < 0 or (slope_strength == 0 and not is_priority_48h_candidate(item))):
            continue
        item["distance_from_24h_extreme_pct"] = distance
        valid.append(item)
    if not valid:
        return []

    proximity_scores = _percentile_scores(
        [float(x["distance_from_24h_extreme_pct"]) for x in valid],
        higher_is_better=False,
    )
    slope_scores = _percentile_scores(
        [float(x["rank_score"]) for x in valid],
        higher_is_better=True,
    )

    def metric_percentiles(field):
        available = []
        indices = []
        for index, item in enumerate(valid):
            try:
                value = float(item.get(field))
            except (TypeError, ValueError):
                continue
            if np.isfinite(value):
                indices.append(index)
                available.append(value)
        # Missing metrics are neutral, not an accidental ranking advantage.
        scores = [50.0] * len(valid)
        if available:
            ranked_scores = _percentile_scores(available, higher_is_better=True)
            for index, score in zip(indices, ranked_scores):
                scores[index] = score
        return scores

    er_scores = metric_percentiles("er_1h")
    adx_scores = metric_percentiles("adx_1h")
    for item, proximity, slope, er, adx in zip(
        valid, proximity_scores, slope_scores, er_scores, adx_scores
    ):
        item["proximity_score"] = proximity
        item["slope_score"] = slope  # diagnostic only; no longer contributes to ranking
        item["er_score"] = er
        item["adx_score"] = adx
        item["average_score"] = proximity * 0.50 + er * 0.30 + adx * 0.20

    ranked = sorted(
        valid,
        key=lambda x: (
            is_priority_48h_candidate(x),
            abs(float(x.get("priority_48h_change_pct") or 0.0)),
            float(x["average_score"]),
        ),
        reverse=True,
    )[:limit]
    for rank, item in enumerate(ranked, 1):
        item["rank"] = rank
    return ranked
async def get_json(session, url, params=None):
    async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=20)) as response:
        response.raise_for_status()
        return await response.json()


async def instruments(session):
    data = await get_json(session, BASE + "/derivatives/api/v3/instruments")
    return sorted({
        item.get("symbol") for item in data.get("instruments", [])
        if item.get("symbol", "").startswith("PF_")
        and item.get("tradeable", True)
        and item.get("suspended", False) is False
    })


def ticker_market_price(ticker, now=None):
    """Use a fresh last fill; fall back to the live bid/ask midpoint or mark price."""
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    last = pd.to_numeric(ticker.get("last"), errors="coerce")
    stamp = pd.to_datetime(ticker.get("lastTime"), utc=True, errors="coerce")
    if pd.notna(last) and float(last) > 0 and pd.notna(stamp):
        age = (now.tz_convert("UTC") - stamp).total_seconds()
        if -30 <= age <= 120:
            return float(last)
    bid = pd.to_numeric(ticker.get("bid"), errors="coerce")
    ask = pd.to_numeric(ticker.get("ask"), errors="coerce")
    if pd.notna(bid) and pd.notna(ask) and 0 < float(bid) <= float(ask):
        return (float(bid) + float(ask)) / 2.0
    mark = pd.to_numeric(ticker.get("markPrice"), errors="coerce")
    return float(mark) if pd.notna(mark) and float(mark) > 0 else None


async def current_market_prices(session):
    """Fetch one batch of live Kraken Futures prices for all PF contracts."""
    try:
        data = await get_json(session, BASE + "/derivatives/api/v3/tickers")
    except Exception as exc:
        logging.warning("Live ticker snapshot unavailable: %s", exc)
        return {}
    prices = {}
    for ticker in data.get("tickers", []):
        symbol = str(ticker.get("symbol") or "").upper()
        if not symbol.startswith("PF_"):
            continue
        price = ticker_market_price(ticker)
        if price is not None:
            prices[symbol] = price
    return prices


async def candles(session, symbol, timeframe, count):
    data = await get_json(
        session, f"{BASE}/api/charts/v1/trade/{symbol}/{timeframe}", {"count": count}
    )
    rows = data.get("candles", [])
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    df = df.set_index("time").sort_index()
    for col in ("open", "high", "low", "close", "volume"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["close"])


async def telegram(session, message, reply_markup=None):
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:
        logging.warning("Telegram secrets are not configured; message not delivered.")
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": chat, "text": message}
    # Inline controls are attached to this message, so the latest bot message owns the buttons.
    payload["reply_markup"] = reply_markup or report_menu_keyboard()
    # Telegram can reset transient connections; never let a report outage stop Kraken scanning.
    for attempt in range(1, 4):
        try:
            async with session.post(url, json=payload, timeout=20) as response:
                response.raise_for_status()
                result = await response.json()
                if not result.get("ok"):
                    logging.warning("Telegram rejected message: %s", result)
                    return False
                return True
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            logging.warning("Telegram send attempt %d/3 failed: %s", attempt, exc)
            if attempt < 3:
                await asyncio.sleep(attempt)
    return False


def load_state():
    try:
        state = json.loads(STATE.read_text())
        if not isinstance(state, dict):
            return {}
    except (OSError, ValueError):
        return {}
    # Migrate historical delivered-signal identities to the original 1h setup
    # timestamp. This keeps deduplication intact even after the archive is cleared.
    stable_keys = set(state.get("sent_setup_keys", []))
    for item in state.get("saved_signals", []):
        if not isinstance(item, dict):
            continue
        stamp = item.get("setup_time") or item.get("rsi_cross")
        if item.get("symbol") and item.get("side") and stamp:
            stable_keys.add(f"{item['symbol']}:{item['side']}:{stamp}")
    state["sent_setup_keys"] = sorted(stable_keys)
    return state


def save_state(state):
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2))


def save_candidates(candidates, btc_context=None, reserve_candidates=None):
    # Last persistence boundary: never write a row whose current RSI ordering
    # contradicts its BUY/SELL direction (including old in-memory rows).
    valid = [
        item for item in candidates
        if isinstance(item, dict) and candidate_report_eligible(item)
    ]
    reserve = [
        item for item in (reserve_candidates or [])
        if isinstance(item, dict) and candidate_report_eligible(item)
    ]
    snapshot = {"updated_at_tehran": tehran_now(), "count": len(valid), "candidates": valid,
                "reserve_count": len(reserve), "reserve_candidates": reserve,
                "filter_diagnostics": getattr(save_candidates, "_diagnostics", {}),
                "trigger_filter_diagnostics": getattr(save_candidates, "_trigger_filter_diagnostics", {}),
                "btc_context": btc_context or {}}
    CANDIDATES_FILE.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2))


def load_candidates():
    try:
        data = json.loads(CANDIDATES_FILE.read_text())
        if isinstance(data, list):
            snapshot = {"updated_at_tehran": "نامشخص", "candidates": data}
        else:
            snapshot = data if isinstance(data, dict) else {"candidates": []}
        # Telegram reports must never expose stale/legacy rows whose RSI ordering
        # is missing or now conflicts with their BUY/SELL direction.
        snapshot["candidates"] = [
            item for item in snapshot.get("candidates", [])
            if isinstance(item, dict) and candidate_report_eligible(item)
        ]
        snapshot["count"] = len(snapshot["candidates"])
        snapshot["reserve_candidates"] = [
            item for item in snapshot.get("reserve_candidates", [])
            if isinstance(item, dict) and candidate_report_eligible(item)
        ]
        snapshot["reserve_count"] = len(snapshot["reserve_candidates"])
        return snapshot
    except (OSError, ValueError):
        return {"candidates": []}


def merge_persisted_state(local, remote):
    """Merge scanner state with listener updates without undoing a user archive clear."""
    merged = {**remote, **local}
    local_clear = local.get("saved_signals_cleared_at")
    remote_clear = remote.get("saved_signals_cleared_at")
    clear_at = max((x for x in (local_clear, remote_clear) if x), default=None)
    local_was_cleared = bool(remote_clear and (not local_clear or remote_clear > local_clear))

    if local_was_cleared:
        signals = list(remote.get("saved_signals", [])) + [
            item for item in local.get("saved_signals", [])
            if item.get("created_at_utc") and item["created_at_utc"] > remote_clear
        ]
    else:
        signals = list(remote.get("saved_signals", [])) + list(local.get("saved_signals", []))
        if clear_at:            signals = [
                item for item in signals
                if item.get("created_at_utc") and item["created_at_utc"] > clear_at
            ]
    unique = {}
    for item in signals:
        key = item.get("signal_key")
        if key:
            unique[key] = item
    merged["saved_signals"] = list(unique.values())
    merged["saved_signals_cleared_at"] = clear_at
    merged["sent_signal_keys"] = sorted(
        set(remote.get("sent_signal_keys", [])) | set(local.get("sent_signal_keys", []))
    )
    stable_keys = set(remote.get("sent_setup_keys", [])) | set(local.get("sent_setup_keys", []))
    for item in merged.get("saved_signals", []):
        if isinstance(item, dict):
            stamp = item.get("setup_time") or item.get("rsi_cross")
            if item.get("symbol") and item.get("side") and stamp:
                stable_keys.add(f"{item['symbol']}:{item['side']}:{stamp}")
    merged["sent_setup_keys"] = sorted(stable_keys)
    if remote.get("telegram_offset") is not None or local.get("telegram_offset") is not None:
        merged["telegram_offset"] = max(            int(remote.get("telegram_offset", 0) or 0),
            int(local.get("telegram_offset", 0) or 0),
        )
    return merged


async def publish_repo_json(session, path, value, message):
    """Persist live snapshots/state to main through the GitHub contents API."""
    token = os.getenv("GITHUB_TOKEN")
    repository = os.getenv("GITHUB_REPOSITORY")
    if not token or not repository:
        logging.warning("Cannot publish %s: GitHub token/repository is missing", path)
        return None
    url = f"https://api.github.com/repos/{repository}/contents/{path}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    for attempt in range(4):
        async with session.get(url, headers=headers, params={"ref": "main"},
                               timeout=aiohttp.ClientTimeout(total=30)) as response:
            if response.status == 404:
                current = None
            else:
                response.raise_for_status()
                current = await response.json()

        outgoing = value
        if path == "state.json" and current:
            try:
                remote_raw = base64.b64decode(current.get("content", "")).decode("utf-8")
                remote_state = json.loads(remote_raw) if remote_raw else {}
            except (ValueError, json.JSONDecodeError):
                remote_state = {}
            outgoing = merge_persisted_state(value, remote_state)

        encoded = base64.b64encode(
            json.dumps(outgoing, ensure_ascii=False, indent=2).encode("utf-8")
        ).decode("ascii")
        payload = {"message": message, "content": encoded, "branch": "main"}
        if current and current.get("sha"):
            payload["sha"] = current["sha"]
        async with session.put(url, headers=headers, json=payload,
                               timeout=aiohttp.ClientTimeout(total=30)) as response:
            if response.status in (409, 422):
                if attempt < 3:
                    await asyncio.sleep(1 + attempt)
                    continue
                raise RuntimeError(f"GitHub write conflict for {path}")
            response.raise_for_status()
            await response.json()
            return outgoing
    return None


def report_menu_keyboard(symbols=None, market_window=None):
    """NEXUS-style inline controls: each asset opens its saved details and chart on demand."""
    symbols = list(dict.fromkeys(str(s) for s in (symbols or []) if str(s).startswith("PF_")))
    rows = []
    for i in range(0, len(symbols), 2):
        rows.append([
            {"text": f"📈 ارز | {s.replace('PF_', '')}", "callback_data": f"asset|{s}"}
            for s in symbols[i:i+2]
        ])
    rows.append([
        {"text": "₿ آخرین وضعیت بیت‌کوین", "callback_data": "report|btc"},
        {"text": "🟡 آخرین وضعیت طلا XAUT", "callback_data": "report|xaut"},
    ])
    rows.append([
        {"text": "🏆 ده ارز برتر", "callback_data": "report|top10"},
        {"text": "🧪 گزارش فیلترهای اسکن", "callback_data": "report|filters"},
    ])
    rows.append([{"text": "🧺 ارزهای سبد (برتر + رزرو)", "callback_data": "report|basket"}])
    rows.append([{"text": "🗂 سیگنال‌های ذخیره‌شده", "callback_data": "report|signals"}])
    rows.append([{"text": "🧹 پاک کردن سیگنال‌های ذخیره‌شده", "callback_data": "report|clear"}])
    return {"inline_keyboard": rows}


def format_filter_report(snapshot):
    """Show hourly and sequential trigger filter counts for BUY and SELL."""
    diagnostics = snapshot.get("filter_diagnostics", {})
    lines = [
        "🧪 گزارش فیلترهای اسکن یک‌ساعته",
        f"آخرین چرخه: {snapshot.get('updated_at_tehran', 'نامشخص')} تهران",
        f"تعداد ارزهای دارای جهت LogReg: {sum(int(v.get('logreg_direction', 0)) for v in diagnostics.values() if isinstance(v, dict))}",
        "اعداد هر جهت مستقل هستند؛ هر مرحله تعداد عبور/رد/داده نامشخص را نشان می‌دهد.",
    ]
    for side, title in (("BUY", "🟢 BUY | شیب مثبت LogReg"), ("SELL", "🔴 SELL | شیب منفی LogReg")):
        x = diagnostics.get(side, {})
        lines.extend([
            "",
            f"{title}",
            f"ارزهای دارای این جهت: {x.get('logreg_direction', 0)}",
            f"RSI آخرین کندل همسو: {x.get('rsi_position_aligned', 0)} | مخالف: {x.get('rsi_position_opposed', 0)} | نامشخص: {x.get('rsi_position_unknown', 0)}",
            f"شرط دو موقعیت RSI در چهار کندل و وضعیت نهایی: قبول {x.get('rsi_cross_formed', 0)} | رد {x.get('rsi_cross_not_formed', 0)} | نامشخص {x.get('rsi_cross_unknown', 0)}",
            f"عبور از مرحله RSI: {x.get('rsi_passed', 0)}",
            f"مرحله دوم MACD (فقط روی قبول‌شده‌های RSI) — همسو: {x.get('macd_aligned', 0)} | مخالف: {x.get('macd_opposed', 0)} | نامشخص: {x.get('macd_unknown', 0)}",
            f"Technical Rating همسو: {x.get('technical_rating_aligned', 0)} | مخالف: {x.get('technical_rating_opposed', 0)} | نامشخص: {x.get('technical_rating_unknown', 0)}",
            f"عبور از تمام فیلترهای 1h: {x.get('all_oscillator_filters_pass', 0)}",
        ])
    trigger_diagnostics = snapshot.get("trigger_filter_diagnostics", {})
    lines.extend(["", "⏱ آمار ترتیبی تریگرها | ۱۵m سپس ۵m"])
    for side, title in (("BUY", "🟢 BUY"), ("SELL", "🔴 SELL")):
        x = trigger_diagnostics.get(side, {})
        lines.extend([
            "", title,
            f"ورودی سبد: {x.get('basket_input', 0)}",
            f"۱۵m | داده معتبر: {x.get('15m_data_pass', 0)} | رد داده: {x.get('15m_data_fail', 0)}",
            f"۱۵m | عبور هیستوگرام MACD: {x.get('15m_histogram_pass', 0)} | رد: {x.get('15m_histogram_fail', 0)}",
            f"۵m | ورودی پس از عبور ۱۵m: {x.get('5m_input', 0)} | بررسی‌نشده: {x.get('5m_not_reached', 0)}",
            f"۵m | داده معتبر: {x.get('5m_data_pass', 0)} | رد داده: {x.get('5m_data_fail', 0)}",
            f"۵m | عبور هیستوگرام MACD: {x.get('5m_histogram_pass', 0)} | رد: {x.get('5m_histogram_fail', 0)}",
        ])
    if not diagnostics and not trigger_diagnostics:
        lines.append("\n⚠️ هنوز گزارش تشخیصی معتبری در snapshot ذخیره نشده است.")
    return "\n".join(lines)

def technical_rating_dot(value):
    """Match NEXUS SMC: green bullish, red bearish, yellow neutral, white unavailable."""
    return {"BULLISH": "🟢", "BEARISH": "🔴", "NEUTRAL": "🟡"}.get(value, "⚪")


def btc_alignment_marker(side, btc_context=None, signal=None):
    """Return two circles only when the signal side matches BTC's 1h LogReg midline slope at signal time."""
    context = btc_context if isinstance(btc_context, dict) else {}
    signal = signal if isinstance(signal, dict) else {}
    raw_slope = context.get("btc_lr_slope_pct")
    if raw_slope is None:
        raw_slope = signal.get("btc_lr_slope_pct_at_signal")
    try:
        slope = float(raw_slope)
    except (TypeError, ValueError, OverflowError):
        return ""
    if not np.isfinite(slope) or slope == 0:
        return ""
    if side == "BUY":
        return "🟢🟢 " if slope > 0 else ""
    if side == "SELL":
        return "🔴🔴 " if slope < 0 else ""
    return ""


def format_basket_report(snapshot):
    """Display the exact signal basket: current Top-10 and displaced reserve setups."""
    main = [
        item for item in snapshot.get("candidates", [])
        if isinstance(item, dict) and candidate_report_eligible(item)
    ][:TOP_N]
    reserve = [
        item for item in snapshot.get("reserve_candidates", [])
        if isinstance(item, dict) and candidate_report_eligible(item)
        and item.get("symbol") not in {x.get("symbol") for x in main}
    ]
    lines = [
        f"🧺 ارزهای سبد | آخرین به‌روزرسانی: {snapshot.get('updated_at_tehran', 'نامشخص')} تهران",
        f"ده ارز برتر: {len(main)} | ارزهای رزرو: {len(reserve)} | مجموع سبد سیگنال‌یابی: {len(main) + len(reserve)}",
        "فقط همین دو گروه برای تریگرهای ۱۵ و ۵ دقیقه و بررسی ورود استفاده می‌شوند.",
        "",
        "🏆 ده ارز برتر",
    ]
    btc_context = snapshot.get("btc_context") or {}
    for n, item in enumerate(main, 1):
        side = "🟢 BUY" if item.get("side") == "BUY" else "🔴 SELL"
        aligned = btc_alignment_marker(item.get("side"), btc_context, item)
        lines.append(
            f"{n}. {side} {aligned}{item.get('symbol')} | {_market_change_text(item)} | 15m {trigger_mark(item.get('trigger_15m_pass', bool(item.get('trigger_15m'))))} "
            f"| 5m {trigger_mark(item.get('trigger_5m_pass', bool(item.get('trigger_5m'))))}"
        )
    for item in main:
        ratings = item.get("technical_ratings_all") or {}
        lines.append("   Technical Rating: " + " | ".join(
            f"{tf} {technical_rating_dot(ratings.get(tf))}"
            for tf in ("5m", "15m", "30m", "1h", "4h", "1d")
        ))
    lines.extend(["", "🛟 ارزهای رزرو"])
    for n, item in enumerate(reserve, 1):
        side = "🟢 BUY" if item.get("side") == "BUY" else "🔴 SELL"
        aligned = btc_alignment_marker(item.get("side"), btc_context, item)
        lines.append(
            f"{n}. {side} {aligned}{item.get('symbol')} | {_market_change_text(item)} | 15m {trigger_mark(item.get('trigger_15m_pass', bool(item.get('trigger_15m'))))} "
            f"| 5m {trigger_mark(item.get('trigger_5m_pass', bool(item.get('trigger_5m'))))}"
        )
    for item in reserve:
        ratings = item.get("technical_ratings_all") or {}
        lines.append("   Technical Rating: " + " | ".join(
            f"{tf} {technical_rating_dot(ratings.get(tf))}"
            for tf in ("5m", "15m", "30m", "1h", "4h", "1d")
        ))
    if not main and not reserve:
        lines.append("سبد در آخرین چرخه خالی است؛ هیچ ارزی برای تریگرگیری انتخاب نشده است.")
    return "\n".join(lines)


def format_candidate_report(snapshot, now=None):
    candidates = [
        item for item in snapshot.get("candidates", [])
        if isinstance(item, dict) and candidate_report_eligible(item)
    ]
    lines = [f"🏆 ده ارز برتر | آخرین به‌روزرسانی: {snapshot.get('updated_at_tehran', 'نامشخص')} تهران",
             f"تعداد واجد شرایط: {len(candidates)}",
             "راهنمای دایره‌ها: 🟡 اولویت ویژه تغییر روزانه هم‌جهت بیش از ۱۰٪ در ۴۸ ساعت | 🟢 BUY | 🔴 SELL",
             format_btc_signal_context(snapshot.get("btc_context") or {}, now)]
    btc_context = snapshot.get("btc_context") or {}
    for n, x in enumerate(candidates, 1):
        priority_dot = "🟡" if is_priority_48h_candidate(x) else ""
        side = "🟢 BUY" if x.get("side") == "BUY" else "🔴 SELL"
        aligned = btc_alignment_marker(x.get("side"), btc_context, x)
        fatigue = x.get("hourly_fatigue_score")
        fatigue_text = f"{fatigue}/100" if fatigue is not None else (
            f"نامشخص ({x.get('hourly_fatigue_reason') or 'علت ثبت نشده'})"
        )
        ratings = x.get("technical_ratings_all") or {}
        rating_text = " | ".join(
            f"{tf} {technical_rating_dot(ratings.get(tf))}"
            for tf in ("5m", "15m", "30m", "1h", "4h", "1d")
        )
        lines.append(
            f"{n}. {priority_dot}{side} {aligned}{x.get('symbol', '?')} | {_market_change_text(x)} | امتیاز میانگین: {_display_number(x.get('average_score'), 1)}/100\n"
            f"خستگی 1h: {fatigue_text}\n"
            f"Technical Rating: {rating_text}\n"
            f"تریگر 15m: {trigger_mark(x.get('trigger_15m_pass', bool(x.get('trigger_15m'))))} | "
            f"تریگر 5m: {trigger_mark(x.get('trigger_5m_pass', bool(x.get('trigger_5m'))))}"
        )
    if not candidates:
        lines.append("در آخرین چرخه ارز واجد شرایطی پیدا نشد.")
    return "\n".join(lines)


def elapsed_duration(timestamp, now=None):
    if not timestamp: return 'نامشخص'
    try:
        event = pd.Timestamp(timestamp)
        event = event.tz_localize('UTC') if event.tzinfo is None else event.tz_convert('UTC')
        current = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz='UTC')
        current = current.tz_localize('UTC') if current.tzinfo is None else current.tz_convert('UTC')
        seconds = max(0, int((current - event).total_seconds()))
    except (TypeError, ValueError, OverflowError): return 'نامشخص'
    hours, remainder = divmod(seconds, 3600)
    minutes = remainder // 60
    return f'{hours} ساعت و {minutes} دقیقه' if hours else f'{minutes} دقیقه'

def latest_rsi_cross_index(d):
    """Return the positional index of the latest adjacent, valid RSI/Signal cross."""
    if d is None or len(d) < 2 or not {'rsi', 'rsi_sig'}.issubset(d.columns):
        return None
    diff = (
        pd.to_numeric(d['rsi'], errors='coerce')
        - pd.to_numeric(d['rsi_sig'], errors='coerce')
    ).to_numpy(dtype=float)
    for i in range(len(diff) - 1, 0, -1):
        previous, current = diff[i - 1], diff[i]
        if not (np.isfinite(previous) and np.isfinite(current)):
            continue
        if previous == 0 or current == 0:
            continue
        if (previous < 0 < current) or (previous > 0 > current):
            return i
    return None


def latest_rsi_cross_time(d):
    index = latest_rsi_cross_index(d)
    return d.index[index].isoformat() if index is not None else None


def build_btc_signal_context(d, technical_rating=None):
    result = {
        'btc_rsi_direction': 'نامشخص',
        'btc_rsi_relation': 'نامشخص',
        'btc_rsi_value': None,
        'btc_rsi_signal': None,
        'btc_rsi_cross_time': None,
        'btc_rsi_cross_axis_position': 'نامشخص',
        'btc_rsi_cross_price': None,
        'btc_rsi_cross_lr_mid': None,
        'btc_lr_mid': None,
        'btc_lr_slope_pct': None,
        'btc_lr_slope_direction': 'نامشخص',
        'btc_last_close': None,
        'btc_last_close_lr_mid': None,
        'btc_last_close_axis_position': 'نامشخص',
        'btc_macd_value': None,
        'btc_macd_signal': None,
        'btc_macd_relation': 'نامشخص',
        'btc_macd_hist': None,
        'btc_macd_hist_slope': None,
        'btc_macd_zero_position': 'نامشخص',
        'btc_technical_ratings_all': (technical_rating or {}).get('ratings', {}) or {},
    }
    if d is None or d.empty:
        return result
    try:
        latest = d.iloc[-1]
        rsi, signal = float(latest['rsi']), float(latest['rsi_sig'])
        if np.isfinite(rsi) and np.isfinite(signal):
            result['btc_rsi_value'] = rsi
            result['btc_rsi_signal'] = signal
            result['btc_rsi_relation'] = (
                'RSI بالاتر از Signal' if rsi > signal
                else 'RSI پایین‌تر از Signal' if rsi < signal
                else 'RSI برابر Signal'
            )
            if rsi != signal:
                result['btc_rsi_direction'] = 'صعودی' if rsi > signal else 'نزولی'
    except (KeyError, TypeError, ValueError):
        pass
    try:
        mid, slope = float(latest['lr_mid']), float(latest['lr_slope_pct'])
        if np.isfinite(mid):
            result['btc_lr_mid'] = mid
        if np.isfinite(slope):
            result['btc_lr_slope_pct'] = slope
            result['btc_lr_slope_direction'] = (
                'مثبت و رو به بالا' if slope > 0
                else 'منفی و رو به پایین' if slope < 0
                else 'تقریباً افقی'
            )
    except (KeyError, TypeError, ValueError):
        pass
    # Latest closed 1h candle position versus the current LogReg midline.
    try:
        last_close, last_mid = float(latest['close']), float(latest['lr_mid'])
        if np.isfinite(last_close) and np.isfinite(last_mid):
            result['btc_last_close'] = last_close
            result['btc_last_close_lr_mid'] = last_mid
            result['btc_last_close_axis_position'] = (
                'بالاتر از خط میانی' if last_close > last_mid
                else 'پایین‌تر از خط میانی' if last_close < last_mid
                else 'روی خط میانی'
            )
    except (KeyError, TypeError, ValueError):
        pass
    try:
        macd_value, macd_signal = float(latest['macd']), float(latest['macd_sig'])
        hist = float(latest['macd_hist'])
        previous_hist = float(d['macd_hist'].iloc[-2]) if len(d) >= 2 else float('nan')
        if all(np.isfinite(v) for v in (macd_value, macd_signal, hist)):
            result.update({
                'btc_macd_value': macd_value,
                'btc_macd_signal': macd_signal,
                'btc_macd_relation': (
                    'MACD بالاتر از Signal' if macd_value > macd_signal
                    else 'MACD پایین‌تر از Signal' if macd_value < macd_signal
                    else 'MACD برابر Signal'
                ),
                'btc_macd_hist': hist,
                'btc_macd_zero_position': (
                    'مثبت' if hist > 0 else 'منفی' if hist < 0 else 'صفر'
                ),
            })
            if np.isfinite(previous_hist):
                result['btc_macd_hist_slope'] = hist - previous_hist
    except (KeyError, TypeError, ValueError):
        pass
    cross_index = latest_rsi_cross_index(d)
    if cross_index is not None:
        result['btc_rsi_cross_time'] = d.index[cross_index].isoformat()
        try:
            cross = d.iloc[cross_index]
            price, mid = float(cross['close']), float(cross['lr_mid'])
            if np.isfinite(price) and np.isfinite(mid):
                result['btc_rsi_cross_price'] = price
                result['btc_rsi_cross_lr_mid'] = mid
                result['btc_rsi_cross_axis_position'] = (
                    'بالای محور میانی' if price > mid
                    else 'زیر محور میانی' if price < mid
                    else 'روی محور میانی'
                )
        except (KeyError, TypeError, ValueError):
            pass
    return result


def format_btc_signal_context(btc, now=None):
    btc = btc or {}
    slope = btc.get('btc_lr_slope_pct')
    slope_text = (
        f"{float(slope):+.5f}% ({btc.get('btc_lr_slope_direction', 'نامشخص')})"
        if isinstance(slope, (int, float)) and np.isfinite(float(slope))
        else "ناموجود"
    )
    cross_position = btc.get('btc_rsi_cross_axis_position', 'نامشخص')
    cross_price = _display_number(btc.get('btc_rsi_cross_price'), 8)
    cross_mid = _display_number(btc.get('btc_rsi_cross_lr_mid'), 8)
    return (
        "━━ وضعیت بیت‌کوین | 1h ━━\n"
        f"آخرین تقاطع RSI: {elapsed_duration(btc.get('btc_rsi_cross_time'), now)} قبل"
        f" | محل تقاطع: {cross_position} (قیمت {cross_price} / محور {cross_mid})\n"
        f"وضعیت فعلی دو خط RSI: RSI {_display_number(btc.get('btc_rsi_value'), 2)} در برابر Signal {_display_number(btc.get('btc_rsi_signal'), 2)}؛ {btc.get('btc_rsi_relation', btc.get('btc_rsi_direction', 'نامشخص'))}\n"
        f"موقعیت آخرین کندل بسته‌شده 1h: قیمت {_display_number(btc.get('btc_last_close'), 8)} در برابر خط میانی LogReg {_display_number(btc.get('btc_last_close_lr_mid'), 8)}؛ {btc.get('btc_last_close_axis_position', 'نامشخص')}\n"
        f"شیب محور میانی LogReg: {slope_text}\n"
        f"━━ MACD بیت‌کوین | 1h ━━\n"
        f"MACD: {_display_number(btc.get('btc_macd_value'), 8)} | Signal: {_display_number(btc.get('btc_macd_signal'), 8)}؛ {btc.get('btc_macd_relation', 'نامشخص')}\n"
        f"هیستوگرام: {_display_number(btc.get('btc_macd_hist'), 8)} ({btc.get('btc_macd_zero_position', 'نامشخص')})"
        + (
            f" | تغییر نسبت به کندل قبل: {float(btc['btc_macd_hist_slope']):+.8g}"
            if isinstance(btc.get('btc_macd_hist_slope'), (int, float))
            and np.isfinite(float(btc['btc_macd_hist_slope'])) else ""
        )
    )

async def send_btc_status(session, state=None):
    """Send a fresh BTC 1h context report followed by the standard BTC chart."""
    btc_frame = await candles(session, "PF_XBTUSD", "1h", LOOKBACK + 35)
    btc_closed = closed_candles(btc_frame, 3600)
    btc_data = (
        indicators(btc_closed)
        if btc_closed is not None and len(btc_closed) >= LOOKBACK else None
    )
    try:
        btc_ratings = await fetch_local_technical_ratings(session, ["PF_XBTUSD"], candles, closed_candles, asyncio.Semaphore(6))
    except Exception as exc:
        logging.warning("BTC Technical Rating unavailable for manual status: %s", exc)
        btc_ratings = {}
    context = build_btc_signal_context(
        btc_data, btc_ratings.get("PF_XBTUSD", {})
    )
    message = (
        "₿ آخرین وضعیت بیت‌کوین | PF_XBTUSD\n"
        + format_btc_signal_context(context)
        + "\nTechnical Rating بیت‌کوین (5m، 15m، 30m، 1h، 4h، 1d): "
        + " ".join(
            technical_rating_dot((context.get("btc_technical_ratings_all") or {}).get(tf))
            for tf in ("5m", "15m", "30m", "1h", "4h", "1d")
        )
    )
    delivered = await telegram(
        session, message,
        report_menu_keyboard([
            item.get("symbol") for item in load_candidates().get("candidates", [])
            if item.get("symbol")
        ]),
    )
    if not delivered:
        raise RuntimeError("ارسال گزارش وضعیت بیت‌کوین در تلگرام ناموفق بود.")
    await send_chart(session, "PF_XBTUSD", state)
    return context



def build_xaut_signal_context(d, technical_rating=None):
    """Reuse the established RSI/LogReg/MACD context calculations for XAUT."""
    btc_context = build_btc_signal_context(d, technical_rating)
    return {
        key.replace("btc_", "xaut_"): value
        for key, value in btc_context.items()
        if key != "market_window"
    }


def format_xaut_signal_context(xaut):
    """Format the same 1h context fields as BTC, with XAUT labels."""
    btc_compatible = {
        key.replace("xaut_", "btc_"): value
        for key, value in (xaut or {}).items()
    }
    return (
        format_btc_signal_context(btc_compatible)
        .replace("وضعیت بیت‌کوین", "وضعیت طلا XAUT")
        .replace("MACD بیت‌کوین", "MACD طلا XAUT")
    )


async def send_xaut_status(session, state=None):
    """Send a fresh XAUT 1h status report followed by its standard chart."""
    symbol = "PF_XAUTUSD"
    xaut_frame = await candles(session, symbol, "1h", LOOKBACK + 35)
    xaut_closed = closed_candles(xaut_frame, 3600)
    xaut_data = (
        indicators(xaut_closed)
        if xaut_closed is not None and len(xaut_closed) >= LOOKBACK else None
    )
    try:
        xaut_ratings = await fetch_local_technical_ratings(
            session, [symbol], candles, closed_candles, asyncio.Semaphore(6)
        )
    except Exception as exc:
        logging.warning("XAUT Technical Rating unavailable for manual status: %s", exc)
        xaut_ratings = {}

    context = build_xaut_signal_context(
        xaut_data, xaut_ratings.get(symbol, {})
    )
    changes = _market_change_fields(xaut_closed) if xaut_closed is not None else {
        "change_24h_pct": None, "change_1h_pct": None
    }
    last_price = (
        float(xaut_closed["close"].iloc[-1])
        if xaut_closed is not None and len(xaut_closed) else None
    )

    def change_text(value):
        try:
            number = float(value)
            return f"{number:+.2f}%" if np.isfinite(number) else "ناموجود"
        except (TypeError, ValueError):
            return "ناموجود"

    message = (
        "🟡 آخرین وضعیت طلا XAUT | PF_XAUTUSD\n"
        f"قیمت آخرین کندل بسته‌شده 1h: {_display_number(last_price, 8)}\n"
        f"تغییر 1h: {change_text(changes.get('change_1h_pct'))} | "
        f"تغییر 24h: {change_text(changes.get('change_24h_pct'))}\n"
        + format_xaut_signal_context(context)
        + "\nTechnical Rating طلا XAUT (5m، 15m، 30m، 1h، 4h، 1d): "
        + " ".join(
            technical_rating_dot((context.get("xaut_technical_ratings_all") or {}).get(tf))
            for tf in ("5m", "15m", "30m", "1h", "4h", "1d")
        )
    )
    delivered = await telegram(
        session, message,
        report_menu_keyboard([
            item.get("symbol") for item in load_candidates().get("candidates", [])
            if item.get("symbol")
        ]),
    )
    if not delivered:
        raise RuntimeError("ارسال گزارش وضعیت طلا XAUT در تلگرام ناموفق بود.")
    await send_chart(session, symbol, state)
    return context


def format_signal_message(entry, btc_context=None, now=None):
    btc = btc_context or {}
    side = entry.get("side")
    side_label = "BUY" if side == "BUY" else "SELL"
    side_emoji = "🟢" if side == "BUY" else "🔴"
    ratings = entry.get("technical_ratings_all") or {}
    rating_text = " ".join(technical_rating_dot(ratings.get(tf)) for tf in ("5m", "15m", "30m", "1h", "4h", "1d"))
    btc_ratings = btc.get("btc_technical_ratings_all") or {}
    btc_rating_text = " ".join(technical_rating_dot(btc_ratings.get(tf)) for tf in ("5m", "15m", "30m", "1h", "4h", "1d"))

    # Display-only comparison against BTC's 1h LogReg middle-line slope at signal time.
    aligned_marker = btc_alignment_marker(side, btc, entry)
    asset_symbol = f"{aligned_marker}{entry.get('symbol', '?')}"

    def setup_number(value):
        rendered = _display_number(value, 8)
        return rendered.rstrip("0").rstrip(".") if "." in rendered else rendered

    price_text = setup_number(entry.get("price")) if entry.get("price") is not None else "قیمت ورود ناموجود است"
    stop_text = setup_number(entry.get("stop_loss")) if entry.get("stop_loss") is not None else entry.get("stop_status", "حد ضرر نامعتبر است")
    # Report risk distance and the 30%-margin-loss leverage in every signal setup.
    try:
        stop_distance = float(entry.get("stop_distance_pct"))
        stop_distance_text = f"{stop_distance:.2f}%" if np.isfinite(stop_distance) and stop_distance > 0 else "نامعتبر"
    except (TypeError, ValueError, OverflowError):
        stop_distance_text = "نامعتبر"
    try:
        leverage = float(entry.get("leverage"))
        leverage_text = (
            f"{leverage:.2f}× (زیان مارجین در استاپ ≈ {float(entry.get('margin_loss_pct', 30.0)):.0f}٪)"
            if np.isfinite(leverage) and leverage > 0 else
            entry.get("leverage_status", "اهرم قابل محاسبه نیست")
        )
    except (TypeError, ValueError, OverflowError):
        leverage_text = entry.get("leverage_status", "اهرم قابل محاسبه نیست")
    if entry.get("tp_24h") is not None and entry.get("tp_change_pct") is not None:
        try:
            change_pct = float(entry["tp_change_pct"])
            tp_text = f"{setup_number(entry['tp_24h'])} ({change_pct:+.2f}%)" if np.isfinite(change_pct) else entry.get("tp_status", "حد سود نامعتبر است")
        except (TypeError, ValueError, OverflowError):
            tp_text = entry.get("tp_status", "حد سود نامعتبر است")
    else:
        tp_text = entry.get("tp_status", "حد سود نامعتبر است")

    return (
        f"{side_emoji} سیگنال خودکار\n"
        f"{rating_text} | {asset_symbol} | {_market_change_text(entry)} | ستاپ {side_label}\n"
        f"📌 ستاپ معاملاتی {side_label}\n"
        f"قیمت ورود: {price_text}\n"
        f"حد ضرر: {stop_text}\n"
        f"فاصله استاپ: {stop_distance_text}\n"
        f"اهرم محاسباتی: {leverage_text}\n"
        f"حد سود: {tp_text}\n"
        f"موقعیت RSI 1h: RSI {_display_number(entry.get('rsi_value'), 2)} در برابر Signal {_display_number(entry.get('rsi_signal'), 2)}؛ {rsi_position_description(entry)}\n"
        f"تقاطع RSI 1h: قیمت کندل تقاطع {_display_number(entry.get('rsi_cross_price'), 8)} | محور همان کندل {_display_number(entry.get('rsi_cross_lr_mid'), 8)} | {entry.get('rsi_cross_axis_position', 'نامشخص')}\n"
        f"تقاطع MACD 1h: {elapsed_duration(entry.get('macd_cross'), now)} قبل؛ محل تقاطع {entry.get('macd_cross_zero_position', 'نامشخص')} (MACD {_display_number(entry.get('macd_cross_value'), 6)} / Signal {_display_number(entry.get('macd_cross_signal'), 6)})\n"
        f"موقعیت MACD 1h: شیب هیستوگرام {_display_number(entry.get('macd_hist_slope'), 6)}؛ {macd_position_description(entry)}\n"
        f"خستگی جهت‌دار 1h: {entry.get('hourly_fatigue_score', 'ناموجود')}/100 | وضعیت: {entry.get('hourly_fatigue_status', 'نامشخص')} | گروه شواهد: {entry.get('hourly_fatigue_evidence_groups', 'ناموجود')}\n"
        f"زمان تهران: {tehran_now()}\n"
        f"مدت گذشته از تریگر 15m: {elapsed_duration(entry.get('trigger_15m'), now)}\n"
        f"مدت گذشته از تریگر 5m: {elapsed_duration(entry.get('trigger_5m'), now)}\n"
        f"مدت گذشته از تقاطع RSI یک‌ساعته ارز: {elapsed_duration(entry.get('rsi_cross'), now)}\n"
        f"{format_btc_signal_context(btc, now)}\nشش دایره Technical Rating بیت‌کوین (5m، 15m، 30m، 1h، 4h، 1d): {btc_rating_text}"
    )
def signal_already_sent(state, symbol, key, side=None, setup_time=None):
    """Deduplicate by the original RSI-cross setup, not the changing scan candle."""
    if state.get(symbol) == key or key in state.get("sent_signal_keys", []):
        return True
    if setup_time and side:
        stable_key = f"{symbol}:{side}:{setup_time}"
        if stable_key in state.get("sent_setup_keys", []):
            return True
        if any(
            isinstance(item, dict)
            and item.get("symbol") == symbol
            and item.get("side") == side
            and (item.get("setup_time") or item.get("rsi_cross")) == setup_time
            for item in state.get("saved_signals", [])
        ):
            return True
    return any(
        isinstance(item, dict) and item.get("signal_key") == key
        for item in state.get("saved_signals", [])
    )



def _saved_signal_created_at_utc(signal):
    raw = signal.get("created_at_utc")
    if raw:
        try:
            parsed = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
            return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
        except (TypeError, ValueError):
            pass
    local = signal.get("created_at_tehran")
    if local:
        try:
            return datetime.strptime(str(local)[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=TEHRAN).astimezone(timezone.utc)
        except (TypeError, ValueError):
            pass
    for key in ("setup_time", "rsi_cross", "hour_candle"):
        raw = signal.get(key)
        if raw:
            try:
                parsed = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
                return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
            except (TypeError, ValueError):
                continue
    return None


def _saved_signal_day(signal):
    local = str(signal.get("created_at_tehran") or "")
    if len(local) >= 10:
        return local[:10]
    created = _saved_signal_created_at_utc(signal)
    return created.astimezone(TEHRAN).strftime("%Y-%m-%d") if created else "تاریخ نامشخص"


def _saved_movement_text(signal, hours):
    value = signal.get(f"movement_{hours}h_pct")
    label = {6: "۶", 12: "۱۲", 24: "۲۴"}.get(hours, str(hours))
    if value is None:
        return f"{label}ساعت: —"
    try:
        return f"{label}ساعت: {float(value):+.2f}%"
    except (TypeError, ValueError):
        return f"{label}ساعت: —"


def update_archived_signal_tracking(state, market_prices, now=None):
    """Keep 6/12/24h directional returns and first SL/TP touches independently updated."""
    if not isinstance(market_prices, dict) or not market_prices:
        return False
    now = now or datetime.now(timezone.utc)
    if not isinstance(now, datetime):
        now = pd.Timestamp(now).to_pydatetime()
    now = now.replace(tzinfo=timezone.utc) if now.tzinfo is None else now.astimezone(timezone.utc)
    changed = False
    for signal in state.get("saved_signals", []):
        if not isinstance(signal, dict):
            continue
        symbol = str(signal.get("symbol") or "").upper()
        try:
            live = float(market_prices.get(symbol))
            entry = float(signal.get("price"))
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(live) and np.isfinite(entry) and entry > 0):
            continue
        created = _saved_signal_created_at_utc(signal)
        if created is None:
            continue
        age_seconds = max(0.0, (now - created).total_seconds())
        side = signal.get("side")
        direction = 1.0 if side == "BUY" else -1.0 if side == "SELL" else None
        if direction is None:
            continue
        for hours in (6, 12, 24):
            field = f"movement_{hours}h_pct"
            if field in signal:
                continue
            # Preserve a historical checkpoint price when one exists; never substitute
            # today's price for an old 6h/12h/24h checkpoint.
            checkpoint_price = _saved_checkpoint_price(signal, hours)
            try:
                checkpoint_price = float(checkpoint_price) if checkpoint_price is not None else None
            except (TypeError, ValueError):
                checkpoint_price = None
            if checkpoint_price is not None and np.isfinite(checkpoint_price) and checkpoint_price > 0:
                measured_price = checkpoint_price
            elif hours * 3600 <= age_seconds <= hours * 3600 + 15 * 60:
                # The live scanner polls every few minutes; accept only a small
                # post-deadline grace window if no persisted historical checkpoint exists.
                measured_price = live
            else:
                continue
            signal[field] = ((measured_price - entry) / entry) * 100.0 * direction
            signal[f"movement_{hours}h_recorded_at_tehran"] = now.astimezone(TEHRAN).strftime("%Y-%m-%d %H:%M:%S")
            changed = True
        try:
            target = float(signal.get("tp_24h"))
        except (TypeError, ValueError):
            target = None
        # Track SL and TP contacts independently for the full archived-signal lifetime.
        try:
            stop = float(signal.get("stop_loss"))
        except (TypeError, ValueError):
            stop = None
        stamp = now.astimezone(TEHRAN).strftime("%Y-%m-%d %H:%M:%S")
        stop_hit = stop is not None and (live <= stop if side == "BUY" else live >= stop)
        target_hit = target is not None and (live >= target if side == "BUY" else live <= target)
        if stop_hit and not signal.get("stop_loss_touched_at_tehran"):
            signal["stop_loss_touched_at_tehran"] = stamp
            changed = True
        if target_hit and not signal.get("take_profit_touched_at_tehran"):
            signal["take_profit_touched_at_tehran"] = stamp
            changed = True
    return changed


def _saved_signal_sort_key(signal):
    created = _saved_signal_created_at_utc(signal)
    return created.timestamp() if created else 0.0


def archive_signal(state, entry, key, btc_context=None):
    """Store an immutable copy of the exact trade plan and BTC context delivered."""
    history = state.setdefault("saved_signals", [])
    setup_time = entry.get("setup_time") or entry.get("rsi_cross")
    stable_key = (
        f"{entry.get('symbol')}:{entry.get('side')}:{setup_time}"
        if entry.get("symbol") and entry.get("side") and setup_time else None
    )
    if any(x.get("signal_key") == key for x in history):
        return False
    if stable_key and stable_key in state.setdefault("sent_setup_keys", []):
        return False
    saved = dict(entry)
    saved["btc_context"] = dict(btc_context or {})
    try:
        saved["btc_lr_slope_pct_at_signal"] = float(saved["btc_context"].get("btc_lr_slope_pct"))
    except (TypeError, ValueError, OverflowError):
        saved["btc_lr_slope_pct_at_signal"] = None
    saved["created_at_tehran"] = tehran_now()
    saved["created_at_utc"] = datetime.now(timezone.utc).isoformat()
    saved["signal_key"] = key
    history.append(saved)
    keys = state.setdefault("sent_signal_keys", [])
    if key not in keys:
        keys.append(key)
    if stable_key:
        stable_keys = state.setdefault("sent_setup_keys", [])
        if stable_key not in stable_keys:
            stable_keys.append(stable_key)
    return True


def _saved_checkpoint_price(signal, hours):
    """Read an archived price checkpoint without deriving or fabricating missing data."""
    checks = signal.get("price_checks") or signal.get("checkpoints") or {}
    if isinstance(checks, dict):
        for key in (f"{hours}h", str(hours), f"{hours}_hour"):
            value = checks.get(key)
            if isinstance(value, dict):
                value = value.get("price")
            if value is not None:
                return value
    for key in (
        f"price_{hours}h", f"price_after_{hours}h",
        f"price_at_{hours}h", f"price_{hours}_hours",
    ):
        if signal.get(key) is not None:
            return signal[key]
    return None


def _saved_first_touch(signal):
    value = (
        signal.get("first_touch")
        or signal.get("first_touch_result")
        or signal.get("first_hit")
        or signal.get("first_result")
    )
    if isinstance(value, dict):
        value = value.get("type") or value.get("result") or value.get("status")
    normalized = str(value or "").strip().upper()
    if normalized in ("SL", "STOP", "STOP_LOSS", "STOPLOSS", "LOSS") or "🟥 SL" in normalized or normalized.startswith("SL "):
        return "🟥 SL (حد ضرر زودتر لمس شد)"
    if normalized in ("TP", "TAKE_PROFIT", "TAKEPROFIT", "PROFIT", "TARGET") or "🟩 TP" in normalized or normalized.startswith("TP "):
        return "🟩 TP (حد سود زودتر لمس شد)"
    return "⏳ هنوز هیچ‌کدام لمس نشده"


def _saved_signal_marker(signal):
    direction = btc_alignment_marker(
        signal.get("side"), signal.get("btc_context") or {}, signal
    ).strip()
    if direction and any(signal.get(key) is True for key in (
        "daily_top10", "is_daily_top10", "daily_top10_member",
    )):
        direction += "🟣"
    return direction



def format_saved_signal(x, n=None, btc_fallback=None):
    """Render archived signal with each checkpoint and the first exit outcome on its own line."""
    direction = "🟢" if x.get("side") == "BUY" else "🔴"
    symbol = x.get("symbol", "?")
    btc_context = x.get("btc_context") or btc_fallback or {}
    aligned = btc_alignment_marker(x.get("side"), btc_context, x)
    score = _display_number(x.get("average_score"), 1)
    fatigue = _display_number(x.get("hourly_fatigue_score"), 1)
    fatigue_status = x.get("hourly_fatigue_status") or "نامشخص"
    price = _display_number(x.get("price"), 10).rstrip("0").rstrip(".")
    return "\n".join([
        f"{direction} {aligned}{symbol} | امتیاز: {score}/100 | خستگی 1h: {fatigue}/100 ({fatigue_status})",
        f"ورود: {price}",
        _saved_movement_text(x, 6),
        _saved_movement_text(x, 12),
        _saved_movement_text(x, 24),
        *_saved_touch_status_lines(x),
    ])

async def send_saved_signals(session, state):
    saved = [item for item in state.get("saved_signals", []) if isinstance(item, dict)]
    if not saved:
        delivered = await telegram(
            session, "🗂 هنوز سیگنالی ذخیره نشده است.",
            report_menu_keyboard(),
        )
        if not delivered:
            raise RuntimeError("Saved-signal empty report was not delivered")
        return
    groups = {}
    for item in sorted(saved, key=_saved_signal_sort_key):
        groups.setdefault(_saved_signal_day(item), []).append(item)
    lines = []
    for day, items in groups.items():
        if lines:
            lines.extend(["────────────────", ""])
        lines.append(f"📅 {day} | شروع روز: ۰۰:۰۰ تهران")
        for index, item in enumerate(items):
            if index:
                lines.append("────────────────")
            lines.append(format_saved_signal(item))
    chunks = []
    current = []
    current_length = 0
    for line in lines:
        line_length = len(line) + 1
        if current and current_length + line_length > 3500:
            chunks.append("\n".join(current))
            current = []
            current_length = 0
        current.append(line)
        current_length += line_length
    if current:
        chunks.append("\n".join(current))
    for index, message in enumerate(chunks, start=1):
        delivered = await telegram(session, message, report_menu_keyboard())
        if not delivered:
            raise RuntimeError(f"Saved-signal report batch {index} was not delivered")


def format_candidate_detail(candidate, snapshot):
    side = "🟢 BUY" if candidate.get("side") == "BUY" else "🔴 SELL"
    aligned = btc_alignment_marker(candidate.get("side"), snapshot.get("btc_context") or {}, candidate)
    low, high = candidate.get("zone_low"), candidate.get("zone_high")
    zone = f"{float(low):.8g} تا {float(high):.8g}" if low is not None and high is not None else "باکس حمایت/مقاومت در دسترس نیست"
    live_price = f"{float(candidate['last_price']):.8g}" if candidate.get("last_price") is not None else "در دسترس نیست"
    ratings = candidate.get("technical_ratings_all") or {}
    rating_text = " ".join(
        f"{tf} {technical_rating_dot(ratings.get(tf))}"
        for tf in ("5m", "15m", "30m", "1h", "4h", "1d")
    )
    return (
        f"📊 جزئیات {aligned}{candidate.get('symbol', '?')} | {_market_change_text(candidate)} | {side}\n"
        f"Technical Rating: {rating_text}\n"
        f"رتبه در فهرست: {candidate.get('rank', '?')} از {snapshot.get('count', len(snapshot.get('candidates', [])))}\n"
        f"امتیاز میانگین رتبه‌بندی: {float(candidate.get('average_score', 0)):.1f}/100\n"
        f"امتیاز نزدیکی به {'کف' if candidate.get('side') == 'BUY' else 'سقف'} ۲۴ساعت: {float(candidate.get('proximity_score', 0)):.1f}/100 | فاصله: {float(candidate.get('distance_from_24h_extreme_pct', candidate.get('distance_from_day_low_pct', 0))):.3f}%\n"
        f"امتیاز شیب LogReg: {float(candidate.get('slope_score', 0)):.1f}/100 | قدرت شیب جهت‌دار: {float(candidate.get('rank_score', 0)):.5f}% (شیب علامت‌دار: {float(candidate.get('logreg_slope_pct', 0)):.5f}%)\n"
        f"کف/سقف قیمت ۲۴ساعت: {float(candidate.get('day_low_24h', 0)):.8g} / {float(candidate.get('day_high_24h', 0)):.8g}\n"
        f"قیمت آخرین کندل بسته‌شده: {float(candidate.get('price', 0)):.8g}\n"
        f"قیمت زنده بازار: {live_price}\n"
        f"محور میانی LogReg: {float(candidate.get('lr_mid', 0)):.8g}\n"
        f"موقعیت RSI 1h: RSI {_display_number(candidate.get('rsi_value'), 2)} در برابر Signal {_display_number(candidate.get('rsi_signal'), 2)}؛ {rsi_position_description(candidate)}\n"
        f"تقاطع RSI: {candidate.get('rsi_cross', '?')} | قیمت تقاطع: {_display_number(candidate.get('rsi_cross_price'), 8)} | محور میانی همان لحظه: {_display_number(candidate.get('rsi_cross_lr_mid'), 8)} ({candidate.get('rsi_cross_axis_position', 'نامشخص')})\n"
        f"RSI/Signal لحظه تقاطع: {_display_number(candidate.get('rsi_cross_rsi'), 2)} / {_display_number(candidate.get('rsi_cross_signal'), 2)}\n"
        f"تقاطع MACD 1h: {elapsed_duration(candidate.get('macd_cross'))} قبل؛ محل تقاطع {candidate.get('macd_cross_zero_position', 'نامشخص')} (MACD {_display_number(candidate.get('macd_cross_value'), 6)} / Signal {_display_number(candidate.get('macd_cross_signal'), 6)})\n"
        f"موقعیت MACD 1h: شیب هیستوگرام {_display_number(candidate.get('macd_hist_slope'), 6)}؛ {macd_position_description(candidate)}\n"
        f"باکس حمایت/مقاومت ۱۰ کندل 1h: {zone}\n"
        f"نمایش باکس تا: {candidate.get('zone_valid_until', 'نامشخص')} | اعتبار ورود تا: {candidate.get('signal_valid_until', 'نامشخص')}\n"
        f"{format_btc_signal_context(snapshot.get('btc_context') or {})}\n"
        f"آخرین ذخیره فهرست: {snapshot.get('updated_at_tehran', 'نامشخص')} تهران"
    )


async def handle_asset_callback(session, state, symbol):
    """NEXUS-style lazy detail action: read the saved top-10 row, then send its chart."""
    if not symbol.startswith("PF_") or len(symbol) > 32:
        await telegram(session, "⚠️ شناسه ارز معتبر نیست.")
        return
    snapshot = load_candidates()
    candidates = snapshot.get("candidates", [])
    candidate = next((item for item in candidates + snapshot.get("reserve_candidates", [])
                      if item.get("symbol") == symbol and candidate_report_eligible(item)), None)
    if candidate is not None:
        await telegram(session, format_candidate_detail(candidate, snapshot), report_menu_keyboard([symbol]))
    else:
        archived = next((
            item for item in state.get("saved_signals", [])
            if isinstance(item, dict) and item.get("symbol") == symbol
        ), None)
        if archived is None:
            await telegram(session, f"ℹ️ {symbol} از فهرست فعلی خارج شده است؛ تصویر بر اساس داده‌های جاری بازار ارسال می‌شود.")
        else:
            await telegram(session, format_saved_signal(archived, 1, snapshot.get("btc_context") or {}), report_menu_keyboard([symbol]))
    try:
        await send_chart(session, symbol, state)
    except Exception as exc:
        await telegram(session, f"⚠️ ساخت تصویر {symbol} ناموفق بود: {type(exc).__name__}: {str(exc)[:250]}")


async def handle_report_callback(session, state, action):
    if action == "basket":
        snap = load_candidates()
        basket = build_signal_basket(snap.get("candidates", []), snap.get("reserve_candidates", []))
        symbols = [x.get("symbol") for x in basket]
        await telegram(session, format_basket_report(snap), report_menu_keyboard(symbols))
    elif action == "top10":
        snap = load_candidates()
        symbols = [x.get("symbol") for x in snap.get("candidates", []) if x.get("symbol")]
        await telegram(session, format_candidate_report(snap), report_menu_keyboard(symbols))
    elif action == "filters":
        snap = load_candidates()
        symbols = [x.get("symbol") for x in snap.get("candidates", []) if x.get("symbol")]
        await telegram(session, format_filter_report(snap), report_menu_keyboard(symbols))
    elif action == "signals":
        await send_saved_signals(session, state)
    elif action == "clear":
        keyboard = {"inline_keyboard": [
            [{"text": "بله، پاک شود", "callback_data": "report|clear_yes"},
             {"text": "انصراف", "callback_data": "report|clear_no"}],
            [{"text": "🏆 ده ارز برتر", "callback_data": "report|top10"},
             {"text": "🗂 سیگنال‌های ذخیره‌شده", "callback_data": "report|signals"}],
            [{"text": "🧹 پاک کردن سیگنال‌های ذخیره‌شده", "callback_data": "report|clear"}],
        ]}
        await telegram(session, "⚠️ آیا تمام سوابق سیگنال‌های ذخیره‌شده پاک شوند؟ فهرست ده ارز و ستاپ‌های فعال حفظ می‌شوند.", keyboard)
    elif action == "clear_yes":
        removed = len(state.get("saved_signals", []))
        state["saved_signals"] = []
        await telegram(session, f"✅ سوابق {removed} سیگنال پاک شد. فهرست ده ارز و ستاپ‌های فعال حفظ شدند.", report_menu_keyboard())
    elif action == "clear_no":
        await telegram(session, "عملیات پاک کردن لغو شد.", report_menu_keyboard())


async def scan_hourly_symbol(session, sem, symbol, state, market_prices=None, technical_ratings=None):
    async with sem:
        try:
            frame = await candles(session, symbol, "1h", LOOKBACK + 35)
            if frame is None:
                return None
            closed = closed_candles(frame, 3600)
            if closed is None or len(closed) < LOOKBACK:
                return None
            d = indicators(closed)
            if d.empty or not np.isfinite(pd.to_numeric(pd.Series([d.lr_slope_pct.iloc[-1]]), errors="coerce").iloc[0]):
                return None
            rating = (technical_ratings or {}).get(symbol, {})
            state.setdefault("filter_diagnostics", {})[symbol] = hourly_filter_diagnostic(d, rating)
            # Keep the 1h close for signal math; use the live ticker only for zone eligibility.
            current_price = (
                (market_prices or {}).get(symbol)
                if market_prices is not None else float(closed.close.iloc[-1])
            )
            current_slope = float(d.lr_slope_pct.iloc[-1])
            # One-time migration of older SMC/pivot boxes to the fixed 10x1h candle box.
            prior = state.setdefault("active_setups", {}).get(symbol)
            if isinstance(prior, dict) and invalidate_setup_on_reverse_rsi_cross(
                state, symbol, prior, d
            ):
                prior = None
            previous_in_zone = prior.get("in_zone") if isinstance(prior, dict) else None
            if prior and not str(prior.get("zone_source", "")).startswith("last_10x1h_"):
                refreshed_zone = build_price_zone(closed, prior.get("side"), float(d.lr_mid.iloc[-1]))
                if refreshed_zone:
                    prior.update(refreshed_zone)
                    prior["box_created_at"] = refreshed_zone["zone_created_at"]
            market_changes = _market_change_fields(closed)
            priority_moves = _priority_48h_candidates(market_changes)
            detected = detect_hourly(closed, d, priority_moves=priority_moves)
            prior_side = detected.get("side") if detected else (
                prior.get("side") if isinstance(prior, dict) else None
            )
            setup_priority_change = _priority_48h_move_for_side(prior_side, market_changes)
            setup = update_active_setups(
                state, detected, symbol, current_price, current_slope,
                require_rsi=False, require_macd=False,
                priority_48h_change_pct=setup_priority_change,
            )
            if not setup or not setup.get("eligible"):
                return None
            # Stage one starts only after the first Top-10 entry; moving in/out of Top-10
            # never resets that clock. After it expires, wait for a fresh return to
            # the fixed box and the original stage-two RSI / 1h histogram checks.
            membership = top10_membership_for_setup(state, {**setup, "symbol": symbol})
            if membership is None:
                setup["lifecycle_phase"] = "awaiting_top10"
                setup["signal_window_active"] = False
            else:
                first_top10 = membership.get("last_top10_at")
                first_stamp = pd.to_datetime(first_top10, utc=True, errors="coerce")
                if pd.isna(first_stamp):
                    first_top10 = pd.Timestamp.now(tz="UTC").isoformat()
                    membership["last_top10_at"] = first_top10
                else:
                    first_top10 = first_stamp.isoformat()
                    membership["last_top10_at"] = first_top10
                first_age = setup_timestamp_age_hours(first_top10)
                in_zone = bool(setup.get("in_zone"))
                if first_age < 3.0:
                    membership["stage2_last_in_zone"] = in_zone
                    setup.update({
                        "last_top10_at": first_top10,
                        "reentry_at": membership.get("reentry_at"),
                        "lifecycle_phase": "initial",
                        "signal_window_active": True,
                        "signal_window_start_at": first_top10,
                    })
                else:
                    reentry_at = membership.get("reentry_at")
                    if reentry_at:
                        parsed_reentry = pd.to_datetime(reentry_at, utc=True, errors="coerce")
                        if pd.isna(parsed_reentry):
                            reentry_at = None
                            membership["reentry_at"] = None
                        else:
                            reentry_at = parsed_reentry.isoformat()
                            membership["reentry_at"] = reentry_at
                    if reentry_at and setup_timestamp_age_hours(reentry_at) < 3.0:
                        membership["stage2_last_in_zone"] = in_zone
                        setup.update({
                            "last_top10_at": first_top10,
                            "reentry_at": reentry_at,
                            "lifecycle_phase": "stage2",
                            "signal_window_active": True,
                            "signal_window_start_at": reentry_at,
                        })
                    else:
                        membership["reentry_at"] = None
                        was_in_zone = membership.get("stage2_last_in_zone")
                        if was_in_zone is None:
                            was_in_zone = previous_in_zone if previous_in_zone is not None else in_zone
                        if not in_zone:
                            membership["stage2_last_in_zone"] = False
                            membership["stage2_return_seen"] = False
                            setup["lifecycle_phase"] = "stage2_waiting"
                            setup["signal_window_active"] = False
                            return None
                        if was_in_zone is False:
                            membership["stage2_return_seen"] = True
                        membership["stage2_last_in_zone"] = True
                        if (
                            membership.get("stage2_return_seen")
                            and hourly_box_reentry_matches_side(setup, d)
                        ):
                            reentry_at = pd.Timestamp.now(tz="UTC").isoformat()
                            membership["reentry_at"] = reentry_at
                            membership["stage2_return_seen"] = False
                            setup.update({
                                "last_top10_at": first_top10,
                                "reentry_at": reentry_at,
                                "lifecycle_phase": "stage2",
                                "signal_window_active": True,
                                "signal_window_start_at": reentry_at,
                            })
                        else:
                            setup["lifecycle_phase"] = "stage2_waiting"
                            setup["signal_window_active"] = False
                            return None
            # Technical Rating is report-only: retain its value and diagnostic
            # classification, but never use it to include/exclude a candidate.
            rating_1h = rating.get("ratings", {}).get("1h")
            setup["technical_rating_1h"] = rating_1h
            setup["technical_ratings_all"] = dict(rating.get("ratings", {}))
            setup["technical_rating_source"] = rating.get("source", "Kraken OHLCV local 26-vote")
            setup["technical_rating_status"] = rating.get("status", "unavailable")
            # Backfill cross-candle values for setups created before those report
            # fields existed; recover only from the exact stored closed-candle timestamp.
            if setup.get("rsi_cross") and not setup.get("rsi_cross_price"):
                setup.update(cross_snapshot_from_indicators(
                    d, setup.get("side"), setup.get("rsi_cross")
                ))
            # Refresh live oscillator values for display only. The original
            # qualifying RSI cross and MACD histogram-tip evidence remain immutable;
            # a later oscillator wiggle must not erase the stored support/resistance box.
            live_rsi = indicator_line_snapshot(d)
            for field in ("rsi_value", "rsi_signal", "macd_value", "macd_signal"):
                if live_rsi.get(field) is not None:
                    setup[field] = live_rsi[field]
            # Compare BUYs with the 24h low and SELLs with the 24h high,
            # using the last 24 CLOSED 1h candles and the live market price.
            day_window = closed.iloc[-24:]
            day_low = float(day_window.low.astype(float).min())
            day_high = float(day_window.high.astype(float).max())
            if (current_price is None or not np.isfinite(float(current_price))
                    or float(current_price) <= 0 or day_low <= 0 or day_high <= 0):
                return None
            side = setup.get("side")
            # Report the exact NEXUS SMC 1H fatigue score for this candidate.
            # It is informational in top-10; the signal stage rechecks and blocks it.
            fatigue_report = evaluate_hourly_fatigue(
                closed.reset_index().to_dict("records"),
                "bullish" if side == "BUY" else "bearish",
            )
            setup["hourly_fatigue_score"] = fatigue_report.get("score")
            setup["hourly_fatigue_status"] = fatigue_report.get("status", "unknown")
            if not hourly_fatigue_allows_candidate(fatigue_report):
                logging.info("%s %s candidate rejected: 1h fatigue status=%s",
                             symbol, side, fatigue_report.get("status", "unknown"))
                return None
            setup["hourly_fatigue_reason"] = fatigue_report.get("reason")
            setup["hourly_fatigue_evidence_groups"] = fatigue_report.get("evidence_group_count")
            if fatigue_report.get("status") == "unknown":
                logging.warning("%s %s 1h fatigue unknown: %s (closed_candles=%d)",
                                symbol, side, fatigue_report.get("reason"), len(closed))
            # Convert signed LogReg slope into directional strength: positive BUY
            # slope, or increasingly negative SELL slope, earns a higher score.
            priority_change = _priority_48h_move_for_side(side, market_changes)
            setup["priority_48h_change_pct"] = priority_change
            setup["priority_48h_move"] = priority_change is not None
            directional_slope = current_slope if side == "BUY" else -current_slope
            if not np.isfinite(directional_slope):
                return None
            if not setup["priority_48h_move"] and directional_slope <= 0:
                return None
            setup["logreg_slope_pct"] = float(current_slope)
            # Ranking uses immutable discovery RSI/MACD evidence plus the
            # still-aligned live LogReg slope; later oscillator wiggles do not erase the box.
            if not candidate_report_eligible(setup):
                return None
            adx_value = pd.to_numeric(d["adx_1h"].iloc[-1], errors="coerce") if "adx_1h" in d else np.nan
            er_value = pd.to_numeric(d["er_1h"].iloc[-1], errors="coerce") if "er_1h" in d else np.nan
            setup["adx_1h"] = float(adx_value) if np.isfinite(adx_value) else None
            setup["er_1h"] = float(er_value) if np.isfinite(er_value) else None
            setup["rank_score"] = float(abs(current_slope) if setup["priority_48h_move"] else directional_slope)
            reference_24h = day_low if side == "BUY" else day_high
            distance_from_extreme_pct = (
                max(0.0, (float(current_price) - day_low) / day_low * 100.0)
                if side == "BUY"
                else max(0.0, (day_high - float(current_price)) / day_high * 100.0)
            )
            setup["day_low_24h"] = day_low
            setup["day_high_24h"] = day_high
            setup["reference_24h_price"] = reference_24h
            setup["distance_from_24h_extreme_pct"] = distance_from_extreme_pct
            # Keep the legacy field populated for older report consumers.
            setup["distance_from_day_low_pct"] = distance_from_extreme_pct
            setup.update(market_changes)
            return {**setup, "symbol": symbol}
        except Exception as exc:
            logging.warning("1h %s: %s", symbol, exc)
            return None


def calculate_trade_plan(side, entry, hourly_last10, logreg_upper=None, logreg_lower=None):
    """Calculate SL, 24h directional channel-slope TP and 30%-margin-loss leverage independently."""
    result = {
        "stop_loss": None, "stop_status": "حد ضرر نامعتبر است",
        "tp_24h": None, "tp_change_pct": None, "tp_status": "حد سود نامعتبر است",
        "leverage": None, "leverage_status": "اهرم قابل محاسبه نیست",
        "stop_distance_pct": None, "risk_reward": None,
        "stop_reference": "lowest_10x1h" if side == "BUY" else "highest_10x1h",
    }
    try:
        entry_value = float(entry)
    except (TypeError, ValueError, OverflowError):
        entry_value = float("nan")

    risk = None
    if side in ("BUY", "SELL") and np.isfinite(entry_value) and entry_value > 0:
        try:
            if hourly_last10 is None or len(hourly_last10) != 10:
                raise ValueError("ten closed 1h candles unavailable")
            levels = [
                float(row["low"] if side == "BUY" else row["high"])
                for row in hourly_last10
            ]
            if not all(np.isfinite(level) and level > 0 for level in levels):
                raise ValueError("invalid 1h high/low")
            stop = min(levels) if side == "BUY" else max(levels)
            risk_value = entry_value - stop if side == "BUY" else stop - entry_value
            if not np.isfinite(risk_value) or risk_value <= 0:
                raise ValueError("stop is not beyond entry")
            risk = risk_value
            risk_fraction = risk / entry_value
            result.update({
                "stop_loss": stop, "stop_status": "معتبر",
                "stop_distance_pct": risk_fraction * 100.0,
                "leverage": 0.30 / risk_fraction,
                "leverage_status": "محاسبه شد؛ زیان نظری مارجین در استاپ ≈ ۳۰٪",
            })
        except (KeyError, TypeError, ValueError, OverflowError):
            pass

    try:
        if side not in ("BUY", "SELL") or not np.isfinite(entry_value) or entry_value <= 0:
            raise ValueError("invalid signal direction or entry")
        upper = np.asarray(logreg_upper, dtype=float)
        lower = np.asarray(logreg_lower, dtype=float)
        if upper.ndim != 1 or lower.ndim != 1 or len(upper) != len(lower) or len(upper) < 25:
            raise ValueError("300-candle LogReg channel unavailable")
        if not (np.isfinite(upper).all() and np.isfinite(lower).all()):
            raise ValueError("invalid LogReg channel values")
        if np.any(upper <= 0) or np.any(lower <= 0) or np.any(upper <= lower):
            raise ValueError("invalid LogReg upper/lower channel")
        best_distance = None
        best_change_pct = None
        # Exactly 24 one-hour candle intervals. First select the pair with
        # the greatest absolute price distance, then express that pair's slope
        # as a percentage of its starting boundary price.
        for start_index in range(len(upper) - 24):
            first = float(lower[start_index] if side == "BUY" else upper[start_index])
            second = float(upper[start_index + 24] if side == "BUY" else lower[start_index + 24])
            if first <= 0 or second <= 0:
                continue
            distance = second - first if side == "BUY" else first - second
            change_pct = (
                (second / first - 1.0) * 100.0
                if side == "BUY"
                else (second / first - 1.0) * 100.0
            )
            if np.isfinite(distance) and distance > 0 and np.isfinite(change_pct):
                if best_distance is None or distance > best_distance:
                    best_distance = float(distance)
                    best_change_pct = float(change_pct)
        if best_change_pct is None:
            raise ValueError("no valid 24h directional channel slope")
        signed_change_pct = best_change_pct  # already signed by the selected boundary-to-boundary slope
        target = entry_value * (1.0 + signed_change_pct / 100.0)
        if not np.isfinite(target) or target <= 0:
            raise ValueError("invalid target price")
        result.update({
            "tp_24h": float(target),
            "tp_change_pct": float(signed_change_pct),
            "tp_status": "معتبر",
        })
        if risk is not None and risk > 0:
            reward = target - entry_value if side == "BUY" else entry_value - target
            result["risk_reward"] = reward / risk
    except (TypeError, ValueError, OverflowError, FloatingPointError):
        pass
    return result


async def check_entry(session, sem, candidate, market_prices=None):
    symbol, side = candidate["symbol"], candidate["side"]
    async with sem:
        try:
            frame1 = await candles(session, symbol, "1h", LOOKBACK + 35)
            now = pd.Timestamp.now(tz="UTC")
            frame1 = closed_candles(frame1, 60 * 60, now)
            if frame1 is None or len(frame1) < 10:
                return None
            # Preserve the actual latest CLOSED candle. Dropping NaN rows here
            # would silently backfill RSI/MACD confirmation from an older candle.
            latest_lr = indicators(frame1)
            if latest_lr.empty:
                return None
            latest_row = latest_lr.iloc[-1]
            required_latest = ("lr_mid", "lr_slope_pct", "rsi_sig", "macd_sig")
            if any(
                col not in latest_row or not np.isfinite(float(latest_row[col]))
                for col in required_latest
            ):
                return None
            # NEXUS SMC directional fatigue guard: closed 1h candles only.
            # Unknown fatigue data fails closed so no unchecked signal is emitted.
            fatigue = evaluate_hourly_fatigue(
                frame1.reset_index().to_dict("records"),
                "bullish" if side == "BUY" else "bearish",
            )
            if not hourly_fatigue_allows_candidate(fatigue):
                logging.info("%s %s entry rejected: 1h fatigue status=%s (%s)",
                             symbol, side, fatigue.get("status", "unknown"), fatigue.get("reason"))
                return None
            # Refresh the 48h priority using the latest closed hourly candles.
            live_priority_change = _priority_48h_move_for_side(side, _market_change_fields(frame1))
            candidate["priority_48h_change_pct"] = live_priority_change
            candidate["priority_48h_move"] = live_priority_change is not None
            # Recheck the original RSI crossover evidence; only the matching
            # >10% directional-move candidates waive LogReg slope alignment.
            if not rsi_cross_axis_matches_side(candidate):
                logging.info(
                    "%s %s entry rejected: 1h RSI crossover candle is missing or on the wrong LogReg side",
                    symbol, side,
                )
                return None
            # Recheck the signed 1h LogReg slope at signal time. The stored
            # RSI-cross/MACD discovery event remains valid while its fixed box lives;
            # a later oscillator-line recross does not erase a return-to-box setup.
            signal_indicators = indicator_line_snapshot(latest_lr)
            latest_slope = float(latest_lr.lr_slope_pct.iloc[-1])
            if not np.isfinite(latest_slope) or (
                (latest_slope <= 0 if side == "BUY" else latest_slope >= 0)
                and not candidate.get("priority_48h_move")
            ):
                logging.info("%s %s entry rejected: 1h LogReg slope no longer aligned", symbol, side)
                return None
            t15 = candidate.get("trigger_15m_confirmed_at")
            trigger_now = pd.Timestamp.now(tz="UTC")
            if not trigger_15m_event_active(t15, trigger_now):
                return None
            t5 = candidate.get("trigger_5m")
            if not t5:
                return None
            # Entry and zone eligibility use the fresh live Kraken ticker snapshot,
            # never the last completed 10m candle close.
            live_entry = (market_prices or {}).get(symbol)
            entry = None
            try:
                candidate_entry = float(live_entry)
                if np.isfinite(candidate_entry) and candidate_entry > 0:
                    entry = candidate_entry
            except (TypeError, ValueError, OverflowError):
                pass
            if entry is None:
                logging.warning(
                    "%s %s signal continues with unavailable entry price; setup fields will report invalid values",
                    symbol, side,
                )
            # Box location is not a signal-time gate: stage one is unconditional
            # after Top-10 entry, and stage two already required a valid box return.
            if not candidate_signal_window_active(candidate, now):
                return None
            signal_lr_mid = float(latest_lr.lr_mid.iloc[-1])
            last10 = frame1.iloc[-10:].to_dict("records")
            logreg_upper, logreg_lower = logreg_channel_bounds(frame1)
            # TP is based only on the steepest 24h connector between opposite
            # LogReg channel boundaries; the middle line is not used.
            plan = calculate_trade_plan(side, entry, last10, logreg_upper, logreg_lower)
            if plan.get("stop_status") != "معتبر":
                logging.info("%s: signal continues with invalid stop metadata", symbol)
            if plan.get("tp_status") != "معتبر":
                logging.info("%s: signal continues with invalid 24h LogReg target metadata", symbol)
            if plan.get("leverage") is None:
                logging.info("%s: signal continues without a calculable leverage", symbol)
            return {
                "symbol": symbol, "side": side, "hour_candle": candidate["hour_candle"],
                "change_24h_pct": candidate.get("change_24h_pct"),
                "change_1h_pct": candidate.get("change_1h_pct"),
                "rank_score": candidate["rank_score"], "average_score": candidate.get("average_score"),
                "rank": candidate.get("rank"), "logreg_slope_pct": latest_slope,
                "priority_48h_move": candidate.get("priority_48h_move", False),
                "priority_48h_change_pct": candidate.get("priority_48h_change_pct"),
                "price": entry, **signal_indicators,
                "hourly_fatigue_score": fatigue.get("score"),
                "hourly_fatigue_status": fatigue.get("status"),
                "hourly_fatigue_reason": fatigue.get("reason"),
                "hourly_fatigue_evidence_groups": fatigue.get("evidence_group_count"),
                "technical_ratings_all": candidate.get("technical_ratings_all", {}),
                "macd_setup_value": candidate.get("macd_setup_value", candidate.get("macd_value")),
                "macd_setup_signal": candidate.get("macd_setup_signal", candidate.get("macd_signal")),
                "macd_setup_hist_slope": candidate.get("macd_setup_hist_slope", candidate.get("macd_hist_slope")),
                "macd_cross": candidate.get("macd_cross"),
                "macd_cross_value": candidate.get("macd_cross_value"),
                "macd_cross_signal": candidate.get("macd_cross_signal"),
                "macd_cross_zero_position": candidate.get("macd_cross_zero_position"),
                "lr_mid": signal_lr_mid, "trigger_15m": t15, "trigger_5m": t5,
                "rsi_cross": candidate.get("rsi_cross"),
                "rsi_cross_price": candidate.get("rsi_cross_price"),
                "rsi_cross_lr_mid": candidate.get("rsi_cross_lr_mid"),
                "rsi_cross_axis_position": candidate.get("rsi_cross_axis_position"),
                "zone_low": candidate.get("zone_low"), "zone_high": candidate.get("zone_high"),
                "zone_source": candidate.get("zone_source", "unavailable_during_grace"),                "setup_time": candidate.get("setup_time"), "margin_loss_pct": 30.0, **plan,
            }
        except Exception as exc:
            logging.warning("Entry trigger %s: %s", symbol, exc)
            return None


def chart_keyboard(symbols):
    rows = []
    for i in range(0, len(symbols), 2):
        rows.append([{"text": f"📊 {s.replace('PF_', '')}", "callback_data": f"chart|{s}"} for s in symbols[i:i+2]])
    return {"inline_keyboard": rows}


async def send_chart(session, symbol, state=None):
    h1, m30, m15, btc, btc_m30, btc_m15 = await asyncio.gather(
        candles(session, symbol, "1h", 480), candles(session, symbol, "30m", 480),
        candles(session, symbol, "15m", 480), candles(session, "PF_XBTUSD", "1h", 480),
        candles(session, "PF_XBTUSD", "30m", 480), candles(session, "PF_XBTUSD", "15m", 480))
    now = pd.Timestamp.now(tz="UTC")
    def rows(frame, seconds):
        frame = closed_candles(frame, seconds, now)
        if frame is None: return []
        data = frame.reset_index()
        data["time"] = data["time"].astype("int64") // 10**6
        return data.to_dict("records")
    active = (state if state is not None else load_state()).get("active_setups", {}).get(symbol, {})
    zone = None
    if active.get("zone_low") is not None and active.get("zone_high") is not None:
        zone = {
            "side": active.get("side"), "low": float(active["zone_low"]),
            "high": float(active["zone_high"]), "source": active.get("zone_source", "last_10x1h"),
            "created_at": active.get("box_created_at") or active.get("zone_created_at"),
            "valid_until": active.get("zone_valid_until", "34h from box creation"),
        }
    png = render_chart(
        symbol, rows(h1,3600), rows(m30,1800), rows(m15,900), rows(btc,3600),
        zone=zone, btc_m30=rows(btc_m30,1800), btc_m15=rows(btc_m15,900)
    )
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    form = aiohttp.FormData()
    form.add_field("chat_id", chat); form.add_field("caption", f"نمودار درخواستی | {symbol}")
    form.add_field("photo", png, filename=f"{symbol}.png", content_type="image/png")
    current_symbols = [x.get("symbol") for x in load_candidates().get("candidates", []) if x.get("symbol")]
    form.add_field("reply_markup", json.dumps(report_menu_keyboard(current_symbols), ensure_ascii=False))
    async with session.post(f"https://api.telegram.org/bot{token}/sendPhoto", data=form,
                            timeout=aiohttp.ClientTimeout(total=90)) as response:
        response.raise_for_status()
        result = await response.json()
        if not result.get("ok"): raise RuntimeError(f"Telegram sendPhoto failed: {result}")


async def process_telegram_callbacks(session, state):
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), str(os.getenv("TELEGRAM_CHAT_ID", ""))
    if not token or not chat:
        return
    try:
        data = await get_json(
            session, f"https://api.telegram.org/bot{token}/getUpdates",
            {"offset": int(state.get("telegram_offset", 0)), "timeout": 0,
             "allowed_updates": '["message","callback_query"]'}
        )
        for update in sorted(data.get("result", []), key=lambda x: x.get("update_id", 0)):
            state["telegram_offset"] = int(update["update_id"]) + 1
            callback = update.get("callback_query")
            if callback:
                message = callback.get("message") or {}
                if str((message.get("chat") or {}).get("id", "")) != chat:
                    continue
                async with session.post(
                    f"https://api.telegram.org/bot{token}/answerCallbackQuery",
                    json={"callback_query_id": callback.get("id"), "text": "درخواست دریافت شد."},
                    timeout=20
                ) as response:
                    response.raise_for_status()
                action = str(callback.get("data") or "")
                if action.startswith("asset|"):
                    symbol = action.split("|", 1)[1]
                    await handle_asset_callback(session, state, symbol)
                elif action.startswith("chart|"):
                    # Backward compatibility for already-delivered chart buttons.
                    symbol = action.split("|", 1)[1]
                    if symbol.startswith("PF_"):
                        try:
                            await send_chart(session, symbol, state)
                        except Exception as exc:
                            await telegram(session, f"⚠️ ساخت تصویر {symbol} ناموفق بود: {type(exc).__name__}: {str(exc)[:250]}")
                elif action.startswith("report|"):
                    await handle_report_callback(session, state, action.split("|", 1)[1])
                continue

    except Exception as exc:
        logging.warning("Telegram update polling failed: %s", exc)

async def dispatch_scanner_successor(session):
    token = os.getenv("GITHUB_TOKEN")
    repository = os.getenv("GITHUB_REPOSITORY")
    if not token or not repository:
        logging.error("Cannot chain scanner run: GITHUB_TOKEN or GITHUB_REPOSITORY is missing.")
        return False
    url = f"https://api.github.com/repos/{repository}/actions/workflows/scanner.yml/dispatches"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    for attempt in range(5):
        try:
            async with session.post(
                url, json={"ref": "main"}, headers=headers,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as response:
                if response.status in (201, 204):
                    logging.info("Next continuous scanner run dispatched.")
                    return True
                body = await response.text()
                raise RuntimeError(f"GitHub dispatch HTTP {response.status}: {body[:300]}")
        except Exception as exc:
            logging.warning("Scanner successor dispatch attempt %d/5 failed: %s", attempt + 1, exc)
            if attempt < 4:
                await asyncio.sleep(min(30, 2 ** (attempt + 1)))
    logging.error("Scanner successor was not dispatched; guardian will recover it.")
    return False


def tehran_now():
    return datetime.now(timezone.utc).astimezone(TEHRAN).strftime("%Y-%m-%d %H:%M:%S")


async def refresh_signal_basket_triggers(session, sem, candidates, reserve_candidates, state=None):
    """Refresh 15m/5m trigger state for every eligible Top-10 and reserve member once per cycle."""
    basket = build_signal_basket(candidates, reserve_candidates)
    # The basket contains the original candidate dictionaries, so trigger status
    # updates are reflected in both source groups without copying or losing metadata.
    await refresh_candidate_triggers(session, sem, basket, state=state)
    save_candidates._trigger_filter_diagnostics = summarize_trigger_filter_diagnostics(basket)
    return candidates, reserve_candidates


async def main():
    connector = aiohttp.TCPConnector(limit=WORKERS)
    runtime = max(60, int(os.getenv("SCAN_RUNTIME_SECONDS", "210")))
    deadline = time.monotonic() + runtime
    async with aiohttp.ClientSession(connector=connector) as session:
        symbols = await instruments(session)
        logging.info("Loaded %d active PF futures contracts", len(symbols))
        state = load_state()
        # Telegram polling is owned by the independent long-poll listener workflow.
        # The scanner only publishes snapshots and signal reports; it never competes for getUpdates.
        sem = asyncio.Semaphore(WORKERS)
        cycle = 0
        last_top10_publish = 0.0
        last_state_publish = 0.0
        last_top10_signature = None
        while time.monotonic() < deadline:
            cycle += 1
            # The active PF futures universe is loaded once above; every symbol is scanned each cycle.
            logging.info("Cycle %d: scanning all %d active PF futures contracts for 1h crosses", cycle, len(symbols))
            market_prices = await current_market_prices(session)
            if update_archived_signal_tracking(state, market_prices):
                save_state(state)
            logging.info("Received live prices for %d/%d PF contracts", len(market_prices), len(symbols))
            ratings = await fetch_local_technical_ratings(session, symbols, candles, closed_candles, sem, timeframes=("1h",))
            rating_ok = sum(1 for x in ratings.values() if x.get("ratings", {}).get("1h") is not None)
            logging.info("Kraken local Technical Rating 1h available: %d/%d", rating_ok, len(symbols))
            btc_hourly = None
            try:
                btc_frame = await candles(session, 'PF_XBTUSD', '1h', LOOKBACK + 35)
                btc_closed = closed_candles(btc_frame, 3600)
                btc_data = indicators(btc_closed) if btc_closed is not None and len(btc_closed) >= LOOKBACK else None
                btc_hourly = build_btc_signal_context(btc_data, ratings.get('PF_XBTUSD', {}))
            except Exception as exc:
                logging.warning('BTC 1h signal context unavailable: %s', exc)
                btc_hourly = build_btc_signal_context(None, ratings.get('PF_XBTUSD', {}))
            state["filter_diagnostics"] = {}
            hourly = await asyncio.gather(*(
                scan_hourly_symbol(session, sem, s, state, market_prices, ratings) for s in symbols
            ))
            filter_summary = summarize_filter_diagnostics(state.get("filter_diagnostics", {}))
            for side in ("BUY", "SELL"):
                logging.info("1h FILTER %s: %s", side, json.dumps(filter_summary[side], ensure_ascii=False))
            # Rank the complete eligible universe once; only the first ten are displayed.
            # Former Top-10 members displaced by ranking may enter a separate signal-only reserve.
            ranked_all = rank_candidates(hourly, limit=max(1, len(hourly)))
            candidates = ranked_all[:TOP_N]
            reserve_candidates = update_top10_reserve(
                state, ranked_all, candidates
            )
            candidates, reserve_candidates = await refresh_signal_basket_triggers(
                session, sem, candidates, reserve_candidates, state=state
            )
            # Recalculate all six report ratings locally from closed Kraken candles.
            rating_symbols = list(dict.fromkeys(
                [x.get("symbol") for x in candidates + reserve_candidates if x.get("symbol")]
                + ["PF_XBTUSD"]
            ))
            full_ratings = await fetch_local_technical_ratings(
                session, rating_symbols, candles, closed_candles, sem
            )
            for item in candidates + reserve_candidates:
                local = full_ratings.get(item.get("symbol"), {})
                item["technical_ratings_all"] = dict(local.get("ratings") or {})
                item["technical_rating_1h"] = item["technical_ratings_all"].get("1h")
                item["technical_rating_source"] = local.get("source", "Kraken OHLCV local 26-vote")
                item["technical_rating_status"] = local.get("status", "unavailable")
            if btc_hourly is not None:
                btc_hourly["btc_technical_ratings_all"] = dict(
                    (full_ratings.get("PF_XBTUSD", {}).get("ratings") or {})
                )
            save_candidates._diagnostics = filter_summary
            save_candidates(candidates, btc_hourly, reserve_candidates=reserve_candidates)
            snapshot = load_candidates()
            snapshot_signature = "|".join(
                f"{c.get('symbol')}:{c.get('side')}:{c.get('setup_time')}:{c.get('zone_low')}:{c.get('zone_high')}"
                for c in candidates
            )
            publish_clock = time.monotonic()
            if snapshot_signature != last_top10_signature or publish_clock - last_top10_publish >= 300:
                try:
                    published = await publish_repo_json(
                        session, "top10.json", snapshot, "Refresh live top-10 scanner snapshot"
                    )
                    if published is not None:
                        last_top10_signature = snapshot_signature
                        last_top10_publish = time.monotonic()
                except Exception as exc:
                    logging.warning("Top-10 snapshot publish failed: %s", exc)
            # The latest top-10 snapshot is stored silently; the user requests its report from the Telegram button.
            signal_pool = build_signal_basket(candidates, reserve_candidates)
            entries = await asyncio.gather(
                *(check_entry(session, sem, c, market_prices) for c in signal_pool)
            )
            daily_top10_symbols = {
                item.get("symbol") for item in candidates if item.get("symbol")
            }
            for entry in entries:
                if not entry:
                    continue
                # Preserve the daily Top-10 marker in the archived report metadata.
                entry["daily_top10"] = entry.get("symbol") in daily_top10_symbols
                setup_identity = entry.get("setup_time") or entry.get("rsi_cross") or entry["hour_candle"]
                key = f"{entry['symbol']}:{entry['side']}:{setup_identity}"
                if signal_already_sent(
                    state, entry["symbol"], key, entry["side"], setup_identity
                ):
                    continue
                message = format_signal_message(entry, btc_hourly)
                logging.info(message.replace("\n", " | "))
                signal_symbols = list(dict.fromkeys(
                    [x.get("symbol") for x in candidates if x.get("symbol")]
                    + [entry.get("symbol")]
                ))
                delivered = await telegram(session, message, report_menu_keyboard(signal_symbols))
                if delivered:
                    archive_signal(state, entry, key, btc_hourly)
                    state[entry["symbol"]] = key
                    save_state(state)
                    try:
                        published_state = await publish_repo_json(
                            session, "state.json", state, "Persist newly delivered scanner signal"
                        )
                        if published_state is not None:
                            state = published_state
                            save_state(state)
                            last_state_publish = time.monotonic()
                    except Exception as exc:
                        logging.warning("Signal state publish failed: %s", exc)
                    # Images are sent only when the user presses that asset's Telegram button.
            save_state(state)
            state_clock = time.monotonic()
            if state_clock - last_state_publish >= 300:
                try:
                    published_state = await publish_repo_json(
                        session, "state.json", state, "Refresh active scanner state and signal archive"
                    )
                    if published_state is not None:
                        state = published_state
                        save_state(state)
                        last_state_publish = time.monotonic()
                except Exception as exc:
                    logging.warning("Scanner state publish failed: %s", exc)
            remaining = deadline - time.monotonic()
            if remaining > 0:
                await asyncio.sleep(min(POLL_SECONDS, remaining))
        # Queue the next bounded GitHub Actions run before this runner exits.
        await dispatch_scanner_successor(session)


if __name__ == "__main__":
    asyncio.run(main())