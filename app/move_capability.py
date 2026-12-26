"""Historical directional move-capability profile from Kraken Futures hourly candles.

This is a coin-specific suitability modifier, not a forecast or probability.
It measures whether the instrument has historically produced meaningful
12-hour directional excursions, separately for upside and downside.
"""
from math import ceil

HOUR_MS = 60 * 60 * 1000
TARGET_MOVE = 0.10
HORIZON_BARS = 12
WINDOW_STEP_BARS = 12  # non-overlapping 12h windows reduce duplicated evidence
MIN_HISTORY_BARS = 168
MIN_WINDOWS = 40
MIN_P90_EXCURSION = TARGET_MOVE
MIN_TARGET_HIT_RATE = 0.05
MIN_CLOSE_MOVE = 0.05
MIN_CLOSE_HIT_RATE = 0.05


def _percentile(values, fraction):
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    index = max(0, min(len(ordered) - 1, ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def _clamp(value):
    return max(0.0, min(1.0, float(value)))


def build_move_capability_profile(candles):
    """Build 12h +10%/-10% excursion stats from completed, contiguous 1h bars."""
    by_time = {}
    for row in candles or []:
        try:
            stamp = int(row["time"])
            open_price = float(row["open"])
            high = float(row["high"])
            low = float(row["low"])
            close = float(row["close"])
        except (KeyError, TypeError, ValueError):
            continue
        if min(open_price, high, low, close) <= 0 or high < low:
            continue
        by_time[stamp] = {"time": stamp, "high": high, "low": low, "close": close}
    bars = [by_time[key] for key in sorted(by_time)]
    history_days = (
        (bars[-1]["time"] - bars[0]["time"] + HOUR_MS) / 86_400_000
        if len(bars) >= 2 else 0.0
    )
    if len(bars) < MIN_HISTORY_BARS:
        return {
            "status": "insufficient_history", "history_bars": len(bars),
            "history_days": round(history_days, 2), "required_bars": MIN_HISTORY_BARS,
            "required_windows": MIN_WINDOWS, "directions": {}
        }

    up_excursions, down_excursions = [], []
    up_close_excursions, down_close_excursions = [], []
    for index in range(0, len(bars) - HORIZON_BARS, WINDOW_STEP_BARS):
        start = bars[index]
        future = bars[index + 1:index + HORIZON_BARS + 1]
        if len(future) != HORIZON_BARS:
            continue
        expected_times = [start["time"] + HOUR_MS * offset
                          for offset in range(1, HORIZON_BARS + 1)]
        if [row["time"] for row in future] != expected_times:
            continue
        entry = start["close"]
        if entry <= 0:
            continue
        up_excursions.append(max(0.0, max(row["high"] for row in future) / entry - 1.0))
        down_excursions.append(max(0.0, 1.0 - min(row["low"] for row in future) / entry))
        # Close-based excursions reduce false capability from isolated long wicks.
        up_close_excursions.append(max(0.0, max(row["close"] for row in future) / entry - 1.0))
        down_close_excursions.append(max(0.0, 1.0 - min(row["close"] for row in future) / entry))

    if min(len(up_excursions), len(down_excursions)) < MIN_WINDOWS:
        return {
            "status": "insufficient_contiguous_history",
            "history_bars": len(bars), "history_days": round(history_days, 2),
            "valid_windows": min(len(up_excursions), len(down_excursions)),
            "required_windows": MIN_WINDOWS, "directions": {}
        }

    directions = {}
    for label, excursions in (("up", up_excursions), ("down", down_excursions)):
        p75 = _percentile(excursions, 0.75)
        p90 = _percentile(excursions, 0.90)
        target_hits = sum(value >= TARGET_MOVE for value in excursions)
        hit_rate = target_hits / len(excursions)
        close_excursions = up_close_excursions if label == "up" else down_close_excursions
        close_target_hits = sum(value >= MIN_CLOSE_MOVE for value in close_excursions)
        close_hit_rate = close_target_hits / len(close_excursions)
        # A coin must show repeatable intrawindow extremes AND meaningful closes;
        # this filters contracts whose apparent volatility is mostly wick/reversal.
        eligible = (
            p90 >= MIN_P90_EXCURSION
            and hit_rate >= MIN_TARGET_HIT_RATE
            and close_hit_rate >= MIN_CLOSE_HIT_RATE
        )
        raw_score = (
            0.45 * _clamp(p90 / TARGET_MOVE)
            + 0.30 * _clamp(hit_rate / 0.10)
            + 0.25 * _clamp(close_hit_rate / 0.10)
        )
        # Ineligible profiles are capped below the production selection gate.
        # This avoids turning a single rare outlier into "pump capability".
        score = raw_score if eligible else min(raw_score, 0.49)
        directions[label] = {
            "capacity_score": round(score, 4),
            "capacity_eligible": eligible,
            "capacity_rejection_reasons": (
                [] if eligible else
                (["p90_below_10pct_in_12h"] if p90 < MIN_P90_EXCURSION else [])
                + (["12h_target_hit_rate_below_5pct"] if hit_rate < MIN_TARGET_HIT_RATE else [])
                + (["12h_close_move_hit_rate_below_5pct"] if close_hit_rate < MIN_CLOSE_HIT_RATE else [])
            ),
            "p75_excursion": round(p75, 5),
            "p90_excursion": round(p90, 5),
            "target_hits": target_hits,
            "target_hit_rate": round(hit_rate, 5),
            "close_target_move_fraction": MIN_CLOSE_MOVE,
            "close_target_hits": close_target_hits,
            "close_target_hit_rate": round(close_hit_rate, 5),
            "valid_windows": len(excursions),
            "minimum_target_hit_rate": MIN_TARGET_HIT_RATE,
            "minimum_close_target_hit_rate": MIN_CLOSE_HIT_RATE,
            "target_move_fraction": TARGET_MOVE,
            "horizon_hours": HORIZON_BARS,
        }
    return {
        "status": "available", "history_bars": len(bars),
        "history_days": round(history_days, 2),
        "window_step_hours": WINDOW_STEP_BARS,
        "directions": directions,
        "score_type": "historical_move_capacity_modifier_not_probability",
    }
