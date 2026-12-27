"""Research-derived 30-second pump/dump features.

Implements the published short-chunk feature definitions used by
Fantazzini & Xiao (2023): same-millisecond executions are grouped as
rush orders; rolling windows summarize rush volume, trade count, volume,
and close-price statistics. The primary configuration is 30s/60m.
A 30s/7h window is retained only as a sensitivity comparison.

The 3-sigma flag is the paper's cited abnormal-volume screening rule,
not a calibrated probability or a universal guarantee.
"""
from __future__ import annotations

from collections import defaultdict
from math import isfinite, pi, sin, cos, log
from statistics import fmean, pstdev, median
from typing import Iterable


CHUNK_MS = 30_000
WINDOWS = {"1h": 120, "7h": 840}


def _finite(values):
    return [float(x) for x in values if x is not None and isfinite(float(x))]


def _mean_std(values):
    clean = _finite(values)
    if not clean:
        return None, None
    return fmean(clean), (pstdev(clean) if len(clean) > 1 else 0.0)


def _zscore(value, history):
    mean, std = _mean_std(history)
    if value is None or mean is None or std is None:
        return None
    if std <= 1e-12:
        return 0.0 if abs(float(value) - mean) <= 1e-12 else None
    return (float(value) - mean) / std


def _rush_orders(trades, as_of_ms):
    """Return per-30s rush volume/count; executions sharing an exact ms form one rush."""
    by_ms = defaultdict(float)
    for trade in trades or ():
        try:
            stamp = int(trade.get("timestamp_ms", trade.get("time")))
            qty = float(trade["qty"])
            if stamp <= int(as_of_ms) and qty > 0 and isfinite(qty):
                by_ms[stamp] += qty
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
            continue
    volumes = defaultdict(float)
    counts = defaultdict(int)
    for stamp, qty in by_ms.items():
        bucket = stamp // CHUNK_MS * CHUNK_MS
        if qty > 0:
            volumes[bucket] += qty
            counts[bucket] += 1
    earliest = min(by_ms) if by_ms else None
    return volumes, counts, earliest


def _window_stats(rows, rush_volume, rush_count, size, prefix, rush_coverage):
    selected = rows[-size:]
    contiguous = len(selected) == size and all(
        int(b["time"]) - int(a["time"]) == CHUNK_MS
        for a, b in zip(selected, selected[1:])
    )
    if len(selected) < size or not contiguous:
        return {prefix + "_coverage_chunks": len(selected),
                prefix + "_required_chunks": size,
                prefix + "_complete": False,
                prefix + "_contiguous": contiguous}
    volumes = [float(x.get("volume", 0.0)) for x in selected]
    counts = [float(x.get("trades", 0.0)) for x in selected]
    closes = [float(x.get("close", 0.0)) for x in selected]
    rush = ([float(rush_volume.get(int(x["time"]), 0.0)) for x in selected]
            if rush_coverage else [])
    rush_n = ([float(rush_count.get(int(x["time"]), 0.0)) for x in selected]
              if rush_coverage else [])
    result = {prefix + "_coverage_chunks": len(selected),
              prefix + "_required_chunks": size, prefix + "_complete": True,
              prefix + "_rush_trade_coverage": bool(rush_coverage)}
    for name, series in (
        ("rush_volume", rush), ("rush_count", rush_n),
        ("trades", counts), ("volume", volumes), ("close", closes),
    ):
        mean, std = _mean_std(series)
        result[prefix + "_avg_" + name] = mean
        result[prefix + "_std_" + name] = std
    close_mean = result[prefix + "_avg_close"]
    close_std = result[prefix + "_std_close"]
    result[prefix + "_std_close_pct"] = (
        close_std / close_mean if close_mean and close_std is not None else None
    )
    return result


def build_literature_features(candles: Iterable[dict], trades: Iterable[dict],
                              as_of_ms: int, feed_continuous: bool = False,
                              session_started_ms: int | None = None) -> dict:
    """Calculate causal features; synthesize zero-trade chunks only during a healthy stream session."""
    rows = sorted(
        (dict(x) for x in candles or ()
         if x.get("resolution") == "30s"
         and isinstance(x.get("time"), (int, float))
         and int(x["time"]) + CHUNK_MS <= int(as_of_ms)),
        key=lambda x: int(x["time"]),
    )
    # Keep pre-session observations, but only bridge into the new session when
    # the last pre-session chunk ends exactly at its first full chunk. A real gap
    # remains visible to the contiguous-window checks below.
    first_full_chunk = None
    resume_contiguous = False
    if session_started_ms is not None:
        first_full_chunk = ((int(session_started_ms) + CHUNK_MS - 1) // CHUNK_MS) * CHUNK_MS
        pre_session = [x for x in rows if int(x["time"]) < first_full_chunk]
        if pre_session:
            last_pre_session = max(int(x["time"]) for x in pre_session)
            resume_contiguous = last_pre_session + CHUNK_MS == first_full_chunk
    # Remove duplicate timestamps deterministically; the latest supplied row wins.
    unique = {int(x["time"]): x for x in rows}
    rows = [unique[k] for k in sorted(unique)]
    if not rows:
        return {
            "literature_status": "warming_up",
            "literature_1h_complete": False,
            "literature_7h_complete": False,
            "literature_1h_coverage_chunks": 0,
            "literature_1h_required_chunks": WINDOWS["1h"],
            "literature_7h_coverage_chunks": 0,
            "literature_7h_required_chunks": WINDOWS["7h"],
            "literature_1h_volume_z": None,
            "literature_1h_trades_z": None,
            "literature_1h_rush_volume_z": None,
            "literature_1h_volume_3sigma": False,
            "literature_1h_trades_3sigma": False,
            "literature_1h_rush_volume_3sigma": False,
            "literature_1h_rush_trade_coverage": False,
            "literature_compression_available": False,
            "literature_compression_ratio": None,
            "literature_compression_below_prior_7h_median": False,
        }
    # The trade channel emits bars only when a trade occurs. During a verified,
    # uninterrupted session, materialize empty 30s intervals as zero activity.
    # This gives the 3-sigma baseline its true time denominator rather than
    # silently treating 120 sparse active bars as one hour.
    if feed_continuous:
        latest_completed = (int(as_of_ms) // CHUNK_MS) * CHUNK_MS - CHUNK_MS
        by_time = {int(x["time"]): x for x in rows}
        expanded = []
        last_close = None
        for bucket in range(int(rows[0]["time"]), latest_completed + 1, CHUNK_MS):
            row = by_time.get(bucket)
            if row is not None:
                last_close = float(row.get("close", 0.0))
                expanded.append(row)
            elif last_close is not None:
                if first_full_chunk is not None and bucket < first_full_chunk:
                    continue
                if bucket == first_full_chunk and not resume_contiguous:
                    # Do not carry a pre-disconnect close across an unknown gap.
                    last_close = None
                    continue
                expanded.append({
                    "time": bucket, "resolution": "30s",
                    "open": last_close, "high": last_close, "low": last_close,
                    "close": last_close, "volume": 0.0, "trades": 0,
                    "synthetic_no_trade_chunk": True,
                })
        if expanded:
            rows = expanded
    expected_last_start = (int(as_of_ms) // CHUNK_MS) * CHUNK_MS - CHUNK_MS
    if not rows or int(rows[-1]["time"]) != expected_last_start:
        return {
            "literature_status": "stale_current_chunk",
            "literature_1h_complete": False,
            "literature_7h_complete": False,
            "literature_1h_coverage_chunks": min(len(rows), WINDOWS["1h"]),
            "literature_1h_required_chunks": WINDOWS["1h"],
            "literature_7h_coverage_chunks": min(len(rows), WINDOWS["7h"]),
            "literature_7h_required_chunks": WINDOWS["7h"],
            "literature_1h_volume_z": None,
            "literature_1h_trades_z": None,
            "literature_1h_rush_volume_z": None,
            "literature_1h_volume_3sigma": False,
            "literature_1h_trades_3sigma": False,
            "literature_1h_rush_volume_3sigma": False,
            "literature_1h_rush_trade_coverage": False,
            "literature_compression_available": False,
            "literature_compression_ratio": None,
            "literature_compression_below_prior_7h_median": False,
        }
    rush_volume, rush_count, earliest_trade_ms = _rush_orders(trades, as_of_ms)
    current = rows[-1]
    result = {
        "literature_status": "ready",
        "literature_chunk_seconds": 30,
        "literature_current_chunk_ms": int(current["time"]),
        "literature_current_volume": float(current.get("volume", 0.0)),
        "literature_current_trades": float(current.get("trades", 0.0)),
        "literature_current_rush_volume": float(rush_volume.get(int(current["time"]), 0.0)),
        "literature_current_rush_count": int(rush_count.get(int(current["time"]), 0)),
    }
    for label, size in WINDOWS.items():
        prefix = "literature_" + label
        # Rush-order statistics are complete only if the trade buffer reaches
        # the first of the size prior chunks (excluding the current chunk).
        rush_coverage = (
            earliest_trade_ms is not None
            and len(rows) >= size + 1
            # The first prior chunk ends where the second prior chunk begins.
            # A trade exactly at that boundary belongs to the second chunk.
            and earliest_trade_ms < int(rows[-size]["time"])
        )
        result.update(_window_stats(rows, rush_volume, rush_count, size, prefix, rush_coverage))
        history_window = rows[-(size + 1):]
        history_contiguous = len(history_window) == size + 1 and all(
            int(b["time"]) - int(a["time"]) == CHUNK_MS
            for a, b in zip(history_window, history_window[1:])
        )
        if history_contiguous:
            history = rows[-(size + 1):-1]
            history_rush = ([rush_volume.get(int(x["time"]), 0.0) for x in history]
                            if rush_coverage else [])
            history_trades = [float(x.get("trades", 0.0)) for x in history]
            history_volume = [float(x.get("volume", 0.0)) for x in history]
            result[prefix + "_volume_z"] = _zscore(current.get("volume", 0.0), history_volume)
            result[prefix + "_trades_z"] = _zscore(current.get("trades", 0.0), history_trades)
            result[prefix + "_rush_volume_z"] = (
                _zscore(rush_volume.get(int(current["time"]), 0.0), history_rush)
                if rush_coverage else None
            )
            result[prefix + "_volume_3sigma"] = (
                result[prefix + "_volume_z"] is not None
                and result[prefix + "_volume_z"] >= 3.0
            )
            result[prefix + "_trades_3sigma"] = (
                result[prefix + "_trades_z"] is not None
                and result[prefix + "_trades_z"] >= 3.0
            )
            result[prefix + "_rush_volume_3sigma"] = (
                result[prefix + "_rush_volume_z"] is not None
                and result[prefix + "_rush_volume_z"] >= 3.0
            )
        else:
            for suffix in ("volume_z", "trades_z", "rush_volume_z"):
                result[prefix + "_" + suffix] = None
            for suffix in ("volume_3sigma", "trades_3sigma", "rush_volume_3sigma"):
                result[prefix + "_" + suffix] = False

    # Quiet-compression context: compare the immediately preceding complete 1h realized
    # volatility with the median of the seven immediately preceding 1h blocks.
    # This is an empirical within-symbol rank, not a universal volatility cutoff.
    compression = {"literature_compression_available": False,
                   "literature_compression_ratio": None,
                   "literature_compression_below_prior_7h_median": False}
    if len(rows) >= 961:
        window = rows[-961:-1]
        contiguous = all(
            int(b["time"]) - int(a["time"]) == CHUNK_MS
            for a, b in zip(window, window[1:])
        )
        if contiguous:
            def realized_vol(block):
                closes = [float(x.get("close", 0.0)) for x in block]
                if any(value <= 0 or not isfinite(value) for value in closes):
                    return None
                returns = [log(b / a) for a, b in zip(closes, closes[1:])]
                return (sum(value * value for value in returns) ** 0.5) if returns else None
            prior_vols = [
                realized_vol(window[i:i + 120])
                for i in range(0, 840, 120)
            ]
            current_vol = realized_vol(window[840:960])
            prior_vols = [value for value in prior_vols if value is not None]
            baseline = median(prior_vols) if len(prior_vols) == 7 else None
            ratio = current_vol / baseline if current_vol is not None and baseline and baseline > 0 else None
            compression.update({
                "literature_compression_available": ratio is not None,
                "literature_compression_current_1h_realized_volatility": current_vol,
                "literature_compression_prior_7h_median_realized_volatility": baseline,
                "literature_compression_ratio": ratio,
                "literature_compression_below_prior_7h_median": ratio is not None and ratio <= 1.0,
                "literature_compression_baseline_hours": len(prior_vols),
            })
    result.update(compression)

    stamp = min((int(t.get("timestamp_ms", t.get("time", as_of_ms)))
                 for t in (trades or ())
                 if isinstance(t, dict)
                 and int(t.get("timestamp_ms", t.get("time", as_of_ms))) // CHUNK_MS
                 == int(current["time"]) // CHUNK_MS), default=int(current["time"]))
    minute_of_day = (stamp // 60_000) % (24 * 60)
    angle = 2.0 * pi * minute_of_day / (24 * 60)
    result["literature_hour_sin"] = sin(angle)
    result["literature_hour_cos"] = cos(angle)
    result["literature_minute_sin"] = sin(2.0 * pi * (minute_of_day % 60) / 60.0)
    result["literature_minute_cos"] = cos(2.0 * pi * (minute_of_day % 60) / 60.0)
    result["literature_rush_definition"] = "sum of execution quantity sharing the same exchange millisecond"
    result["literature_primary_window"] = "30s_chunks_rolling_1h"
    return result
