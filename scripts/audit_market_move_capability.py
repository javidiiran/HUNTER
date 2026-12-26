"""90-day market-wide capability audit with chronological out-of-sample validation."""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from app.engine1_market_data import MarketDataEngine
from app.kraken_client import KrakenFuturesClient
from app.move_capability import HOUR_MS, HORIZON_BARS, TARGET_MOVE, WINDOW_STEP_BARS, build_move_capability_profile
from research.kraken_weekly_walkforward import is_crypto_contract

DAYS = int(os.getenv("AUDIT_DAYS", "90"))
TRAIN_DAYS = int(os.getenv("AUDIT_TRAIN_DAYS", "60"))
PAGE_BARS = 720
MAX_PAGES = 6
WORKERS = max(1, min(10, int(os.getenv("AUDIT_WORKERS", "6"))))
OUT = Path(os.getenv("AUDIT_OUTPUT_DIR", "market-capability-audit"))


def fetch_hourly_history(client, symbol, start_s, end_s):
    """Page Kraken chart candles; advance from last timestamp and deduplicate."""
    url_args = dict(resolution="1h", tick_type="trade")
    cursor = int(start_s)
    by_time = {}
    pages = 0
    more = True
    while cursor < end_s and pages < MAX_PAGES and more:
        payload = client.candles(
            symbol, **url_args, since=cursor, until=end_s, count=PAGE_BARS
        )
        rows = MarketDataEngine._candles(payload)
        pages += 1
        for row in rows:
            if start_s * 1000 <= row["time"] < end_s * 1000:
                by_time[row["time"]] = row
        more = bool(payload.get("more_candles"))
        if not rows:
            break
        next_cursor = max(row["time"] for row in rows) // 1000 + 3600
        if next_cursor <= cursor:
            raise RuntimeError(f"candle pagination did not advance for {symbol}")
        cursor = next_cursor
    rows = [by_time[key] for key in sorted(by_time)]
    expected = max(0, (end_s - start_s) // 3600)
    coverage = len(rows) / expected if expected else 0.0
    return rows, {
        "pages": pages, "expected_bars": expected, "received_bars": len(rows),
        "coverage_fraction": round(min(1.0, coverage), 4),
        "pagination_complete": not more and cursor >= end_s,
    }


def history_coverage_complete(coverage):
    """Require both a finished pagination cursor and at least 95% hourly coverage."""
    return bool(coverage.get("pagination_complete")) and float(coverage.get("coverage_fraction", 0.0)) >= 0.95


def market_coverage_acceptable(discovered, usable, minimum_fraction=0.90):
    """Allow a clearly-labelled partial audit when >=90% of the universe is usable."""
    return discovered > 0 and usable / discovered >= minimum_fraction


def evaluate_holdout(candles, direction):
    """Non-overlapping 12h forward outcomes; no information from after entry."""
    sign = 1 if direction == "up" else -1
    excursions, close_excursions = [], []
    hits = close_hits = 0
    windows = 0
    for index in range(0, len(candles) - HORIZON_BARS, WINDOW_STEP_BARS):
        start = candles[index]
        future = candles[index + 1:index + HORIZON_BARS + 1]
        if len(future) != HORIZON_BARS:
            continue
        if any(future[j]["time"] - future[j - 1]["time"] != HOUR_MS
               for j in range(1, len(future))):
            continue
        if future[0]["time"] - start["time"] != HOUR_MS:
            continue
        entry = start["close"]
        if entry <= 0:
            continue
        if sign > 0:
            excursion = max(0.0, max(x["high"] for x in future) / entry - 1)
            close_excursion = max(0.0, max(x["close"] for x in future) / entry - 1)
        else:
            excursion = max(0.0, 1 - min(x["low"] for x in future) / entry)
            close_excursion = max(0.0, 1 - min(x["close"] for x in future) / entry)
        excursions.append(excursion)
        close_excursions.append(close_excursion)
        hits += excursion >= TARGET_MOVE
        close_hits += close_excursion >= 0.05
        windows += 1
    if not windows:
        return {"valid_windows": 0, "target_hit_rate": None,
                "close_hit_rate": None, "p90_excursion_pct": None}
    ordered = sorted(excursions)
    p90 = ordered[max(0, min(len(ordered)-1, int(__import__("math").ceil(.90*len(ordered))-1)))]
    return {
        "valid_windows": windows, "target_hits": hits,
        "target_hit_rate": round(hits / windows, 5),
        "close_target_hits": close_hits,
        "close_hit_rate": round(close_hits / windows, 5),
        "p90_excursion_pct": round(p90 * 100, 3),
    }


def fetch_profile(client, symbol, now_s):
    start_s = now_s - DAYS * 86400
    rows, coverage = fetch_hourly_history(client, symbol, start_s, now_s)
    now_ms = now_s * 1000
    closed = [row for row in rows if row["time"] + HOUR_MS <= now_ms]
    split_ms = (start_s + TRAIN_DAYS * 86400) * 1000
    train = [row for row in closed if row["time"] < split_ms]
    holdout = [row for row in closed if row["time"] >= split_ms]
    profile = build_move_capability_profile(train)
    holdout_stats = {direction: evaluate_holdout(holdout, direction)
                     for direction in ("up", "down")}
    return {
        "symbol": symbol, "raw_candle_count": len(rows),
        "completed_candle_count": len(closed), "history_coverage": coverage,
        "first_candle_utc": datetime.fromtimestamp(closed[0]["time"] / 1000, timezone.utc).isoformat() if closed else None,
        "last_candle_utc": datetime.fromtimestamp(closed[-1]["time"] / 1000, timezone.utc).isoformat() if closed else None,
        "train_start_utc": datetime.fromtimestamp(train[0]["time"] / 1000, timezone.utc).isoformat() if train else None,
        "holdout_start_utc": datetime.fromtimestamp(holdout[0]["time"] / 1000, timezone.utc).isoformat() if holdout else None,
        "train_profile": profile, "holdout": holdout_stats,
    }


def training_ranking_key(row):
    """Rank using training data only; holdout metrics must never affect selection."""
    return (
        row["train_capacity_score"] if row["train_capacity_score"] is not None else -1,
        row["train_p90_excursion_pct"] if row["train_p90_excursion_pct"] is not None else -1,
        row["train_target_hit_rate_pct"] if row["train_target_hit_rate_pct"] is not None else -1,
    )


def direction_row(item, direction):
    profile = item.get("train_profile") or {}
    train = (profile.get("directions") or {}).get(direction) or {}
    holdout = (item.get("holdout") or {}).get(direction) or {}
    return {
        "symbol": item["symbol"],
        "train_status": profile.get("status", "error"),
        "train_days": profile.get("history_days"),
        "train_windows": train.get("valid_windows"),
        "train_capacity_eligible": train.get("capacity_eligible"),
        "train_capacity_score": train.get("capacity_score"),
        "train_p90_excursion_pct": round(train.get("p90_excursion", 0) * 100, 3) if train else None,
        "train_target_hit_rate_pct": round(train.get("target_hit_rate", 0) * 100, 3) if train else None,
        "holdout_windows": holdout.get("valid_windows"),
        "holdout_p90_excursion_pct": holdout.get("p90_excursion_pct"),
        "holdout_target_hit_rate_pct": round(holdout["target_hit_rate"] * 100, 3) if holdout.get("target_hit_rate") is not None else None,
        "holdout_close_hit_rate_pct": round(holdout["close_hit_rate"] * 100, 3) if holdout.get("close_hit_rate") is not None else None,
        "holdout_target_hits": holdout.get("target_hits"),
        "holdout_close_target_hits": holdout.get("close_target_hits"),
        "history_coverage_pct": round(item["history_coverage"]["coverage_fraction"] * 100, 2),
        "pagination_complete": item["history_coverage"]["pagination_complete"],
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    client = KrakenFuturesClient()
    try:
        payload = client.instruments()
        instruments = payload if isinstance(payload, list) else payload.get("instruments", [])
        symbols = sorted({str(x.get("symbol", "")).upper() for x in instruments
                          if isinstance(x, dict) and is_crypto_contract(x)})
        if not symbols:
            raise RuntimeError("Kraken returned no currently tradeable crypto PF/PI contracts")
        now_s = int(time.time())
        results, errors = {}, {}
        print(f"90-day audit: {len(symbols)} contracts; train={TRAIN_DAYS}d; holdout={DAYS-TRAIN_DAYS}d; workers={WORKERS}", flush=True)
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futures = {pool.submit(fetch_profile, client, symbol, now_s): symbol for symbol in symbols}
            for future in as_completed(futures):
                symbol = futures[future]
                try:
                    results[symbol] = future.result()
                except Exception as exc:
                    errors[symbol] = f"{type(exc).__name__}: {exc}"
                done = len(results) + len(errors)
                if done % 20 == 0 or done == len(symbols):
                    print(f"Historical profiles {done}/{len(symbols)}; request_errors={len(errors)}", flush=True)
        audits = [results[s] for s in sorted(results)]
        complete_audits = [x for x in audits if history_coverage_complete(x["history_coverage"])]
        incomplete_symbols = sorted(set(errors) | {x["symbol"] for x in audits
            if not history_coverage_complete(x["history_coverage"])})
        pump = sorted((direction_row(x, "up") for x in complete_audits),
                      key=training_ranking_key, reverse=True)
        dump = sorted((direction_row(x, "down") for x in complete_audits),
                      key=training_ranking_key, reverse=True)
        def eligible(rows):
            return [x for x in rows if x["train_capacity_eligible"] is True]
        summary = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": "Kraken Futures public trade candles",
            "method": "chronological 60d train / 30d holdout; train uses production 12h profile; holdout uses non-overlapping 12h windows",
            "days_requested": DAYS, "train_days": TRAIN_DAYS, "holdout_days": DAYS - TRAIN_DAYS,
            "contracts_discovered": len(symbols), "contracts_profiled": len(results),
            "request_errors": errors,
            "coverage_complete": len(complete_audits) == len(symbols) and not errors,
            "coverage_status": "complete" if len(complete_audits) == len(symbols) and not errors else "partial",
            "coverage_incomplete_symbols": incomplete_symbols,
            "usable_contracts_count": len(complete_audits),
            "usable_coverage_fraction": round(len(complete_audits) / len(symbols), 4),
            "audit_acceptable": market_coverage_acceptable(len(symbols), len(complete_audits)),
            "pump_train_eligible_count": len(eligible(pump)),
            "dump_train_eligible_count": len(eligible(dump)),
            "pump_train_eligible_symbols": [x["symbol"] for x in eligible(pump)],
            "dump_train_eligible_symbols": [x["symbol"] for x in eligible(dump)],
            "ranking_scope": "complete-coverage symbols only; top_*_walkforward includes all capacity scores, eligible-only lists are separate",
            "top_pump_walkforward": pump[:25], "top_dump_walkforward": dump[:25],
            "top_pump_train_eligible_walkforward": eligible(pump)[:25],
            "top_dump_train_eligible_walkforward": eligible(dump)[:25],
            "btc_trx_examples": {s: results[s] for s in ("PF_XBTUSD", "PF_TRXUSD") if s in results},
            "all_profiles": audits,
        }
        (OUT / "market-capability-90d-walkforward.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        for name, rows in (("pump-90d-walkforward.csv", pump), ("dump-90d-walkforward.csv", dump)):
            with (OUT / name).open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["symbol"])
                writer.writeheader(); writer.writerows(rows)
        print(json.dumps({k:v for k,v in summary.items() if k not in ("all_profiles","top_pump_walkforward","top_dump_walkforward")}, ensure_ascii=False, indent=2), flush=True)
        print("TOP PUMP TRAIN-ELIGIBLE -> HOLDOUT: " + ", ".join(f'{x["symbol"]}({x["holdout_target_hit_rate_pct"]}%)' for x in eligible(pump)[:15]), flush=True)
        print("TOP DUMP TRAIN-ELIGIBLE -> HOLDOUT: " + ", ".join(f'{x["symbol"]}({x["holdout_target_hit_rate_pct"]}%)' for x in eligible(dump)[:15]), flush=True)
        print("BTC/TRX: " + json.dumps(summary["btc_trx_examples"], ensure_ascii=False), flush=True)
        return 0 if summary["audit_acceptable"] else 2
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
