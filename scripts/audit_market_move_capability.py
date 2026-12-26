"""30-day Kraken Futures market-wide historical move-capability audit.

Uses the exact production capability profile on completed 1h candles for every
currently tradeable crypto PF/PI contract. No live signals or orders.
"""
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
from app.move_capability import build_move_capability_profile
from research.kraken_weekly_walkforward import is_crypto_contract

DAYS = int(os.getenv("AUDIT_DAYS", "30"))
WORKERS = max(1, min(10, int(os.getenv("AUDIT_WORKERS", "6"))))
OUT = Path(os.getenv("AUDIT_OUTPUT_DIR", "market-capability-audit"))


def fetch_profile(client, symbol, now_ms):
    payload = client.candles(
        symbol, resolution="1h", tick_type="trade",
        since=now_ms // 1000 - DAYS * 86400,
        until=now_ms // 1000, count=DAYS * 24,
    )
    rows = MarketDataEngine._candles(payload)
    closed = [row for row in rows if row["time"] + 3_600_000 <= now_ms]
    profile = build_move_capability_profile(closed)
    return {
        "symbol": symbol,
        "raw_candle_count": len(rows),
        "completed_candle_count": len(closed),
        "first_candle_utc": datetime.fromtimestamp(closed[0]["time"] / 1000, timezone.utc).isoformat() if closed else None,
        "last_candle_utc": datetime.fromtimestamp(closed[-1]["time"] / 1000, timezone.utc).isoformat() if closed else None,
        "profile": profile,
    }


def direction_row(item, direction):
    profile = item.get("profile") or {}
    stats = (profile.get("directions") or {}).get(direction) or {}
    return {
        "symbol": item["symbol"],
        "history_status": profile.get("status", "error"),
        "history_days": profile.get("history_days"),
        "history_bars": profile.get("history_bars", item.get("completed_candle_count", 0)),
        "valid_windows": stats.get("valid_windows"),
        "capacity_eligible": stats.get("capacity_eligible"),
        "capacity_score": stats.get("capacity_score"),
        "p75_excursion_pct": round(stats.get("p75_excursion", 0) * 100, 3) if stats else None,
        "p90_excursion_pct": round(stats.get("p90_excursion", 0) * 100, 3) if stats else None,
        "target_hit_rate_pct": round(stats.get("target_hit_rate", 0) * 100, 3) if stats else None,
        "close_hit_rate_pct": round(stats.get("close_target_hit_rate", 0) * 100, 3) if stats else None,
        "target_hits": stats.get("target_hits"),
        "rejection_reasons": "|".join(stats.get("capacity_rejection_reasons", [])),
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

        now_ms = int(time.time() * 1000)
        results, errors = {}, {}
        print(f"Auditing {len(symbols)} tradeable Kraken crypto contracts; {DAYS}d of 1h history; workers={WORKERS}", flush=True)
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futures = {pool.submit(fetch_profile, client, symbol, now_ms): symbol for symbol in symbols}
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
        pump = sorted((direction_row(x, "up") for x in audits),
                      key=lambda x: (x["capacity_score"] if x["capacity_score"] is not None else -1,
                                     x["p90_excursion_pct"] if x["p90_excursion_pct"] is not None else -1),
                      reverse=True)
        dump = sorted((direction_row(x, "down") for x in audits),
                      key=lambda x: (x["capacity_score"] if x["capacity_score"] is not None else -1,
                                     x["p90_excursion_pct"] if x["p90_excursion_pct"] is not None else -1),
                      reverse=True)
        eligible_up = sum(x["capacity_eligible"] is True for x in pump)
        eligible_down = sum(x["capacity_eligible"] is True for x in dump)
        summary = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": "Kraken Futures public trade candles",
            "method": "same production build_move_capability_profile; completed 1h candles; non-overlapping 12h windows",
            "days_requested": DAYS,
            "contracts_discovered": len(symbols),
            "contracts_profiled": len(results),
            "request_errors": errors,
            "coverage_complete": not errors and len(results) == len(symbols),
            "pump_eligible_count": eligible_up,
            "dump_eligible_count": eligible_down,
            "pump_eligible_symbols": [x["symbol"] for x in pump if x["capacity_eligible"] is True],
            "dump_eligible_symbols": [x["symbol"] for x in dump if x["capacity_eligible"] is True],
            "btc_trx_examples": {
                s: results[s] for s in results if any(tag in s for tag in ("XBT", "TRX"))
            },
            "top_pump_capacity": pump[:25],
            "top_dump_capacity": dump[:25],
            "all_profiles": audits,
        }
        (OUT / "market-capability-audit.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        for name, rows in (("pump-ranking.csv", pump), ("dump-ranking.csv", dump)):
            with (OUT / name).open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["symbol"])
                writer.writeheader()
                writer.writerows(rows)
        print(json.dumps({k: v for k, v in summary.items()
                          if k not in ("all_profiles", "btc_trx_examples", "top_pump_capacity", "top_dump_capacity")},
                         ensure_ascii=False, indent=2), flush=True)
        print("TOP PUMP: " + ", ".join(
            f'{x["symbol"]}({x["p90_excursion_pct"]}%)' for x in pump[:15]), flush=True)
        print("TOP DUMP: " + ", ".join(
            f'{x["symbol"]}({x["p90_excursion_pct"]}%)' for x in dump[:15]), flush=True)
        print("BTC/TRX rows: " + json.dumps(summary["btc_trx_examples"], ensure_ascii=False), flush=True)
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
