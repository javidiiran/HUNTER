"""One-shot historical move-capability audit for selected Kraken Futures contracts."""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone

from app.engine1_market_data import MarketDataEngine
from app.kraken_client import KrakenFuturesClient
from app.move_capability import build_move_capability_profile


TARGETS = {"BTC": ("XBT", "BTC"), "TRX": ("TRX",)}


def select_contracts(instruments):
    selected = {}
    rows = instruments if isinstance(instruments, list) else instruments.get("instruments", [])
    for asset, bases in TARGETS.items():
        matches = []
        for item in rows:
            if not isinstance(item, dict):
                continue
            symbol = str(item.get("symbol", "")).upper()
            if not symbol or not any(base in symbol for base in bases):
                continue
            if item.get("tradeable") is not True:
                continue
            if item.get("isExpired") is True or item.get("expired") is True:
                continue
            if str(item.get("status", "")).lower() in {"inactive", "delisted", "expired", "suspended"}:
                continue
            # Prefer perpetual PF contracts, then other currently tradeable contracts.
            rank = (0 if symbol.startswith("PF_") else 1, 0 if "USD" in symbol else 1, symbol)
            matches.append((rank, symbol))
        if matches:
            selected[asset] = sorted(matches)[0][1]
    return selected


def audit_contract(client, symbol, now_ms):
    payload = client.candles(
        symbol, resolution="1h", tick_type="trade",
        since=now_ms // 1000 - 30 * 24 * 60 * 60,
        until=now_ms // 1000, count=720,
    )
    candles = MarketDataEngine._candles(payload)
    closed = [row for row in candles if row["time"] + 3_600_000 <= now_ms]
    profile = build_move_capability_profile(closed)
    return {
        "symbol": symbol,
        "raw_candle_count": len(candles),
        "completed_candle_count": len(closed),
        "first_candle_utc": datetime.fromtimestamp(closed[0]["time"] / 1000, timezone.utc).isoformat() if closed else None,
        "last_candle_utc": datetime.fromtimestamp(closed[-1]["time"] / 1000, timezone.utc).isoformat() if closed else None,
        "profile": profile,
    }


def main():
    client = KrakenFuturesClient()
    try:
        instruments = client.instruments()
        selected = select_contracts(instruments)
        now_ms = int(time.time() * 1000)
        results = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "window_days_requested": 30,
            "bar_resolution": "1h",
            "method": "same production build_move_capability_profile; completed candles only",
            "selected_contracts": selected,
            "audits": {},
            "errors": {},
        }
        for asset in ("BTC", "TRX"):
            symbol = selected.get(asset)
            if not symbol:
                results["errors"][asset] = "no_tradeable_contract_found"
                continue
            try:
                results["audits"][asset] = audit_contract(client, symbol, now_ms)
            except Exception as exc:
                results["errors"][asset] = f"{type(exc).__name__}: {exc}"
        output = os.getenv("AUDIT_OUTPUT", "move-capability-btc-trx.json")
        with open(output, "w", encoding="utf-8") as handle:
            json.dump(results, handle, ensure_ascii=False, indent=2)
        print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)
        if results["errors"] or len(results["audits"]) != 2:
            return 2
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
