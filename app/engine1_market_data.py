"""Engine 1: normalize Kraken Futures instruments, tickers, L2 and OHLC candles."""
from __future__ import annotations
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from app.models import MarketSnapshot
from app.move_capability import build_move_capability_profile

class MarketDataEngine:
    def __init__(self,client,enrichment_limit=40,candle_resolutions=("1m","5m","15m"),candle_count=200,min_quote_volume_usd=0.0):
        self.client=client; self.enrichment_limit=max(0,int(enrichment_limit))
        self.candle_resolutions=tuple(candle_resolutions); self.candle_count=max(1,int(candle_count))
        self.min_quote_volume_usd=float(min_quote_volume_usd)
        self._move_capability_cache = {}
        self._enrichment_cursor = 0

    def move_capability_profile(self, symbol, now_ms=None):
        """Fetch a bounded 30-day 1h profile only for preliminary candidates; cache for six hours."""
        now_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        cached = self._move_capability_cache.get(str(symbol))
        if cached and now_ms - cached["cached_at_ms"] < cached["ttl_ms"]:
            return dict(cached["profile"])
        try:
            since_seconds = max(0, now_ms // 1000 - 30 * 24 * 60 * 60)
            payload = self.client.candles(
                str(symbol), resolution="1h", since=since_seconds,
                until=now_ms // 1000, count=720
            )
            rows = self._candles(payload)
            closed = [row for row in rows if row["time"] + 3_600_000 <= now_ms]
            profile = build_move_capability_profile(closed)
        except Exception as exc:
            profile = {
                "status": "unavailable", "symbol": str(symbol),
                "reason": f"historical_candles_error:{type(exc).__name__}",
                "history_bars": 0, "history_days": 0.0, "directions": {}
            }
        ttl_ms = 6 * 60 * 60 * 1000 if profile.get("status") == "available" else 10 * 60 * 1000
        self._move_capability_cache[str(symbol)] = {
            "cached_at_ms": now_ms, "ttl_ms": ttl_ms, "profile": dict(profile)
        }
        return dict(profile)

    @staticmethod
    def _items(payload,key):
        if isinstance(payload,list): return payload
        value=payload.get(key) if isinstance(payload,dict) else None
        return value if isinstance(value,list) else []

    @staticmethod
    def _number(source,*keys):
        if not isinstance(source,dict): return None
        for key in keys:
            try:
                value=source.get(key)
                if value is not None:
                    parsed=float(value)
                    if parsed==parsed and abs(parsed)!=float("inf"): return parsed
            except (TypeError,ValueError): pass
        return None

    @staticmethod
    def _levels(payload):
        book=(payload.get("orderBook") or payload.get("orderbook") or payload.get("book") or payload) if isinstance(payload,dict) else {}
        if not isinstance(book,dict): return [],[]
        bids=book.get("bids") or book.get("buy") or []; asks=book.get("asks") or book.get("sell") or []
        return (bids if isinstance(bids,list) else [],asks if isinstance(asks,list) else [])

    @staticmethod
    def _level_values(level):
        if isinstance(level,dict):
            return MarketDataEngine._number(level,"price","priceLevel"),MarketDataEngine._number(level,"qty","size","quantity","volume")
        if isinstance(level,(list,tuple)) and len(level)>=2:
            try: return float(level[0]),float(level[1])
            except (TypeError,ValueError): pass
        return None,None

    @classmethod
    def _depth_quote(cls,levels):
        values=[p*q for p,q in (cls._level_values(x) for x in levels) if p is not None and q is not None and p>0 and q>=0]
        return sum(values) if values else None

    @staticmethod
    def _candles(payload):
        rows=payload.get("candles",[]) if isinstance(payload,dict) else []
        normalized=[]
        for row in rows if isinstance(rows,list) else []:
            if not isinstance(row,dict): continue
            try:
                stamp=int(row["time"])
                # Kraken Charts timestamps are seconds; all internal event times are milliseconds.
                if stamp<10**12: stamp*=1000
                candle={"time":stamp,"open":float(row["open"]),"high":float(row["high"]),
                    "low":float(row["low"]),"close":float(row["close"]),"volume":float(row["volume"])}
            except (KeyError,TypeError,ValueError): continue
            if min(candle["open"],candle["low"],candle["close"])<=0 or candle["high"]<candle["low"]: continue
            normalized.append(candle)
        return sorted(normalized,key=lambda x:x["time"])

    @staticmethod
    def _is_tradeable(instrument,ticker=None):
        if instrument.get("tradeable") is not True: return False
        if instrument.get("isExpired") is True or instrument.get("expired") is True: return False
        if str(instrument.get("status","")).lower() in {"inactive","delisted","expired","suspended"}: return False
        ticker = ticker if isinstance(ticker, dict) else {}
        symbol = str(instrument.get("symbol") or ticker.get("symbol") or "").upper()
        # PF_/PI_ prefixes and the perpetual tag also cover TradFi markets.
        # Exclude those markets from the crypto universe, but retain XAUT:
        # this repository explicitly monitors the Tether Gold perpetual.
        if instrument.get("tradfi") is True and symbol != "PF_XAUTUSD":
            return False
        # This scanner targets perpetual crypto contracts only. PF_ is linear
        # perpetual and PI_ is inverse perpetual; fixed-dated contracts, indices,
        # and options must never enter the coin-discovery universe.
        if not symbol.startswith(("PF_", "PI_")):
            return False
        tag = str(ticker.get("tag") or "").strip().lower()
        if tag and tag != "perpetual":
            return False
        maturity = ticker.get("maturityTime")
        try:
            if maturity is not None and float(maturity) > 0:
                return False
        except (TypeError, ValueError):
            return False
        return ticker.get("suspended") is not True

    def _enrich(self,snapshot):
        errors=[]
        try:
            bids,asks=self._levels(self.client.orderbook(snapshot.symbol))
            snapshot.bid_depth=self._depth_quote(bids); snapshot.ask_depth=self._depth_quote(asks)
            bp=[self._level_values(x)[0] for x in bids]; ap=[self._level_values(x)[0] for x in asks]
            bp=[x for x in bp if x is not None]; ap=[x for x in ap if x is not None]
            if bp: snapshot.bid=max(bp)
            if ap: snapshot.ask=min(ap)
            snapshot.source_status["rest_orderbook"]="ok" if bids and asks else "empty_or_unrecognized"
        except Exception as exc:
            snapshot.source_status["rest_orderbook"]="error"; errors.append(f"orderbook:{type(exc).__name__}:{exc}")
        for resolution in self.candle_resolutions:
            try:
                rows=self._candles(self.client.candles(snapshot.symbol,resolution=resolution))
                snapshot.candles.extend([{**x,"resolution":resolution} for x in rows[-self.candle_count:]])
                snapshot.source_status[f"candles_{resolution}"]="ok" if rows else "empty"
            except Exception as exc:
                snapshot.source_status[f"candles_{resolution}"]="error"
                errors.append(f"candles_{resolution}:{type(exc).__name__}:{exc}")
        snapshot.source_status["enrichment_errors"]=errors
        return snapshot

    def enrich_snapshots(self, snapshots):
        """Enrich a rotating subset after the live WebSocket has already started."""
        if not snapshots:
            return snapshots
        if self.enrichment_limit <= 0:
            for snapshot in snapshots:
                snapshot.source_status["rest_enrichment"] = "disabled"
            return snapshots
        total = len(snapshots)
        limit = min(total, self.enrichment_limit)
        start = self._enrichment_cursor % total
        indices = [(start + i) % total for i in range(limit)]
        selected = [snapshots[i] for i in indices]
        for snapshot in selected:
            snapshot.source_status["rest_enrichment"] = "in_progress"
        # Each snapshot is independent. A small bounded pool prevents 40 symbols
        # multiplied by four sequential REST timeouts from stalling scan cycles.
        with ThreadPoolExecutor(
            max_workers=min(8, len(selected)),
            thread_name_prefix="kraken-rest-enrichment",
        ) as executor:
            list(executor.map(self._enrich, selected))
        for snapshot in selected:
            snapshot.source_status["rest_enrichment"] = "complete"
        self._enrichment_cursor = (start + limit) % total
        selected_ids = {id(snapshot) for snapshot in selected}
        for snapshot in snapshots:
            if id(snapshot) not in selected_ids:
                snapshot.source_status["rest_enrichment"] = "queued_round_robin"
        return snapshots

    def refresh_tickers(self, snapshots):
        """Refresh prices and ticker context after potentially slow REST enrichment."""
        tickers = self._items(self.client.tickers(), "tickers")
        if not tickers:
            raise RuntimeError("Kraken returned no ticker records during refresh")
        tmap = {str(x.get("symbol", "")).upper(): x for x in tickers
                if isinstance(x, dict) and x.get("symbol")}
        now = time.time_ns() // 1_000_000
        for snapshot in snapshots:
            ticker = tmap.get(snapshot.symbol.upper())
            if ticker is None:
                continue
            price = self._number(ticker, "last")
            if price is None or price <= 0:
                price = self._number(ticker, "markPrice", "lastPrice")
            if price is not None and price > 0:
                snapshot.price = price
            snapshot.quote_volume = self._number(ticker, "volumeQuote", "quoteVolume")
            snapshot.trade_count = self._number(ticker, "trades", "tradeCount")
            snapshot.open_interest = self._number(ticker, "openInterest")
            snapshot.funding_rate = self._number(ticker, "fundingRate")
            snapshot.bid = self._number(ticker, "bid")
            snapshot.ask = self._number(ticker, "ask")
            last_time = ticker.get("lastTime")
            age = None
            if isinstance(last_time, str):
                try:
                    age = max(0.0, now / 1000 - datetime.fromisoformat(
                        last_time.replace("Z", "+00:00")).timestamp())
                except ValueError:
                    pass
            snapshot.timestamp_ms = now
            snapshot.source_status.update({
                "ticker_exchange_time": last_time, "ticker_age_seconds": age,
                "tickers_refreshed_after_enrichment": True,
            })
        return snapshots

    def collect(self, enrich=True):
        instruments = self._items(self.client.instruments(), "instruments")
        tickers = self._items(self.client.tickers(), "tickers")
        if not instruments:
            raise RuntimeError("Kraken returned no instrument records")
        if not tickers:
            raise RuntimeError("Kraken returned no ticker records")
        imap = {str(x.get("symbol", "")).upper(): x for x in instruments
                if isinstance(x, dict) and x.get("symbol")}
        tmap = {str(x.get("symbol", "")).upper(): x for x in tickers
                if isinstance(x, dict) and x.get("symbol")}
        now = time.time_ns() // 1_000_000
        snapshots = []
        for symbol, instrument in imap.items():
            ticker = tmap.get(symbol)
            if ticker is None or not self._is_tradeable(instrument, ticker):
                continue
            quote = self._number(ticker, "volumeQuote", "quoteVolume")
            if quote is not None and quote < self.min_quote_volume_usd:
                continue
            last_time = ticker.get("lastTime")
            age = None
            if isinstance(last_time, str):
                try:
                    age = max(0.0, now / 1000 - datetime.fromisoformat(
                        last_time.replace("Z", "+00:00")).timestamp())
                except ValueError:
                    pass
            price = self._number(ticker, "last")
            if price is None or price <= 0:
                price = self._number(ticker, "markPrice", "lastPrice")
            if price is not None and price <= 0:
                price = None
            snapshots.append(MarketSnapshot(
                symbol, now, price=price, quote_volume=quote,
                trade_count=self._number(ticker, "trades", "tradeCount"),
                open_interest=self._number(ticker, "openInterest"),
                funding_rate=self._number(ticker, "fundingRate"),
                bid=self._number(ticker, "bid"), ask=self._number(ticker, "ask"),
                source_status={
                    "instruments": "ok", "tickers": "ok",
                    "ticker_exchange_time": last_time, "ticker_age_seconds": age,
                    "trades": "not_streamed", "orderbook": "not_requested",
                    "contract_type": instrument.get("type"),
                    "is_tradeable": instrument.get("tradeable"),
                }))
        snapshots.sort(key=lambda x: x.quote_volume or 0.0, reverse=True)
        if enrich:
            self.enrich_snapshots(snapshots)
        return snapshots
