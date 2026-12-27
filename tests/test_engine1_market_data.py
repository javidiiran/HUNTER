from app.engine1_market_data import MarketDataEngine

class FakeKraken:
    def __init__(self):self.calls=[]
    def instruments(self):
        return {"instruments":[{"symbol":"PF_BTCUSD","tradeable":True,"type":"flexible_futures"},
            {"symbol":"PF_DEADUSD","tradeable":False}]}
    def tickers(self):
        return {"tickers":[{"symbol":"PF_BTCUSD","last":"50000","bid":"49999","ask":"50001",
            "volumeQuote":"123456","openInterest":"10","fundingRate":"0.0001",
            "lastTime":"2026-12-23T12:00:00.000Z"},{"symbol":"PF_DEADUSD","last":"1","volumeQuote":"999999"}]}
    def orderbook(self,symbol):
        self.calls.append(("book",symbol))
        return {"orderBook":{"bids":[{"price":"49999","qty":"2"}],"asks":[{"price":"50001","qty":"3"}]}}
    def candles(self,symbol,resolution="1m",tick_type="trade",since=None,until=None):
        self.calls.append(("candle",symbol,resolution))
        return {"candles":[{"time":1000,"open":"10","high":"12","low":"9","close":"11","volume":"50"},
            {"time":2000,"open":"11","high":"13","low":"10","close":"12","volume":"60"}]}

def test_engine1_collects_tradeable_contract_and_normalizes_ticker():
    item=MarketDataEngine(FakeKraken(),enrichment_limit=0).collect(enrich=False)[0]
    assert item.symbol=="PF_BTCUSD" and item.price==50000 and item.quote_volume==123456
    assert item.open_interest==10 and item.funding_rate==0.0001
    assert item.bid==49999 and item.ask==50001 and item.source_status["trades"]=="not_streamed"

def test_engine1_enriches_orderbook_and_normalizes_chart_timestamps_to_ms():
    client=FakeKraken();item=MarketDataEngine(client,enrichment_limit=1,candle_resolutions=("1m","5m"),candle_count=1).collect()[0]
    assert item.bid_depth==99998 and item.ask_depth==150003
    assert len(item.candles)==2 and item.candles[0]["resolution"]=="1m"
    assert item.candles[0]["time"]==2000000
    assert item.source_status["rest_orderbook"]=="ok" and ("book","PF_BTCUSD") in client.calls

def test_engine1_rejects_empty_exchange_payloads():
    class Empty:
        def instruments(self):return {"instruments":[]}
        def tickers(self):return {"tickers":[]}
    try:MarketDataEngine(Empty(),enrichment_limit=0).collect()
    except RuntimeError as exc:assert "no instrument" in str(exc)
    else:raise AssertionError("empty API payload must not silently look healthy")



def test_engine1_round_robin_enrichment_reaches_symbols_beyond_top_volume():
    class Multi(FakeKraken):
        def instruments(self):
            return {"instruments":[{"symbol":f"PF_{i}USD","tradeable":True} for i in range(5)]}
        def tickers(self):
            return {"tickers":[{"symbol":f"PF_{i}USD","last":"10","bid":"9.9","ask":"10.1",
                "volumeQuote":str(100-i)} for i in range(5)]}
    client=Multi()
    engine=MarketDataEngine(client,enrichment_limit=2,candle_resolutions=())
    first=engine.collect(enrich=True)
    first_enriched={x.symbol for x in first if x.source_status.get("rest_enrichment")=="complete"}
    second=engine.collect(enrich=True)
    second_enriched={x.symbol for x in second if x.source_status.get("rest_enrichment")=="complete"}
    assert len(first_enriched)==2 and len(second_enriched)==2
    assert first_enriched.isdisjoint(second_enriched)
    third=engine.collect(enrich=True)
    third_enriched={x.symbol for x in third if x.source_status.get("rest_enrichment")=="complete"}
    assert first_enriched | second_enriched | third_enriched == {f"PF_{i}USD" for i in range(5)}



def test_engine1_excludes_dated_futures_indices_and_non_perpetual_tags():
    class Mixed(FakeKraken):
        def instruments(self):
            return {"instruments": [
                {"symbol": "PF_BTCUSD", "tradeable": True},
                {"symbol": "FF_BTCUSD_260327", "tradeable": True},
                {"symbol": "IN_XBTUSD", "tradeable": True},
                {"symbol": "PI_ETHUSD", "tradeable": True},
            ]}
        def tickers(self):
            return {"tickers": [
                {"symbol": "PF_BTCUSD", "tag": "perpetual", "maturityTime": 0,
                 "last": "50000", "volumeQuote": "100000"},
                {"symbol": "FF_BTCUSD_260327", "tag": "quarter", "maturityTime": 1800000000000,
                 "last": "50000", "volumeQuote": "100000"},
                {"symbol": "IN_XBTUSD", "tag": "index", "last": "50000", "volumeQuote": "100000"},
                {"symbol": "PI_ETHUSD", "tag": "perpetual", "maturityTime": 0,
                 "last": "3000", "volumeQuote": "100000"},
            ]}
    symbols = [x.symbol for x in MarketDataEngine(Mixed(), enrichment_limit=0).collect(enrich=False)]
    assert symbols == ["PF_BTCUSD", "PI_ETHUSD"]


def test_engine1_keeps_xaut_perpetual_even_if_exchange_classifies_it_as_tradfi():
    instrument = {
        "symbol": "PF_XAUTUSD", "tradeable": True, "tradfi": True,
    }
    ticker = {
        "symbol": "PF_XAUTUSD", "tag": "perpetual", "maturityTime": 0,
    }
    assert MarketDataEngine._is_tradeable(instrument, ticker) is True


def test_engine1_excludes_tradfi_perpetual_contracts_from_crypto_universe():
    instrument = {
        "symbol": "PF_INTCUSD", "tradeable": True, "tradfi": True,
    }
    ticker = {
        "symbol": "PF_INTCUSD", "tag": "perpetual", "maturityTime": 0,
    }
    assert MarketDataEngine._is_tradeable(instrument, ticker) is False


def test_engine1_rejects_non_perpetual_tag_even_if_symbol_has_pf_prefix():
    instrument = {"symbol": "PF_TESTUSD", "tradeable": True}
    assert MarketDataEngine._is_tradeable(
        instrument, {"symbol": "PF_TESTUSD", "tag": "month", "maturityTime": 1}
    ) is False



def test_engine1_falls_back_to_positive_mark_price_when_last_is_invalid():
    class InvalidLast(FakeKraken):
        def tickers(self):
            return {"tickers": [{
                "symbol": "PF_BTCUSD", "last": "0", "markPrice": "50001",
                "bid": "50000", "ask": "50002", "volumeQuote": "123456",
            }]}
    snapshot = MarketDataEngine(InvalidLast(), enrichment_limit=0).collect(enrich=False)[0]
    assert snapshot.price == 50001



def test_engine1_can_start_live_stream_before_deferred_rest_enrichment():
    client = FakeKraken()
    engine = MarketDataEngine(
        client, enrichment_limit=1, candle_resolutions=("1m",), candle_count=1
    )
    snapshots = engine.collect(enrich=False)
    assert client.calls == []
    assert snapshots[0].source_status.get("rest_enrichment") is None

    engine.enrich_snapshots(snapshots)
    assert ("book", "PF_BTCUSD") in client.calls
    assert ("candle", "PF_BTCUSD", "1m") in client.calls
    assert snapshots[0].source_status["rest_enrichment"] == "complete"


def test_engine1_refreshes_ticker_timestamp_after_deferred_enrichment():
    client = FakeKraken()
    engine = MarketDataEngine(client, enrichment_limit=0)
    snapshots = engine.collect(enrich=False)
    previous_timestamp = snapshots[0].timestamp_ms

    engine.refresh_tickers(snapshots)

    assert snapshots[0].timestamp_ms >= previous_timestamp
    assert snapshots[0].price == 50000
    assert snapshots[0].source_status["tickers_refreshed_after_enrichment"] is True



def test_engine1_rest_enrichment_is_bounded_parallel_not_serial():
    import threading
    import time

    class ConcurrentKraken(FakeKraken):
        def __init__(self):
            super().__init__()
            self.active = 0
            self.max_active = 0
            self.lock = threading.Lock()

        def instruments(self):
            return {"instruments": [
                {"symbol": f"PF_COIN{i}USD", "tradeable": True, "type": "flexible_futures"}
                for i in range(8)
            ]}

        def tickers(self):
            return {"tickers": [
                {"symbol": f"PF_COIN{i}USD", "last": "100", "bid": "99.9",
                 "ask": "100.1", "volumeQuote": str(100000 - i)}
                for i in range(8)
            ]}

        def orderbook(self, symbol):
            with self.lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            try:
                time.sleep(0.03)
                return {"orderBook": {"bids": [[99, 10]], "asks": [[101, 10]]}}
            finally:
                with self.lock:
                    self.active -= 1

    client = ConcurrentKraken()
    engine = MarketDataEngine(client, enrichment_limit=8, candle_resolutions=())
    snapshots = engine.collect(enrich=False)
    engine.enrich_snapshots(snapshots)
    assert len(snapshots) == 8
    assert 1 < client.max_active <= 8
    assert all(x.source_status["rest_enrichment"] == "complete" for x in snapshots)
