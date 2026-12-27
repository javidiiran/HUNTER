from decimal import Decimal
from app.kraken_stream import KrakenMarketStream

def test_trade_is_normalized_and_aggregated_once():
    stream=KrakenMarketStream()
    trade={"symbol":"PF_TESTUSD","timestamp":"2026-01-01T00:00:10Z","qty":2,"price":100,"side":"buy","trade_id":1}
    stream._record_trade(trade);stream._record_trade(trade)
    bars=stream.candles("PF_TESTUSD","1m")
    assert len(bars)==1 and bars[0]["volume"]==2 and bars[0]["trades"]==1

def test_trade_stream_builds_30s_bars_for_high_frequency_activity():
    stream=KrakenMarketStream()
    stream._record_trade({"symbol":"PF_TESTUSD","timestamp":"2026-01-01T00:00:10Z","qty":1,"price":100,"side":"buy","trade_id":1})
    stream._record_trade({"symbol":"PF_TESTUSD","timestamp":"2026-01-01T00:00:40Z","qty":2,"price":101,"side":"sell","trade_id":2})
    bars=stream.candles("PF_TESTUSD","30s")
    assert len(bars)==2 and bars[0]["volume"]==1 and bars[1]["volume"]==2

def test_out_of_order_trade_snapshot_updates_correct_minute_bars():
    stream=KrakenMarketStream()
    stream._record_trade({"symbol":"PF_TESTUSD","timestamp":"2026-01-01T00:02:10Z","qty":1,"price":102,"side":"buy","trade_id":2})
    stream._record_trade({"symbol":"PF_TESTUSD","timestamp":"2026-01-01T00:01:10Z","qty":1,"price":101,"side":"sell","trade_id":1})
    bars=stream.candles("PF_TESTUSD","1m")
    assert [x["time"] for x in bars]==[1767225660000,1767225720000]

def test_book_checksum_digits_keep_decimal_scale():
    assert KrakenMarketStream._digits("0.00100000")=="100000"
    assert KrakenMarketStream._digits("45285.2")=="452852"

def test_book_update_computes_top_of_book_ofi_after_checksum():
    stream=KrakenMarketStream()
    book={"bids":{Decimal("99"):Decimal("10")},"asks":{Decimal("101"):Decimal("10")}}
    snap={"symbol":"PF_TESTUSD","bids":[{"price":Decimal("99"),"qty":Decimal("10")}],
        "asks":[{"price":Decimal("101"),"qty":Decimal("10")}],"checksum":stream._checksum(book)}
    stream._apply_book(snap,"snapshot")
    book2={"bids":{Decimal("99"):Decimal("12")},"asks":{Decimal("101"):Decimal("10")}}
    update={"symbol":"PF_TESTUSD","bids":[{"price":Decimal("99"),"qty":Decimal("12")}],
        "asks":[],"checksum":stream._checksum(book2)}
    stream._apply_book(update,"update")
    assert stream._book_valid["PF_TESTUSD"] is True
    assert stream._book_updates["PF_TESTUSD"][-1]["bid_delta"]==2.0


def test_unified_ws_top_level_acknowledgements_are_tracked_per_symbol():
    import json
    stream=KrakenMarketStream()
    stream._symbols=["PF_TESTUSD"]
    stream._on_message(None,json.dumps({"method":"subscribe","result":{"channel":"trade","symbol":"PF_TESTUSD"},"success":True}))
    stream._on_message(None,json.dumps({"method":"subscribe","result":{"channel":"book","symbol":"PF_TESTUSD"},"success":True}))
    assert stream.symbol_status("PF_TESTUSD")=="disconnected"
    stream._on_message(None,json.dumps({"channel":"heartbeat"}))
    assert stream.symbol_status("PF_TESTUSD")=="connected"
    assert stream.status=="connected"


def test_unified_ws_subscription_error_is_not_mistaken_for_connected():
    import json
    stream=KrakenMarketStream()
    stream._symbols=["PF_TESTUSD"]
    stream._on_message(None,json.dumps({"method":"subscribe","result":{"channel":"trade","symbol":"PF_TESTUSD"},"success":False,"error":"Unknown symbol"}))
    assert stream.symbol_status("PF_TESTUSD")=="subscription_error"
    assert "Unknown symbol" in stream.last_error


def test_reconnect_discards_old_order_book_and_subscription_state():
    stream=KrakenMarketStream()
    stream._books["PF_TESTUSD"]={"bids":{},"asks":{}}
    stream._book_valid["PF_TESTUSD"]=True
    stream._subscribed["book"].add("PF_TESTUSD")
    class FakeSocket:
        def send(self,message): pass
    stream._on_open(FakeSocket())
    assert "PF_TESTUSD" not in stream._books
    assert "PF_TESTUSD" not in stream._book_valid
    assert "PF_TESTUSD" not in stream._subscribed["book"]



def test_book_checksum_failure_clears_pre_gap_ofi_updates():
    stream = KrakenMarketStream()
    book = {
        "bids": {Decimal("99"): Decimal("10")},
        "asks": {Decimal("101"): Decimal("10")},
    }
    snapshot = {
        "symbol": "PF_GAPUSD",
        "bids": [{"price": Decimal("99"), "qty": Decimal("10")}],
        "asks": [{"price": Decimal("101"), "qty": Decimal("10")}],
        "checksum": stream._checksum(book),
    }
    stream._apply_book(snapshot, "snapshot")
    updated = {
        "bids": {Decimal("99"): Decimal("12")},
        "asks": {Decimal("101"): Decimal("10")},
    }
    stream._apply_book({
        "symbol": "PF_GAPUSD",
        "bids": [{"price": Decimal("99"), "qty": Decimal("12")}],
        "asks": [],
        "checksum": stream._checksum(updated),
        "timestamp": "2026-01-01T00:00:01Z",
    }, "update")
    assert len(stream._book_updates["PF_GAPUSD"]) == 1
    stream._apply_book({
        "symbol": "PF_GAPUSD",
        "bids": [{"price": Decimal("99"), "qty": Decimal("13")}],
        "asks": [],
        "checksum": 1,
    }, "update")
    assert stream._book_valid["PF_GAPUSD"] is False
    assert len(stream._book_updates["PF_GAPUSD"]) == 0


def test_healthy_stream_fills_quiet_chunks_for_contiguous_activity_windows():
    import time
    stream = KrakenMarketStream()
    start = 1_800_000_000_000
    stream.session_started_ms = start
    stream._symbols = ["PF_QUIETUSD"]
    stream._subscribed["trade"].add("PF_QUIETUSD")
    stream._subscribed["book"].add("PF_QUIETUSD")
    stream.last_heartbeat_ms = int(time.time() * 1000)
    stream._record_trade({
        "symbol": "PF_QUIETUSD", "timestamp": start + 1000,
        "qty": 2, "price": 100, "side": "buy", "trade_id": 1,
    })
    now_ms = start + 120 * 30_000
    bars = stream.candles("PF_QUIETUSD", "1m", now_ms=now_ms)
    assert len(bars) == 60
    assert bars[0]["volume"] == 2
    assert all(row["volume"] == 0 for row in bars[1:])
    assert bars[-1]["time"] + 60_000 <= now_ms


def test_disconnected_stream_never_synthesizes_zero_trade_chunks():
    stream = KrakenMarketStream()
    start = 1_800_000_000_000
    stream.session_started_ms = start
    stream._record_trade({
        "symbol": "PF_GAPUSD", "timestamp": start + 1000,
        "qty": 2, "price": 100, "side": "buy", "trade_id": 1,
    })
    bars = stream.candles("PF_GAPUSD", "30s", now_ms=start + 120 * 30_000)
    assert len(bars) == 1
    assert bars[0]["volume"] == 2


def test_trade_stream_preserves_liquidation_type_and_uid_for_downstream_features():
    stream = KrakenMarketStream()
    stream._record_trade({
        "symbol": "PF_LIQUSD",
        "timestamp": "2026-01-01T00:00:10Z",
        "qty": 2,
        "price": 100,
        "side": "sell",
        "uid": "liquidation-unique-id",
        "type": "liquidation",
    })
    trade = stream._trades["PF_LIQUSD"][0]
    assert trade["trade_id"] == "liquidation-unique-id"
    assert trade["type"] == "liquidation"
