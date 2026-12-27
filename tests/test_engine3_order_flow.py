from app.engine3_order_flow import OrderFlowEngine
from app.models import MarketSnapshot

def test_flow_imbalance_cvd_and_vpin():
    trades=[{"timestamp_ms":i,"trade_id":i,"side":"buy" if i%4 else "sell","qty":1,"price":100,"type":"fill"} for i in range(100)]
    engine=OrderFlowEngine(bucket_count=10);s=MarketSnapshot("PF_TESTUSD",1000,trades=trades)
    r=engine.evaluate(s)
    assert r.values["notional_imbalance"] is not None and r.values["cvd_delta"] is not None
    assert r.values["vpin"] is not None and 0<=r.values["vpin"]<=1
    assert r.values["vpin_bucket_volume"]==10
    again=engine.evaluate(s)
    assert again.values["cvd_delta"] is None
    assert again.values["new_cvd_trades"]==0

def test_no_trade_data_is_not_fabricated():
    r=OrderFlowEngine().evaluate(MarketSnapshot("PF_TESTUSD",1000))
    assert r.values["vpin"] is None and r.values["ofi"] is None


def test_vpin_bucket_volume_stays_fixed_across_incremental_scan_cycles():
    engine = OrderFlowEngine(bucket_count=10)
    first = [
        {"timestamp_ms": i, "trade_id": i, "side": "buy" if i % 2 else "sell",
         "qty": 1, "price": 100, "type": "fill"}
        for i in range(100)
    ]
    one = engine.evaluate(MarketSnapshot("PF_STABLE", 1000, trades=first))
    assert one.values["vpin_bucket_volume"] == 10
    second = first[-100:] + [
        {"timestamp_ms": 100 + i, "trade_id": 100 + i,
         "side": "buy", "qty": 1, "price": 100, "type": "fill"}
        for i in range(20)
    ]
    two = engine.evaluate(MarketSnapshot("PF_STABLE", 2000, trades=second))
    assert two.values["vpin_bucket_volume"] == 10
    assert two.values["vpin_buckets"] == 10



def test_taker_flow_uses_only_the_latest_60_seconds():
    engine = OrderFlowEngine()
    trades = [
        {"timestamp_ms": 59999, "trade_id": "old", "side": "buy", "qty": 100, "price": 100},
        {"timestamp_ms": 60000, "trade_id": "edge", "side": "buy", "qty": 1, "price": 100},
        {"timestamp_ms": 120000, "trade_id": "new", "side": "sell", "qty": 2, "price": 100},
    ]
    result = engine.evaluate(MarketSnapshot("PF_WINDOW", 120000, trades=trades))
    assert result.values["flow_window_seconds"] == 60
    assert result.values["buy_notional"] == 100
    assert result.values["sell_notional"] == 200
    assert result.values["notional_imbalance"] == -1 / 3


def test_flat_own_flow_baseline_can_still_detect_a_real_deviation():
    engine = OrderFlowEngine()
    for i in range(20):
        ts = (i + 1) * 60000
        trades = [
            {"timestamp_ms": ts - 1000, "trade_id": f"b{i}", "side": "buy", "qty": 1, "price": 100},
            {"timestamp_ms": ts - 500, "trade_id": f"s{i}", "side": "sell", "qty": 1, "price": 100},
        ]
        engine.evaluate(MarketSnapshot("PF_BASELINE", ts, trades=trades))
    ts = 21 * 60000
    spike = [
        {"timestamp_ms": ts - 1000, "trade_id": "spike1", "side": "buy", "qty": 10, "price": 100},
        {"timestamp_ms": ts - 500, "trade_id": "spike2", "side": "sell", "qty": 1, "price": 100},
    ]
    result = engine.evaluate(MarketSnapshot("PF_BASELINE", ts, trades=spike))
    assert result.values["cvd_imbalance_robust_z"] is not None
    assert result.values["cvd_imbalance_robust_z"] > 0
    assert result.values["buy_sell_ratio_robust_z"] is not None
    assert result.values["buy_sell_ratio_robust_z"] > 0


def test_checksum_backed_book_depth_and_absorption_proxies_are_reported():
    engine = OrderFlowEngine()
    first = MarketSnapshot(
        "PF_LIQUIDITY", 60000, price=100.0,
        bid_depth=120000.0, ask_depth=100000.0,
        source_status={"orderbook": "stream_ok_checksum_valid", "stream_session_started_ms": 1},
        trades=[
            {"timestamp_ms": 59000, "trade_id": "s1", "side": "sell",
             "qty": 8, "price": 100.0, "type": "fill"},
            {"timestamp_ms": 59500, "trade_id": "s2", "side": "sell",
             "qty": 7, "price": 100.0, "type": "fill"},
        ],
    )
    engine.evaluate(first)
    second = MarketSnapshot(
        "PF_LIQUIDITY", 120000, price=100.05,
        bid_depth=130000.0, ask_depth=80000.0,
        source_status={"orderbook": "stream_ok_checksum_valid", "stream_session_started_ms": 1},
        trades=[
            {"timestamp_ms": 119000, "trade_id": "s3", "side": "sell",
             "qty": 8, "price": 100.05, "type": "fill"},
            {"timestamp_ms": 119500, "trade_id": "s4", "side": "sell",
             "qty": 7, "price": 100.05, "type": "fill"},
        ],
    )
    result = engine.evaluate(second)
    assert result.values["order_book_imbalance"] > 0
    assert result.values["bid_depth_change_fraction"] > 0
    assert result.values["ask_depth_change_fraction"] < 0
    assert result.values["sell_pressure_absorption_proxy"] is not None



def test_rest_bootstrap_depth_is_not_misrepresented_as_checksum_valid_l2():
    snapshot = MarketSnapshot(
        "PF_REST_BOOK", 60000, price=100.0,
        bid_depth=120000.0, ask_depth=80000.0,
        source_status={"orderbook": "stream_pending_or_checksum_invalid"},
    )
    result = OrderFlowEngine().evaluate(snapshot)
    assert result.values["order_book_imbalance"] is None
    assert result.values["bid_depth_change_fraction"] is None
    assert result.values["ask_depth_change_fraction"] is None


def test_l2_depth_baseline_is_reset_after_stream_reconnect():
    engine = OrderFlowEngine()
    first = MarketSnapshot(
        "PF_RECONNECT", 2000, price=100.0,
        bid_depth=120000.0, ask_depth=80000.0,
        source_status={"orderbook": "stream_ok_checksum_valid", "stream_session_started_ms": 1000},
    )
    engine.evaluate(first)
    second = MarketSnapshot(
        "PF_RECONNECT", 4000, price=100.0,
        bid_depth=80000.0, ask_depth=120000.0,
        source_status={"orderbook": "stream_ok_checksum_valid", "stream_session_started_ms": 3000},
    )
    result = engine.evaluate(second)
    assert result.values["order_book_imbalance"] < 0
    assert result.values["bid_depth_change_fraction"] is None
    assert result.values["ask_depth_change_fraction"] is None



def test_checksum_valid_old_incrementals_do_not_emit_ofi_when_current_book_is_invalid():
    snapshot = MarketSnapshot(
        "PF_INVALID_NOW", 120000, price=100.0,
        source_status={"orderbook": "stream_pending_or_checksum_invalid"},
        book_updates=[{
            "timestamp_ms": 119000, "bid_delta": 100.0,
            "ask_delta": 0.0, "checksum_valid": True,
        }],
    )
    result = OrderFlowEngine().evaluate(snapshot)
    assert result.values["ofi"] is None



def test_l2_depth_baseline_resets_after_checksum_failure_and_resync():
    engine = OrderFlowEngine()
    engine.evaluate(MarketSnapshot(
        "PF_RESYNC", 1000, price=100, bid_depth=100000, ask_depth=100000,
        source_status={"orderbook": "stream_ok_checksum_valid", "stream_session_started_ms": 500},
    ))
    engine.evaluate(MarketSnapshot(
        "PF_RESYNC", 2000, price=100, bid_depth=100000, ask_depth=100000,
        source_status={"orderbook": "stream_pending_or_checksum_invalid", "stream_session_started_ms": 500},
    ))
    recovered = engine.evaluate(MarketSnapshot(
        "PF_RESYNC", 3000, price=100, bid_depth=150000, ask_depth=50000,
        source_status={"orderbook": "stream_ok_checksum_valid", "stream_session_started_ms": 500},
    ))
    assert recovered.values["order_book_imbalance"] > 0
    assert recovered.values["bid_depth_change_fraction"] is None
    assert recovered.values["ask_depth_change_fraction"] is None



def test_l2_depth_baseline_resets_when_book_is_resnapshotted_in_same_session():
    engine = OrderFlowEngine()
    engine.evaluate(MarketSnapshot(
        "PF_BOOK_GEN", 1000, price=100, bid_depth=100000, ask_depth=100000,
        source_status={"orderbook": "stream_ok_checksum_valid",
                       "stream_session_started_ms": 500, "book_generation": 1},
    ))
    recovered = engine.evaluate(MarketSnapshot(
        "PF_BOOK_GEN", 2000, price=100, bid_depth=150000, ask_depth=50000,
        source_status={"orderbook": "stream_ok_checksum_valid",
                       "stream_session_started_ms": 500, "book_generation": 2},
    ))
    assert recovered.values["order_book_imbalance"] > 0
    assert recovered.values["bid_depth_change_fraction"] is None
    assert recovered.values["ask_depth_change_fraction"] is None
