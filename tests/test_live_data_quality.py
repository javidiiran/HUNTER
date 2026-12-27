from app.engine0_orchestrator import Orchestrator
from app.engine3_order_flow import OrderFlowEngine
from app.models import MarketSnapshot


def test_live_trade_freshness_accepts_recent_trade():
    snapshot = MarketSnapshot(
        symbol="PF_TESTUSD",
        timestamp_ms=1_000_000,
        trades=[{"timestamp_ms": 950_000, "price": 100, "qty": 1, "side": "buy"}],
    )
    assert Orchestrator._mark_trade_freshness(snapshot, now_ms=snapshot.timestamp_ms) is True
    assert snapshot.source_status["trades"] == "ok"
    assert snapshot.source_status["latest_trade_age_seconds"] == 50.0


def test_live_trade_freshness_rejects_stale_or_future_trade():
    stale = MarketSnapshot(
        symbol="PF_TESTUSD", timestamp_ms=1_000_000,
        trades=[{"timestamp_ms": 800_000, "price": 100, "qty": 1, "side": "buy"}],
    )
    future = MarketSnapshot(
        symbol="PF_TESTUSD", timestamp_ms=1_000_000,
        trades=[{"timestamp_ms": 1_010_000, "price": 100, "qty": 1, "side": "buy"}],
    )
    assert Orchestrator._mark_trade_freshness(stale) is False
    assert stale.source_status["trades"] == "stale"
    assert Orchestrator._mark_trade_freshness(future) is False
    assert future.source_status["trades"] == "stale"


def test_order_flow_ignores_stale_book_imbalance_updates():
    snapshot = MarketSnapshot(
        symbol="PF_TESTUSD", timestamp_ms=1_000_000,
        source_status={"orderbook": "stream_ok_checksum_valid"},
        book_updates=[
            {"timestamp_ms": 930_000, "bid_delta": 1000, "ask_delta": 0, "checksum_valid": True},
            {"timestamp_ms": 999_000, "bid_delta": 3, "ask_delta": 0, "checksum_valid": True},
        ],
    )
    result = OrderFlowEngine().evaluate(snapshot)
    assert result.values["ofi"] == 3.0
