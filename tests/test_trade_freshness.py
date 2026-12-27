from types import SimpleNamespace

from app.engine0_orchestrator import Orchestrator


def test_fresh_trade_after_snapshot_time_is_not_misclassified_as_future():
    snapshot = SimpleNamespace(
        timestamp_ms=1_000_000,
        trades=[{"timestamp_ms": 1_010_000}],
        source_status={},
    )

    assert Orchestrator._mark_trade_freshness(snapshot, now_ms=1_011_000) is True
    assert snapshot.source_status["trades"] == "ok"
    assert snapshot.source_status["latest_trade_age_seconds"] == 1.0


def test_old_trade_is_still_rejected_using_evaluation_time():
    snapshot = SimpleNamespace(
        timestamp_ms=1_000_000,
        trades=[{"timestamp_ms": 800_000}],
        source_status={},
    )

    assert Orchestrator._mark_trade_freshness(snapshot, now_ms=1_000_000) is False
    assert snapshot.source_status["trades"] == "stale"
