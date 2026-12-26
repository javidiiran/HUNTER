import sqlite3

from app.models import MarketSnapshot
from app.temporary_history import TemporaryHistoryStore


def _snapshot(timestamp_ms):
    return MarketSnapshot(
        symbol="PF_TEST",
        timestamp_ms=timestamp_ms,
        price=101.5,
        open_interest=42.0,
        funding_rate=0.001,
        candles=[
            {
                "time": timestamp_ms - 60_000,
                "open": 100.0,
                "high": 102.0,
                "low": 99.0,
                "close": 101.5,
                "volume": 12.0,
                "resolution": "1m",
            }
        ],
    )


def test_temporary_history_restores_recent_market_data_and_alert_cooldown(tmp_path):
    db_path = tmp_path / "history.sqlite3"
    store = TemporaryHistoryStore(db_path=db_path, retention_seconds=3600)
    store.save(_snapshot(10_000_000))
    store.record_alert_sent("PF_TEST", "up", 10_000_000)
    store.close()

    restored = TemporaryHistoryStore(db_path=db_path, retention_seconds=3600)
    assert restored.recent("PF_TEST", 10_000_001)[0]["open_interest"] == 42.0
    candles = restored.load_candles("PF_TEST", "1m", 10_000_001)
    assert len(candles) == 1
    assert candles[0]["close"] == 101.5
    assert not restored.alert_due("PF_TEST", "up", 10_030_000, 60_000)
    restored.close()


def test_temporary_history_prunes_expired_rows_and_bounds_database(tmp_path):
    db_path = tmp_path / "history.sqlite3"
    store = TemporaryHistoryStore(db_path=db_path, retention_seconds=3600)
    store.save(_snapshot(10_000_000))
    store.prune_expired(now_ms=10_000_000 + 3_600_001)

    assert store.recent("PF_TEST", 20_000_000) == []
    assert store.load_candles("PF_TEST", "1m", 20_000_000) == []
    counts = store._db.execute(
        "SELECT (SELECT COUNT(*) FROM snapshots), (SELECT COUNT(*) FROM candles)"
    ).fetchone()
    assert counts == (0, 0)
    store.close()
