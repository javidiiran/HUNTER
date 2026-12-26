import time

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
    now_ms = int(time.time() * 1000)
    store.save(_snapshot(now_ms))
    store.record_alert_sent("PF_TEST", "up", now_ms)
    store.close()

    restored = TemporaryHistoryStore(db_path=db_path, retention_seconds=3600)
    assert restored.recent("PF_TEST", now_ms + 1)[0]["open_interest"] == 42.0
    candles = restored.load_candles("PF_TEST", "1m", now_ms + 1)
    assert len(candles) == 1
    assert candles[0]["close"] == 101.5
    assert not restored.alert_due("PF_TEST", "up", now_ms + 30_000, 60_000)
    restored.close()


def test_temporary_history_prunes_expired_rows_and_bounds_database(tmp_path):
    db_path = tmp_path / "history.sqlite3"
    store = TemporaryHistoryStore(db_path=db_path, retention_seconds=3600)
    now_ms = int(time.time() * 1000)
    store.save(_snapshot(now_ms))
    store.prune_expired(now_ms=now_ms + 3_600_001)

    assert store.recent("PF_TEST", now_ms + 3_600_002) == []
    assert store.load_candles("PF_TEST", "1m", now_ms + 3_600_002) == []
    counts = store._db.execute(
        "SELECT (SELECT COUNT(*) FROM snapshots), (SELECT COUNT(*) FROM candles)"
    ).fetchone()
    assert counts == (0, 0)
    store.close()


def test_default_history_covers_full_twelve_hour_path_horizon(tmp_path):
    store = TemporaryHistoryStore(db_path=tmp_path / "default.sqlite3")
    assert store.retention_ms == 13 * 60 * 60 * 1000
    assert store.alert_retention_ms == 6 * 60 * 60 * 1000
    assert store.snapshot_limit >= 780
    store.close()



def test_recent_alert_records_survive_restart_and_keep_newest_first(tmp_path):
    db_path = tmp_path / "history.sqlite3"
    store = TemporaryHistoryStore(db_path=db_path, retention_seconds=3600)
    now_ms = int(time.time() * 1000)
    store.save_alert_record({"timestamp_ms": now_ms, "symbol": "PF_OLD", "kind": "signal"})
    store.save_alert_record({"timestamp_ms": now_ms + 1000, "symbol": "PF_NEW", "kind": "signal"})
    store.close()
    restored = TemporaryHistoryStore(db_path=db_path, retention_seconds=3600)
    alerts = restored.latest_alerts(10)
    assert [x["symbol"] for x in alerts] == ["PF_NEW", "PF_OLD"]
    restored.close()
