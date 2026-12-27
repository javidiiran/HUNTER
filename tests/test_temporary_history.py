import time

from app.models import MarketSnapshot
from app.temporary_history import TemporaryHistoryStore
from app.engine3_order_flow import OrderFlowEngine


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



def test_flow_baseline_survives_restart_and_restores_per_symbol_samples(tmp_path):
    store = TemporaryHistoryStore(db_path=tmp_path / "history.sqlite3", retention_seconds=46800)
    now_ms = int(time.time() * 1000)
    for i in range(25):
        store.save_flow_baseline("PF_TEST", now_ms + i, 0.10 + i / 1000, 1.2 + i / 100)
    rows = store.load_flow_baseline("PF_TEST", 240)
    assert len(rows) == 25
    engine = OrderFlowEngine()
    assert engine.restore_baseline("PF_TEST", rows) == 25
    state = engine._flow_baselines["PF_TEST"]
    assert len(state["cvd_imbalance"]) == 25
    assert len(state["log_buy_sell_ratio"]) == 25
    store.close()


def test_research_threshold_outcomes_are_directional_and_horizon_specific(tmp_path):
    import json
    store = TemporaryHistoryStore(db_path=tmp_path / "history.sqlite3", retention_seconds=46800)
    start = int(time.time() * 1000) - 13 * 60 * 60 * 1000
    candidate = {"symbol": "PF_TEST", "direction": "up",
        "threshold_policy": {"participation": "per_symbol_3sigma", "flow": "aligned_3_robust_sigma"},
        "research_families": {"1_trade_flow": {"selected_aligned_z": 3.4}},
        "research_pattern_gate": {"participation": {"evidence": ["volume_3sigma", "trade_count_3sigma"]},
                                  "directional_flow": {"selected_metric": "cvd_imbalance"}}}
    signal_id = store.record_research_threshold(candidate, start, 100.0)
    assert signal_id
    assert store.record_research_threshold(candidate, start, 100.0) == signal_id
    for offset, price in ((0, 100.0), (60_000, 112.0), (3*3600000, 108.0),
                          (6*3600000, 106.0), (12*3600000, 105.0)):
        store._db.execute("INSERT OR REPLACE INTO snapshots VALUES (?, ?, ?)",
            ("PF_TEST", start + offset, json.dumps({"timestamp_ms": start + offset, "price": price,
             "open_interest": None, "funding_rate": None})))
    store._db.commit()
    matured = store.update_research_outcomes("PF_TEST", start + 12*3600000, 105.0)
    assert {x["horizon"] for x in matured} == {"3h", "6h", "12h"}
    assert all(x["target_10pct_hit"] for x in matured)
    summary = store.threshold_outcome_summary()
    assert len(summary) == 3
    assert {x["triggered_indicator"] for x in summary} == {
        "volume_3sigma", "trade_count_3sigma", "taker_flow_cvd_imbalance"
    }
    assert all(x["direction"] == "up" for x in summary)
    assert all(x["horizons"]["12h"]["matured"] == 1 for x in summary)
    store.close()


def test_dump_mark_to_market_return_uses_inverse_price_ratio(tmp_path):
    import json
    store = TemporaryHistoryStore(db_path=tmp_path / "history.sqlite3", retention_seconds=46800)
    start = int(time.time() * 1000) - 4 * 3600000
    candidate = {"symbol": "PF_DUMP", "direction": "down",
                 "threshold_policy": {"flow": "aligned_3_robust_sigma"}}
    assert store.record_research_threshold(candidate, start, 100.0)
    for offset, price in ((0, 100.0), (3*3600000, 90.0)):
        store._db.execute("INSERT OR REPLACE INTO snapshots VALUES (?, ?, ?)",
            ("PF_DUMP", start + offset, json.dumps({"timestamp_ms": start + offset, "price": price,
             "open_interest": None, "funding_rate": None})))
    store._db.commit()
    matured = store.update_research_outcomes("PF_DUMP", start + 3*3600000, 90.0)
    outcome = next(x for x in matured if x["horizon"] == "3h")
    assert round(outcome["mark_to_market_return"], 6) == round(100/90 - 1, 6)
    store.close()


def test_each_sent_signal_gets_its_own_forward_tracking_record(tmp_path):
    store = TemporaryHistoryStore(db_path=tmp_path / "signals.sqlite3", retention_seconds=46800)
    candidate = {
        "symbol": "PF_SIGNAL", "direction": "down",
        "threshold_policy": {"flow": "aligned_3_robust_sigma"},
        "research_pattern_gate": {
            "participation": {"evidence": ["volume_3sigma"]},
            "directional_flow": {"selected_metric": "cvd_imbalance"},
        },
    }
    first = store.record_research_threshold(candidate, 1_000_000, 100.0)
    second = store.record_research_threshold(candidate, 1_600_000, 99.0)
    assert first and second and first != second
    rows = store._db.execute(
        "SELECT COUNT(*), MIN(entry_price), MAX(entry_price) FROM research_thresholds"
    ).fetchone()
    assert rows == (2, 99.0, 100.0)
    store.close()


def test_missing_future_price_is_counted_as_unavailable_not_success(tmp_path):
    import json
    store = TemporaryHistoryStore(db_path=tmp_path / "missing.sqlite3", retention_seconds=46800)
    start = int(time.time() * 1000) - 4 * 3600000
    candidate = {"symbol": "PF_MISSING", "direction": "up",
                 "threshold_policy": {"participation": "per_symbol_3sigma"}}
    assert store.record_research_threshold(candidate, start, 100.0)
    store.save(_snapshot(start + 3 * 3600000 + 400000))
    matured = store.update_research_outcomes(
        "PF_MISSING", start + 3 * 3600000 + 400000, 101.5)
    assert any(x.get("status") == "unavailable_no_snapshot_within_5m" for x in matured)
    summary = store.threshold_outcome_summary()
    assert summary[0]["horizons"]["3h"]["unavailable"] == 1
    assert summary[0]["horizons"]["3h"]["measured"] == 0
    store.close()


def test_latest_research_signals_returns_each_signal_with_saved_outcomes(tmp_path):
    store = TemporaryHistoryStore(db_path=tmp_path / "latest.sqlite3", retention_seconds=46800)
    candidate = {"symbol": "PF_LATEST", "direction": "up",
                 "threshold_policy": {"flow": "aligned_3_robust_sigma"}}
    first = store.record_research_threshold(candidate, 1000000, 100.0)
    second = store.record_research_threshold(candidate, 1600000, 101.0)
    latest = store.latest_research_signals(1)
    assert len(latest) == 1
    assert latest[0]["signal_id"] == second
    assert latest[0]["entry_price"] == 101.0
    assert latest[0]["direction"] == "up"
    assert first != second
    store.close()



def test_daily_directional_leaders_survive_process_restart(tmp_path):
    db_path = tmp_path / "daily.sqlite3"
    store = TemporaryHistoryStore(db_path=db_path, retention_seconds=46800)
    timestamp = int(time.time() * 1000)
    local_date = store.save_ranking(timestamp, [
        {"symbol": "PF_UP_A", "direction": "up", "ranking_score": 61.0},
        {"symbol": "PF_UP_B", "direction": "up", "ranking_score": 72.0},
        {"symbol": "PF_DOWN_A", "direction": "down", "ranking_score": 68.0},
    ])
    store.save_ranking(timestamp + 1000, [
        {"symbol": "PF_UP_A", "direction": "up", "ranking_score": 75.0},
        {"symbol": "PF_UP_B", "direction": "up", "ranking_score": 70.0},
    ])
    store.close()

    restored = TemporaryHistoryStore(db_path=db_path, retention_seconds=46800)
    leaders = restored.daily_leaders(local_date)
    up = [x for x in leaders if x["direction"] == "up"]
    down = [x for x in leaders if x["direction"] == "down"]
    assert {x["symbol"]: x["daily_best_score"] for x in up} == {
        "PF_UP_A": 75.0, "PF_UP_B": 72.0
    }
    assert len(down) == 1 and down[0]["symbol"] == "PF_DOWN_A"
    assert all(x["daily_directional_rank"] >= 1 for x in leaders)
    restored.close()
