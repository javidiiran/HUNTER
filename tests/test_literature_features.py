import math

from app.literature_features import build_literature_features


def _bars(n, last_volume=None, last_trades=None):
    rows = []
    for i in range(n):
        volume = 10.0
        trades = 5
        if i == n - 1 and last_volume is not None:
            volume = last_volume
        if i == n - 1 and last_trades is not None:
            trades = last_trades
        rows.append({
            "time": i * 30_000, "resolution": "30s",
            "open": 100.0, "high": 101.0, "low": 99.0,
            "close": 100.0 + i * 0.001, "volume": volume, "trades": trades,
        })
    return rows


def test_paper_primary_window_requires_120_completed_30s_chunks():
    # as_of_ms points to the boundary immediately after the final completed chunk.
    out = build_literature_features(_bars(119), [], 119 * 30_000)
    assert out["literature_1h_complete"] is False
    out = build_literature_features(_bars(120), [], 120 * 30_000)
    assert out["literature_1h_complete"] is True
    assert out["literature_1h_avg_volume"] == 10.0
    assert out["literature_1h_std_volume"] == 0.0


def test_same_millisecond_executions_are_aggregated_as_one_rush_order():
    bars = _bars(121)
    trades = [
        {"timestamp_ms": 120 * 30_000 + 100, "qty": 2.0},
        {"timestamp_ms": 120 * 30_000 + 100, "qty": 3.0},
        {"timestamp_ms": 120 * 30_000 + 101, "qty": 4.0},
    ]
    out = build_literature_features(bars, trades, 121 * 30_000)
    assert out["literature_current_rush_count"] == 2
    assert out["literature_current_rush_volume"] == 9.0


def test_three_sigma_is_calculated_against_prior_chunks_only():
    bars = _bars(121, last_volume=100.0, last_trades=50)
    out = build_literature_features(bars, [], 121 * 30_000)
    assert out["literature_1h_volume_z"] is None
    # Flat historical variance is not silently assigned an arbitrary z-score.
    assert out["literature_1h_volume_3sigma"] is False


def test_feature_values_are_causal_when_future_bars_are_appended():
    bars = _bars(130)
    before = build_literature_features(bars[:125], [], 125 * 30_000)
    after = build_literature_features(bars, [], 125 * 30_000)
    for key in ("literature_1h_avg_volume", "literature_1h_std_volume",
                "literature_1h_avg_trades", "literature_1h_avg_close"):
        assert before.get(key) == after.get(key)


def test_seven_hour_sensitivity_window_requires_840_chunks():
    out = build_literature_features(_bars(840), [], 840 * 30_000)
    assert out["literature_7h_complete"] is True
    assert out["literature_7h_required_chunks"] == 840
    assert math.isclose(out["literature_hour_sin"] ** 2 +
                        out["literature_hour_cos"] ** 2, 1.0, abs_tol=1e-12)

def test_quiet_compression_uses_preceding_hour_and_excludes_current_ignition_chunk():
    rows = []
    price = 100.0
    for i in range(960):
        if i < 840:
            price *= math.exp(0.001 if i % 2 == 0 else -0.001)
        rows.append({
            "time": i * 30_000, "resolution": "30s",
            "open": price, "high": price, "low": price,
            "close": price, "volume": 10.0, "trades": 5,
        })
    rows.append({"time": 960 * 30_000, "resolution": "30s",
                 "open": price * 1.05, "high": price * 1.05,
                 "low": price * 1.05, "close": price * 1.05,
                 "volume": 500.0, "trades": 100})
    out = build_literature_features(rows, [], 961 * 30_000)
    assert out["literature_compression_available"] is True
    assert out["literature_compression_ratio"] == 0.0
    assert out["literature_compression_below_prior_7h_median"] is True


def test_quiet_compression_is_unavailable_when_any_30s_chunk_is_missing():
    rows = _bars(962)
    rows.pop(400)
    out = build_literature_features(rows, [], 962 * 30_000)
    assert out["literature_compression_available"] is False
    assert out["literature_compression_ratio"] is None



def test_healthy_stream_fills_no_trade_chunks_before_calculating_one_hour_zscore():
    bars = _bars(121, last_volume=100.0, last_trades=50)
    bars.pop(60)
    out = build_literature_features(
        bars, [], 121 * 30_000, feed_continuous=True,
        session_started_ms=0,
    )
    assert out["literature_1h_complete"] is True
    assert out["literature_1h_coverage_chunks"] == 120
    assert out["literature_1h_volume_z"] is not None
    assert out["literature_1h_volume_z"] > 3.0


def test_rush_trade_coverage_requires_the_entire_prior_hour_buffer():
    bars = _bars(121)
    trades = [{"timestamp_ms": 30_000, "qty": 1.0}]
    out = build_literature_features(bars, trades, 121 * 30_000)
    assert out["literature_1h_complete"] is True
    assert out["literature_1h_rush_trade_coverage"] is False
    assert out["literature_1h_rush_volume_z"] is None


def test_disconnected_feed_does_not_reuse_a_stale_last_30s_chunk():
    bars = _bars(121, last_volume=100.0, last_trades=50)
    out = build_literature_features(bars, [], 122 * 30_000, feed_continuous=False)
    assert out["literature_status"] == "stale_current_chunk"
    assert out["literature_1h_volume_z"] is None
    assert out["literature_1h_volume_3sigma"] is False


def test_disconnected_feed_does_not_turn_missing_chunks_into_zero_activity():
    bars = _bars(121, last_volume=100.0, last_trades=50)
    bars.pop(60)
    out = build_literature_features(bars, [], 121 * 30_000)
    assert out["literature_1h_complete"] is False
    assert out["literature_1h_volume_z"] is None


def test_reconnected_session_preserves_history_when_chunk_sequence_is_contiguous():
    bars = _bars(121)
    out = build_literature_features(
        bars, [], 121 * 30_000, feed_continuous=True,
        session_started_ms=100 * 30_000,
    )
    assert out["literature_1h_complete"] is True
    assert out["literature_1h_coverage_chunks"] == 120


def test_reconnected_session_does_not_bridge_a_real_pre_session_gap():
    bars = _bars(200)
    bars.pop(99)
    out = build_literature_features(
        bars, [], 200 * 30_000, feed_continuous=True,
        session_started_ms=100 * 30_000,
    )
    assert out["literature_1h_complete"] is False
    assert out["literature_1h_volume_z"] is None



def test_empty_history_returns_the_same_diagnostic_schema_as_warmup():
    out = build_literature_features([], [], 10_000_000)
    assert out["literature_status"] == "warming_up"
    assert out["literature_1h_complete"] is False
    assert out["literature_1h_coverage_chunks"] == 0
    assert out["literature_1h_volume_z"] is None
    assert out["literature_1h_volume_3sigma"] is False
