from app.move_capability import build_move_capability_profile


def _hourly_rows(count=720, pump=False, dump=False):
    rows = []
    price = 100.0
    for i in range(count):
        high, low = price * 1.002, price * 0.998
        close = price
        if pump and i % 72 == 24:
            high = price * 1.13
            close = price * 1.08
        if dump and i % 72 == 24:
            low = price * 0.87
            close = price * 0.92
        rows.append({"time": i * 3_600_000, "open": price, "high": high,
                     "low": low, "close": close, "volume": 1000.0})
    return rows


def test_move_capability_is_direction_specific_and_uses_12h_excursions():
    profile = build_move_capability_profile(_hourly_rows(pump=True))
    assert profile["status"] == "available"
    assert profile["directions"]["up"]["capacity_score"] > profile["directions"]["down"]["capacity_score"]
    assert profile["directions"]["up"]["p90_excursion"] >= 0.10
    assert profile["directions"]["up"]["capacity_eligible"] is True
    assert profile["directions"]["up"]["target_hit_rate"] >= 0.05
    assert profile["directions"]["up"]["close_target_hit_rate"] >= 0.05


def test_move_capability_rejects_insufficient_history_without_fabricating_scores():
    profile = build_move_capability_profile(_hourly_rows(count=100))
    assert profile["status"] == "insufficient_history"
    assert profile["directions"] == {}


def test_move_capability_requires_contiguous_hourly_windows():
    rows = [row for i, row in enumerate(_hourly_rows()) if i % 24 < 10]
    profile = build_move_capability_profile(rows)
    assert profile["status"] == "insufficient_contiguous_history"


def test_low_volatility_symbol_does_not_gain_pump_or_dump_capability_from_normal_activity():
    profile = build_move_capability_profile(_hourly_rows(count=720))
    assert profile["status"] == "available"
    for direction in ("up", "down"):
        item = profile["directions"][direction]
        assert item["capacity_eligible"] is False
        assert item["capacity_score"] < 0.55
        assert item["target_hits"] == 0


def test_move_capability_requires_repeated_target_excursions_not_one_outlier():
    rows = _hourly_rows(count=720)
    # One isolated +13% excursion must not make an otherwise quiet contract
    # a historically pump-capable symbol.
    rows[25]["high"] = rows[25]["close"] * 1.13
    profile = build_move_capability_profile(rows)
    assert profile["status"] == "available"
    up = profile["directions"]["up"]
    assert up["capacity_eligible"] is False
    assert "12h_target_hit_rate_below_5pct" in up["capacity_rejection_reasons"]
    assert up["capacity_score"] < 0.55


def test_single_large_wick_without_close_followthrough_is_not_move_capability():
    rows = _hourly_rows(count=720)
    rows[25]["high"] = rows[25]["close"] * 1.20
    profile = build_move_capability_profile(rows)
    up = profile["directions"]["up"]
    assert up["p90_excursion"] < 0.10 or up["capacity_eligible"] is False
    assert up["capacity_eligible"] is False
    assert "12h_close_move_hit_rate_below_5pct" in up["capacity_rejection_reasons"]
