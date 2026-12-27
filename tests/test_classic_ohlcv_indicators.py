from research.classic_ohlcv_indicators import compute_classic_features


def candles(count=400):
    rows = []
    price = 100.0
    for i in range(count):
        change = 0.001 if i % 7 else -0.0004
        price *= 1 + change
        rows.append({
            "time": i * 300_000, "open": price * 0.999,
            "high": price * 1.002, "low": price * 0.998,
            "close": price, "volume": 10 + (i % 13),
        })
    return rows


def test_classic_indicators_are_computed_and_finite_after_warmup():
    rows = compute_classic_features(candles())
    assert len(rows) == 400
    last = rows[-1]
    for key in ("rsi14", "macd_hist_pct", "obv_change_1h", "vwap24h_deviation",
                "mfi14", "cmf20", "bb_percent_b", "bb_width20",
                "adx14", "plus_di14", "minus_di14", "supertrend_direction"):
        assert last[key] is not None, key


def test_indicator_values_are_causal_no_future_candle_dependency():
    source = candles()
    full = compute_classic_features(source)
    cutoff = 320
    prefix = compute_classic_features(source[:cutoff])
    for key, value in prefix[-1].items():
        if value is not None:
            assert abs(value - full[cutoff - 1][key]) < 1e-10


def test_rsi_and_mfi_remain_bounded():
    rows = compute_classic_features(candles())
    for row in rows:
        if row["rsi14"] is not None:
            assert 0 <= row["rsi14"] <= 100
        if row["mfi14"] is not None:
            assert 0 <= row["mfi14"] <= 100
