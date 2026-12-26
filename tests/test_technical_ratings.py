from app import technical_ratings


class _Response:
    def raise_for_status(self):
        pass

    def json(self):
        return {"data": [{"s": "KRAKEN:TESTUSD", "d": [
            0.3, -0.3, 0.0, None, 0.8, -0.8,
            1.0, 0.5, -1.0, 0.0, 0.2, 0.2,
            None, None, 4.0, 2.0, -3.0, -1.0,
        ]}]}


def test_ticker_mapping_and_six_timeframe_order():
    assert technical_ratings._ticker("PF_TESTUSD") == "KRAKEN:TESTUSD"
    assert list(technical_ratings.TIMEFRAMES) == ["5m", "15m", "30m", "1h", "4h", "1d"]


def test_fetch_snapshot_classifies_rating_and_macd(monkeypatch):
    captured = {}

    def fake_post(url, **kwargs):
        captured.update(kwargs)
        return _Response()

    monkeypatch.setattr(technical_ratings.httpx, "post", fake_post)
    result = technical_ratings.fetch_technical_snapshot("PF_TESTUSD")
    assert result["status"] == "ok"
    frames = result["timeframes"]
    assert frames["5m"]["rating"] == "BULLISH"
    assert frames["15m"]["rating"] == "BEARISH"
    assert frames["30m"]["rating"] == "NEUTRAL"
    assert frames["1h"]["rating"] is None
    assert frames["5m"]["macd_direction"] == "BULLISH"
    assert frames["15m"]["macd_direction"] == "BEARISH"
    assert frames["30m"]["macd_direction"] == "NEUTRAL"
    assert captured["json"]["columns"][:6] == technical_ratings.RATING_COLUMNS
    assert len(captured["json"]["columns"]) == 18
