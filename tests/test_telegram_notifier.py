from app.telegram_notifier import TelegramNotifier


class _Response:
    def raise_for_status(self):
        return None

    def json(self):
        return {"ok": True}


class _Client:
    def __init__(self):
        self.calls = []

    def post(self, url, json):
        self.calls.append((url, json))
        return _Response()

    def get(self, url, params):
        self.calls.append((url, params))
        return _Response()

    def close(self):
        pass


def test_telegram_notifier_is_disabled_without_credentials():
    notifier = TelegramNotifier()
    assert notifier.enabled is False
    assert notifier.send({"symbol": "PF_TEST"}, 1_000_000) is False


def test_telegram_message_has_direction_score_and_tehran_timestamp():
    client = _Client()
    notifier = TelegramNotifier("token", "chat", client=client)
    candidate = {
        "symbol": "PF_TEST",
        "direction": "up",
        "ranking_score": 72.5,
        "initial_move_pct": 1.4,
        "directional_market_rank": 2,
        "best_observed_path_horizon": "3h",
        "candidate_stage": "early_move_under_2pct",
    }
    assert notifier.send(candidate, 1_000_000) is True
    assert len(client.calls) == 1
    url, payload = client.calls[0]
    assert url.endswith("/sendMessage")
    assert payload["chat_id"] == "chat"
    assert "PUMP / BUY" in payload["text"]
    assert "72.5/100" in payload["text"]
    assert "Time (Tehran):" in payload["text"]


def test_anomaly_message_is_sent_with_real_line_breaks_and_market_evidence():
    from types import SimpleNamespace

    client = _Client()
    notifier = TelegramNotifier("token", "chat", client=client)
    event = SimpleNamespace(
        symbol="PF_TEST",
        event_class="early_anomaly",
        direction="up",
        reasons=["relative volume elevated", "taker flow positive"],
        evidence={
            "activity": {"values": {
                "relative_volume": 2.8,
                "relative_trade_count": 2.2,
                "relative_volume_30s": 3.1,
            }},
            "order_flow": {"values": {"notional_imbalance": 0.63}},
        },
    )
    assert notifier.send_anomaly(event, 1_000_000) is True
    _, payload = client.calls[0]
    message = payload["text"]
    assert "ABNORMAL MARKET BEHAVIOR" in message
    assert "PF_TEST" in message
    assert "2.8" in message
    assert "0.63" in message
    assert "\\n" not in message
    assert "\n" in message


def test_anomaly_message_rejects_telegram_api_failure():
    from types import SimpleNamespace

    class _Rejected(_Response):
        def json(self):
            return {"ok": False, "description": "chat not found"}

    class _RejectedClient(_Client):
        def post(self, url, json):
            self.calls.append((url, json))
            return _Rejected()

    notifier = TelegramNotifier("token", "chat", client=_RejectedClient())
    event = SimpleNamespace(
        symbol="PF_TEST", event_class="early_anomaly", direction="down",
        reasons=[], evidence={},
    )
    import pytest
    with pytest.raises(RuntimeError, match="Telegram rejected anomaly alert"):
        notifier.send_anomaly(event, 1_000_000)



def test_telegram_report_keyboard_and_update_polling():
    client = _Client()
    notifier = TelegramNotifier("token", "chat", client=client)
    assert notifier.send_menu() is True
    labels = [item["text"] for row in client.calls[-1][1]["reply_markup"]["keyboard"] for item in row]
    assert labels == ["هشدارهای ثبت شده", "۱۰ ارز برتر"]
    assert notifier.get_updates(123) == []
    assert client.calls[-1][1]["offset"] == 123


def test_strong_signal_message_includes_family_scores_and_indicator_readings():
    message = TelegramNotifier.format_message({
        "symbol": "PF_TEST", "direction": "up", "ranking_score": 81.2,
        "family_scores": {"activity": 0.8, "order_flow": 0.9, "price_path": 0.7},
        "indicator_readings": {"relative_volume": 3.2, "taker_notional_imbalance": 0.65},
    }, 1_000_000)
    assert "Activity score: 0.8" in message
    assert "relative_volume" in message
    assert "PUMP / BUY" in message



def test_telegram_menu_contains_exactly_the_two_requested_buttons():
    client = _Client()
    notifier = TelegramNotifier("token", "chat", client=client)
    assert notifier.send_menu() is True
    keyboard = client.calls[-1][1]["reply_markup"]["keyboard"]
    labels = [item["text"] for row in keyboard for item in row]
    assert labels == ["هشدارهای ثبت شده", "۱۰ ارز برتر"]
