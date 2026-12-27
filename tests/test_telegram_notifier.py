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
    assert "پامپ / خرید" in payload["text"]
    assert "72.5/۱۰۰" in payload["text"]
    assert "زمان تهران:" in payload["text"]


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
    assert "هشدار رفتار غیرعادی بازار" in message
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
    assert "امتیاز فعالیت بازار: 0.8" in message
    assert "حجم نسبی: 3.2" in message
    assert "پامپ / خرید" in message



def test_telegram_menu_contains_exactly_the_two_requested_buttons():
    client = _Client()
    notifier = TelegramNotifier("token", "chat", client=client)
    assert notifier.send_menu() is True
    keyboard = client.calls[-1][1]["reply_markup"]["keyboard"]
    labels = [item["text"] for row in keyboard for item in row]
    assert labels == ["هشدارهای ثبت شده", "۱۰ ارز برتر"]



def test_signal_report_includes_six_timeframe_rating_and_macd_in_persian():
    message = TelegramNotifier.format_message({
        "symbol": "PF_TEST", "direction": "down", "ranking_score": 80,
        "technical_snapshot": {
            "status": "ok",
            "timeframes": {
                "5m": {"rating": "BULLISH", "macd_direction": "BEARISH"},
                "15m": {"rating": "BEARISH", "macd_direction": "BEARISH"},
                "30m": {"rating": "NEUTRAL", "macd_direction": "NEUTRAL"},
                "1h": {"rating": None, "macd_direction": None},
                "4h": {"rating": "BULLISH", "macd_direction": "BULLISH"},
                "1d": {"rating": "BEARISH", "macd_direction": "BEARISH"},
            },
        },
    }, 1_000_000)
    assert "رتبه‌بندی تکنیکال ALL" in message
    assert "مکدی" in message
    assert "۵د:" in message and "۱۵د:" in message and "۳۰د:" in message
    assert "۱س:" in message and "۴س:" in message and "روز:" in message
    assert "🟢" in message and "🔴" in message and "🟡" in message and "⚪" in message



def test_signal_and_manual_report_both_keep_keyboard_attached():
    client = _Client()
    notifier = TelegramNotifier("token", "chat", client=client)

    assert notifier.send({"symbol": "PF_TEST", "direction": "up"}, 1_000_000)
    signal_payload = client.calls[-1][1]
    assert [item["text"] for row in signal_payload["reply_markup"]["keyboard"] for item in row] == [
        "هشدارهای ثبت شده", "۱۰ ارز برتر", "نتایج هشدارها", "عملکرد آستانه‌ها"
    ]

    assert notifier.send_report("<b>گزارش دستی</b>")
    report_payload = client.calls[-1][1]
    assert [item["text"] for row in report_payload["reply_markup"]["keyboard"] for item in row] == [
        "هشدارهای ثبت شده", "۱۰ ارز برتر", "نتایج هشدارها", "عملکرد آستانه‌ها"
    ]



def test_signal_message_displays_directional_historical_move_capacity():
    message = TelegramNotifier.format_message({
        "symbol": "PF_TEST", "direction": "up", "ranking_score": 82,
        "move_capacity_score": 0.85,
        "move_capacity_profile": {
            "directions": {"up": {"p90_excursion": 0.14, "target_hit_rate": 0.12}}
        },
    }, 1_000_000)
    assert "ظرفیت تاریخی حرکت ۱۲ساعته: 85.0/۱۰۰" in message
    assert "صدک ۹۰ حرکت مساعد تاریخی: 14.00٪" in message
    assert "نرخ تاریخی لمس هدف ۱۰٪: 12.00٪" in message



def test_signal_message_displays_all_six_research_family_readings():
    message = TelegramNotifier.format_message({
        "symbol": "PF_TEST", "direction": "up", "ranking_score": 90,
        "research_families": {
            "1_trade_flow": {"cvd_imbalance_robust_z": 3.4,
                             "buy_sell_ratio_robust_z": 3.1,
                             "directional_notional_imbalance": 0.6},
            "2_abnormal_participation": {"volume_z": 3.5, "trade_count_z": 3.2,
                                         "rush_volume_z": 3.1,
                                         "median_recent_trade_notional": 2000,
                                         "median_trade_notional_own_baseline": 1000},
            "3_order_book_liquidity": {"direction_aligned_ofi": 12,
                                       "order_book_imbalance": 0.4,
                                       "opposing_depth_change_fraction": -0.2,
                                       "spread_fraction": 0.001},
            "4_volatility_compression": {"compression_ratio_to_prior_7h_median": 0.6,
                                         "below_prior_7h_median": True},
            "5_price_behavior": {"aligned_horizons": {"3h": {}},
                                 "directional_confirmation": True},
            "6_btc_and_derivatives_context": {
                "btc": {"trend": "bullish", "return_1h": 0.01,
                        "beta_12h": 1.2},
                "derivatives": {"open_interest_change_5m": 0.03,
                                "funding_rate": 0.0002,
                                "direction_aligned_liquidation_share": 0.8},
            },
        },
    }, 1_000_000)
    assert "شش خانواده شاخص پژوهشی" in message
    for label in ("۱ جریان معاملات", "۲ مشارکت غیرعادی", "۳ دفتر سفارش",
                  "۴ فشردگی/نوسان", "۵ رفتار قیمت", "۶ BTC/مشتقات"):
        assert label in message
    assert "3.5" in message and "0.6" in message and "bullish" in message


def test_selected_coin_report_shows_both_engine_results():
    candidate = {
        "symbol": "PF_TEST",
        "direction": "up",
        "ranking_score": 77.0,
        "engine_reports": {
            "data_collection": {
                "data_quality_gate": "usable",
                "activity_status": "ready",
                "flow_status": "ready",
                "derivatives_status": "partial",
                "price_path_status": "ready",
            },
            "coin_discovery": {
                "status": "qualified",
                "score": 77.0,
                "independent_confirmations": 2,
                "evidence_coverage": 0.8,
                "pattern_stage": "six_family_evidence_qualified",
            },
        },
    }
    lines = TelegramNotifier._engine_report_lines(candidate)
    message = TelegramNotifier.format_message(candidate, 1_000_000)
    assert any("موتور اول — جمع‌آوری داده" in line for line in lines)
    assert any("موتور دوم — کاشف" in line for line in lines)
    assert "قابل استفاده" in message
    assert "تأییدشده برای هشدار" in message
    assert "PF_TEST" in message


def test_selected_coin_report_marks_discovery_watchlist_without_claiming_qualification():
    lines = TelegramNotifier._engine_report_lines({
        "engine_reports": {
            "data_collection": {"data_quality_gate": "degraded"},
            "coin_discovery": {
                "status": "monitoring",
                "score": 31.5,
                "rejection_reasons": ["missing_directional_flow_confirmation"],
            },
        },
    })
    assert any("هنوز واجد هشدار نیست" in line for line in lines)
    assert any("missing_directional_flow_confirmation" in line for line in lines)
