from app.engine6_risk import RiskClassificationEngine
from app.models import EngineResult, MarketSnapshot, ScanEvent


def test_missing_market_depth_is_degraded_not_hard_blocked():
    s = MarketSnapshot("PF_TESTUSD", 1000, price=10, bid=9.99, ask=10.01,
        source_status={"trades": "ok", "orderbook": "stream_ok_checksum_valid", "stream_status": "connected"})
    r = RiskClassificationEngine().evaluate(s)
    assert r.values["data_quality_gate"] == "degraded"


def _event(symbol, net, path_direction, activity_ratio=2.5, flow=None, retrace=0.02, oi=0.04):
    return ScanEvent(
        symbol=symbol, timestamp_ms=1000, direction="undetermined",
        event_class="monitoring", activity_score=None, flow_score=None,
        derivatives_context={}, persistence_score=None, risk_score=0,
        evidence={
            "risk": {"values": {"data_quality_gate": "usable"}},
            "gradual_move": {"values": {"path_metrics": {
                "3h": {"net_return": net, "signed_persistence": 0.8 if path_direction > 0 else -0.8,
                       "path_efficiency": 0.7, "retracement_fraction": retrace,
                       "direction": path_direction}
            }}},
            "activity": {"values": {"relative_volume": activity_ratio,
                "relative_trade_count": activity_ratio,
                "relative_volume_30s": activity_ratio,
                "volume_robust_z_30s": 4.0,
                "literature_1h_volume_z": 4.0,
                "literature_1h_rush_volume_z": 4.0,
                "literature_1h_trades_z": 4.0,
                "literature_1h_volume_3sigma": activity_ratio is not None,
                "literature_1h_rush_volume_3sigma": True,
                "literature_1h_rush_trade_coverage": activity_ratio is not None}},
            "order_flow": {"values": {"notional_imbalance": flow,
                "cvd_imbalance_robust_z": (3.5 * (1 if flow > 0 else -1)) if flow is not None else None,
                "buy_sell_ratio_robust_z": (3.2 * (1 if flow > 0 else -1)) if flow is not None else None,
                "ofi": (1 if path_direction > 0 else -1) if flow is not None else None}},
            "derivatives": {"values": {"open_interest_change_fraction": oi}},
        })


def test_six_percent_initial_move_can_still_be_an_eligible_developing_candidate():
    engine = RiskClassificationEngine()
    candidate = engine._continuation_candidate(_event("PF_UP", 0.06, 1, flow=0.65))
    assert candidate is not None
    assert candidate["initial_move_pct"] == 6.0


def test_bearish_path_is_ranked_using_direction_relative_persistence():
    engine = RiskClassificationEngine()
    candidate = engine._continuation_candidate(_event("PF_DOWN", -0.007, -1, flow=-0.65))
    assert candidate is not None
    assert candidate["direction"] == "down"


def test_no_independent_confirmation_means_no_candidate():
    engine = RiskClassificationEngine()
    event = _event("PF_NONE", 0.08, 1, activity_ratio=None)
    candidate = engine._continuation_candidate(event)
    assert candidate is None


def test_rank_candidates_returns_one_cross_direction_top_ten_distinct_basket():
    events = []
    for i in range(14):
        event = _event(f"PF_{i}", 0.01, 1, activity_ratio=3.0)
        event.evidence["continuation_candidate"] = {
            "eligible": True, "ranking_score": 50 + i, "direction": "up"
        }
        events.append(event)
    down = _event("PF_SHORT", -0.001, -1, flow=-0.65)
    down.evidence["continuation_candidate"] = {
        "eligible": True, "ranking_score": 80, "direction": "down"
    }
    ranked = RiskClassificationEngine.rank_candidates(events + [down])
    assert len(ranked) == 15
    assert ranked[0]["symbol"] == "PF_SHORT"
    assert [x["basket_rank"] for x in ranked[:10]] == list(range(1, 11))
    assert sum(x["basket_member"] for x in ranked) == 10
    assert sum(x["direction"] == "up" for x in ranked[:10]) == 9
    assert sum(x["direction"] == "down" for x in ranked[:10]) == 1
    assert all(x["eligible"] for x in ranked)


def test_rank_candidates_keeps_only_strongest_direction_for_duplicate_symbol():
    event = _event("PF_BOTH", 0.01, 1)
    event.evidence["research_threshold_candidates"] = [
        {"eligible": True, "ranking_score": 62, "direction": "up"},
        {"eligible": True, "ranking_score": 71, "direction": "down"},
    ]
    ranked = RiskClassificationEngine.rank_candidates([event])
    assert len(ranked) == 1
    assert ranked[0]["direction"] == "down"


def test_pre_move_candidate_uses_activity_and_directional_orderflow_without_large_price_move():
    engine = RiskClassificationEngine()
    event = _event("PF_PREMOVE", 0.003, 1, activity_ratio=3.0, flow=0.65, retrace=0.0)
    candidate = engine._continuation_candidate(event)
    assert candidate is not None
    assert candidate["candidate_stage"] == "pre_move_pressure"
    assert candidate["direction"] == "up"


def test_final_research_ranker_cannot_bypass_failed_price_entry_window():
    source = _event("PF_ENTRY_REJECT", -0.01, -1, activity_ratio=3.0, flow=0.65, retrace=0.0)
    results = [
        EngineResult("activity", "PF_ENTRY_REJECT", 1000, "ready",
                     source.evidence["activity"]["values"]),
        EngineResult("order_flow", "PF_ENTRY_REJECT", 1000, "ready",
                     source.evidence["order_flow"]["values"]),
        EngineResult("derivatives", "PF_ENTRY_REJECT", 1000, "ready",
                     source.evidence["derivatives"]["values"]),
        EngineResult("gradual_move", "PF_ENTRY_REJECT", 1000, "ready",
                     source.evidence["gradual_move"]["values"]),
        EngineResult("risk", "PF_ENTRY_REJECT", 1000, "ready",
                     {"data_quality_gate": "usable"}),
    ]
    snapshot = MarketSnapshot("PF_ENTRY_REJECT", 1000, price=100.0)
    classified = RiskClassificationEngine().classify(snapshot, results)
    assert classified.evidence["research_family_assessment"]["pump"]["eligible"] is True
    assert classified.evidence["candidate_rejection_diagnostics"][0]["reason"] == (
        "price_path_outside_entry_window"
    )
    assert classified.evidence["research_threshold_candidates"] == []
    assert RiskClassificationEngine.rank_candidates([classified]) == []


def test_no_candidate_without_directional_flow_before_price_expansion():
    engine = RiskClassificationEngine()
    event = _event("PF_NO_DIRECTION", 0.001, 1, activity_ratio=3.0, flow=None, retrace=0.0)
    assert engine._continuation_candidate(event) is None


def test_btc_regime_adjusts_directional_score_without_hard_veto():
    engine = RiskClassificationEngine()
    bearish_btc = {
        "available": True, "btc_trend": "bearish", "btc_trend_score": -0.8,
        "btc_return_15m": -0.004, "btc_return_1h": -0.02,
        "btc_return_4h": -0.04, "btc_return_12h": -0.05,
        "btc_beta_12h": 1.2, "btc_correlation_12h": 0.8,
        "relative_strength_residual_1h": 0.01,
    }
    up_score, up_details = engine._btc_family(bearish_btc, 1)
    down_score, down_details = engine._btc_family(bearish_btc, -1)
    assert up_score < down_score
    assert up_details["hard_veto"] is False
    assert down_details["btc_trend"] == "bearish"


def test_btc_context_missing_does_not_create_fake_confirmation():
    score, details = RiskClassificationEngine._btc_family({"available": False}, 1)
    assert score is None
    assert details["status"] == "unavailable"


def test_btc_wide_activity_is_discounted_in_coin_specific_participation_score():
    values = {"relative_volume": 3.0, "relative_trade_count": 3.0}
    standalone = RiskClassificationEngine._activity_family(values)
    btc_wide = RiskClassificationEngine._activity_family(
        values, {"btc_relative_volume_1m": 3.0}
    )
    assert btc_wide < standalone


def test_btc_taker_flow_changes_market_context_directional_score():
    context = {
        "available": True, "btc_trend": "neutral", "btc_trend_score": 0.0,
        "btc_return_1h": 0.0, "btc_beta_12h": 1.0, "btc_correlation_12h": 0.7,
        "btc_taker_notional_imbalance": -0.8,
    }
    long_score, _ = RiskClassificationEngine._btc_family(context, 1)
    short_score, _ = RiskClassificationEngine._btc_family(context, -1)
    assert short_score > long_score



def test_material_liquidation_flow_adds_directional_confirmation():
    base = {
        "notional_imbalance": 0.0,
        "buy_notional": 1000.0,
        "sell_notional": 1000.0,
        "liquidation_buy_notional": 180.0,
        "liquidation_sell_notional": 0.0,
    }
    long_score = RiskClassificationEngine._flow_family(base, 1)
    short_score = RiskClassificationEngine._flow_family(base, -1)
    assert long_score > short_score


def test_allows_directional_initial_move_up_to_five_percent():
    engine = RiskClassificationEngine()
    event = _event("PF_EARLY", 0.045, 1, activity_ratio=3.0, flow=0.65, retrace=0.0)
    candidate = engine._continuation_candidate(event)
    assert candidate is not None
    assert candidate["initial_move_pct"] == 4.5
    assert candidate["candidate_stage"] == "developing_move"


def test_allows_directional_initial_move_above_five_percent_without_excessive_counter_move():
    engine = RiskClassificationEngine()
    event = _event("PF_LATE", 0.061, 1, activity_ratio=3.0, flow=0.65, retrace=0.0)
    candidate = engine._continuation_candidate(event)
    assert candidate is not None
    assert candidate["initial_move_pct"] == 6.1
    assert candidate["entry_window_max_initial_move_pct"] is None


def test_rejects_counter_move_worse_than_two_percent():
    engine = RiskClassificationEngine()
    event = _event("PF_COUNTER", -0.021, 1, activity_ratio=3.0, flow=0.65, retrace=0.0)
    assert engine._continuation_candidate(event) is None


def test_activity_and_taker_flow_are_core_families_when_oi_and_ofi_are_unavailable():
    engine = RiskClassificationEngine()
    event = _event("PF_TWO_FAMILIES", 0.003, 1, activity_ratio=3.0, flow=0.65, retrace=0.0, oi=None)
    event.evidence["order_flow"]["values"]["ofi"] = None
    candidate = engine._continuation_candidate(event)
    assert candidate is not None
    assert candidate["independent_confirmation_families"] == 3
    assert candidate["directional_confirmation_policy"] == (
        "six_family_weighted_evidence_score; minimum_two_independent_coin_specific_families; "
        "BTC_is_context_only_and_cannot_create_eligibility"
    )


def test_counter_move_is_not_a_started_early_candidate():
    engine = RiskClassificationEngine()
    event = _event("PF_COUNTER_ONLY", -0.003, 1, activity_ratio=3.0, flow=0.65, retrace=0.0)
    assert engine._continuation_candidate(event) is None


def test_zero_price_expansion_can_qualify_as_pre_move_pressure():
    engine = RiskClassificationEngine()
    event = _event("PF_ZERO_MOVE", 0.0, 1, activity_ratio=3.0, flow=0.65, retrace=0.0)
    candidate = engine._continuation_candidate(event)
    assert candidate is not None
    assert candidate["candidate_stage"] == "pre_move_pressure"
    assert candidate["move_already_started"] is False
    assert candidate["pre_main_move_only"] is True


def test_missing_price_path_history_does_not_block_pre_move_threshold_alert():
    engine = RiskClassificationEngine()
    event = _event("PF_NO_PATH", 0.0, 1, activity_ratio=3.0, flow=0.65, retrace=0.0)
    event.evidence["gradual_move"]["values"]["path_metrics"] = {}
    candidate = engine._continuation_candidate(event)
    assert candidate is not None
    assert candidate["eligible"] is True
    assert candidate["initial_move_pct"] == 0.0
    assert candidate["price_path_available"] is False



def test_hot_watchlist_keeps_unqualified_directional_candidates_top_ten_per_side():
    engine = RiskClassificationEngine()
    events = []
    for i in range(14):
        events.append(_event(f"PF_HOT_{i}", 0.006 + i * 0.0001, 1, activity_ratio=3.0, flow=0.65))
    for i in range(12):
        events.append(_event(f"PF_COLD_{i}", -0.006 - i * 0.0001, -1, activity_ratio=3.0, flow=-0.65))
    qualified = [{"symbol": "PF_HOT_13", "direction": "up"}]
    hot = engine.rank_hot_watchlist(events, qualified, limit_per_direction=10)
    up = [x for x in hot if x["direction"] == "up"]
    down = [x for x in hot if x["direction"] == "down"]
    assert len(up) == 10
    assert len(down) == 10
    assert all(x["stage"] == "monitoring_not_yet_qualified" for x in hot)
    assert all(x["symbol"] != "PF_HOT_13" for x in up)
    assert up[0]["monitoring_score"] >= up[-1]["monitoring_score"]



def test_hot_watchlist_ranks_own_baseline_abnormality_ahead_of_larger_price_move():
    engine = RiskClassificationEngine()
    ordinary_burst = _event("PF_ORDINARY", 0.06, 1, activity_ratio=2.5, flow=0.65)
    exceptional_burst = _event("PF_EXCEPTIONAL", 0.001, 1, activity_ratio=8.0, flow=0.65)
    hot = engine.rank_hot_watchlist([ordinary_burst, exceptional_burst], [], limit_per_direction=10)
    up = [x for x in hot if x["direction"] == "up"]
    assert up[0]["symbol"] == "PF_EXCEPTIONAL"
    assert up[0]["abnormality_score"] > up[1]["abnormality_score"]
    assert up[0]["own_baseline_deviation"]["strongest_relative_activity"] == 8.0


def test_hot_watchlist_does_not_rank_large_price_move_without_own_baseline_anomaly():
    engine = RiskClassificationEngine()
    normal_activity = _event("PF_NORMAL", 0.08, 1, activity_ratio=1.0, flow=0.65)
    normal_activity.evidence["activity"]["values"]["volume_robust_z_30s"] = 0.0
    normal_activity.evidence["order_flow"]["values"]["cvd_imbalance_robust_z"] = 0.0
    normal_activity.evidence["order_flow"]["values"]["buy_sell_ratio_robust_z"] = 0.0
    hot = engine.rank_hot_watchlist([normal_activity], [], limit_per_direction=10)
    assert hot == []



def test_pump_and_dump_own_baseline_weights_follow_distinct_archive_evidence():
    values = {
        "relative_volume": 3.0,
        "relative_trade_count": 2.0,
        "volume_robust_z_30s": 4.0,
        "median_recent_trade_notional": 1800.0,
        "median_trade_notional": 1000.0,
    }
    flow = {"cvd_imbalance_robust_z": 3.0, "buy_sell_ratio_robust_z": 2.0}
    pump_score, pump = RiskClassificationEngine._own_baseline_anomaly(values, flow, 1)
    dump_score, dump = RiskClassificationEngine._own_baseline_anomaly(values, flow, -1)
    assert pump_score is not None and dump_score is not None
    assert pump["weights"]["correlated_taker_flow_family"] == 40
    assert dump["weights"]["correlated_taker_flow_family"] == 50
    assert dump["weights"]["large_trade_size_vs_own_baseline"] == 25
    assert pump["weights"]["large_trade_size_vs_own_baseline"] == 20
    assert dump["direction"] == "dump"
    assert pump["direction"] == "pump"


def test_direction_aligned_flow_changes_own_baseline_score_not_price_move():
    values = {"relative_volume": 2.5, "volume_robust_z_30s": 3.0}
    aligned = {"cvd_imbalance_robust_z": 4.0, "buy_sell_ratio_robust_z": 3.0}
    opposed = {"cvd_imbalance_robust_z": -4.0, "buy_sell_ratio_robust_z": -3.0}
    aligned_score, _ = RiskClassificationEngine._own_baseline_anomaly(values, aligned, 1)
    opposed_score, _ = RiskClassificationEngine._own_baseline_anomaly(values, opposed, 1)
    assert aligned_score > opposed_score



def test_low_historical_pump_capacity_is_context_until_cutoff_is_calibrated():
    engine = RiskClassificationEngine()
    event = _event("PF_LTC_LIKE", 0.003, 1, activity_ratio=3.0, flow=0.65, retrace=0.0)
    event.evidence["risk"]["values"]["move_capability_profile"] = {
        "status": "available",
        "directions": {"up": {"capacity_score": 0.49, "capacity_eligible": False,
                              "capacity_rejection_reasons": ["12h_target_hit_rate_below_5pct"]},
                       "down": {"capacity_score": 0.80, "capacity_eligible": True}},
    }
    candidate = engine._continuation_candidate(event)
    assert candidate is not None
    assert candidate["move_capacity_score"] == 0.49


def test_high_historical_move_capacity_is_a_rank_modifier_not_a_probability():
    engine = RiskClassificationEngine()
    event = _event("PF_HIGH_CAPACITY", 0.003, 1, activity_ratio=3.0, flow=0.65, retrace=0.0)
    event.evidence["risk"]["values"]["move_capability_profile"] = {
        "status": "available",
        "directions": {"up": {"capacity_score": 0.90, "p90_excursion": 0.14,
                               "target_hit_rate": 0.12}},
    }
    candidate = engine._continuation_candidate(event)
    assert candidate is not None
    assert candidate["move_capacity_score"] == 0.90
    assert candidate["score_type"] == "six_family_weighted_evidence_index_not_probability"


def test_l2_liquidity_family_rewards_directional_book_imbalance_and_ask_pulling():
    bullish = {
        "order_book_imbalance": 0.60,
        "ask_depth_change_fraction": -0.20,
        "sell_pressure_absorption_proxy": 0.80,
    }
    bearish = {
        "order_book_imbalance": -0.60,
        "bid_depth_change_fraction": -0.20,
        "buy_pressure_absorption_proxy": 0.80,
    }
    up = RiskClassificationEngine._liquidity_family(bullish, 1)
    down = RiskClassificationEngine._liquidity_family(bearish, -1)
    assert up > 0.80
    assert down > 0.80
    assert RiskClassificationEngine._liquidity_family({}, 1) is None


def test_extreme_participation_requires_published_three_sigma_feature_not_legacy_multipliers():
    legacy_only = {
        "relative_volume": 100.0,
        "relative_trade_count": 100.0,
        "rush_trade_share_1m": 0.99,
        "rush_trade_notional_share_1m": 0.99,
    }
    extreme, details = RiskClassificationEngine._extreme_participation(legacy_only)
    assert extreme is False
    assert details["threshold_sigma"] == 3.0
    assert details["method"].startswith("Fantazzini_Xiao_2023")


def test_published_volume_three_sigma_flag_qualifies_without_arbitrary_x_multiple():
    values = {
        "literature_1h_volume_z": 3.01,
        "literature_1h_volume_3sigma": True,
        "literature_1h_rush_trade_coverage": False,
        "relative_volume": 1.1,
    }
    extreme, _ = RiskClassificationEngine._extreme_participation(values)
    assert extreme is True


def test_rush_order_signal_is_ignored_when_full_trade_window_is_missing():
    values = {
        "literature_1h_rush_volume_z": 8.0,
        "literature_1h_rush_volume_3sigma": True,
        "literature_1h_rush_trade_coverage": False,
    }
    extreme, _ = RiskClassificationEngine._extreme_participation(values)
    assert extreme is False



def test_extreme_btc_regime_is_context_not_an_unvalidated_directional_veto():
    allowed, reason = RiskClassificationEngine._market_regime_allows(
        {"available": True, "btc_trend": "bearish", "btc_trend_score": -0.95}, 1
    )
    assert allowed is True
    assert "context_only" in reason



def test_live_candidate_contains_six_family_evidence_vector():
    engine = RiskClassificationEngine()
    event = _event("PF_SIX_FAMILIES", 0.003, 1, activity_ratio=3.0, flow=0.65)
    event.evidence["order_flow"]["values"].update({
        "order_book_imbalance": 0.4,
        "bid_depth_change_fraction": 0.02,
        "ask_depth_change_fraction": -0.10,
        "sell_pressure_absorption_proxy": 0.7,
    })
    event.evidence["risk"]["values"].update({
        "btc_context": {"available": True, "btc_trend": "bullish",
                        "btc_return_1h": 0.01, "btc_beta_12h": 1.0,
                        "btc_correlation_12h": 0.8},
        "spread_fraction": 0.001,
        "minimum_side_depth_quote": 50000,
    })
    candidate = engine._continuation_candidate(event)
    assert candidate is not None
    assert len(candidate["research_families"]) == 6
    assert "5_price_behavior" in candidate["research_families"]
    assert "6_btc_and_derivatives_context" in candidate["research_families"]


def test_research_threshold_crossing_alert_does_not_wait_for_price_path_or_move_profile():
    engine = RiskClassificationEngine()
    event = _event("PF_PRE_EXPLOSION", 0.0, 1, activity_ratio=3.0, flow=0.65)
    event.evidence["gradual_move"]["values"]["path_metrics"] = {}
    candidate = engine._continuation_candidate(event)
    assert candidate is not None
    assert candidate["eligible"] is True
    assert candidate["candidate_stage"] == "pre_move_pressure"
    assert candidate["price_path_available"] is False
    assert candidate["alert_trigger"] == "per_symbol_research_threshold_crossing"
    assert candidate["move_capacity_score"] is None



def test_rank_candidates_keeps_only_stronger_direction_for_same_contract():
    event = ScanEvent(
        symbol="PF_BOTH", timestamp_ms=1000, direction="undetermined",
        event_class="monitoring", activity_score=None, flow_score=None,
        derivatives_context={}, persistence_score=None, risk_score=0,
        evidence={"research_threshold_candidates": [
            {"eligible": True, "direction": "up", "ranking_score": 3.8},
            {"eligible": True, "direction": "down", "ranking_score": 3.4},
        ]},
    )
    candidates = RiskClassificationEngine.rank_candidates([event])
    assert [(x["symbol"], x["direction"]) for x in candidates] == [("PF_BOTH", "up")]



def test_last_trade_timestamp_does_not_make_a_valid_ticker_stale():
    snapshot = MarketSnapshot(
        "PF_TESTUSD", 1000, price=10, bid=9.99, ask=10.01,
        source_status={
            "trades": "ok", "trade_subscription": "subscribed",
            "orderbook": "stream_ok_checksum_valid", "stream_status": "connected",
            "ticker_age_seconds": 86400,
        },
        bid_depth=50000, ask_depth=50000,
    )
    result = RiskClassificationEngine().evaluate(snapshot)
    assert "stale_ticker" not in result.values["risk_flags"]
    assert result.values["data_quality_gate"] == "usable"


def test_quiet_but_healthy_trade_subscription_is_not_a_hard_data_block():
    snapshot = MarketSnapshot(
        "PF_TESTUSD", 1000, price=10, bid=9.99, ask=10.01,
        source_status={
            "trades": "subscribed_no_recent_trade", "trade_subscription": "subscribed",
            "orderbook": "stream_ok_checksum_valid", "stream_status": "connected",
        },
        bid_depth=50000, ask_depth=50000,
    )
    result = RiskClassificationEngine().evaluate(snapshot)
    assert result.values["data_quality_gate"] == "degraded"
    assert "no_recent_trade_event" in result.values["risk_flags"]
    assert result.values["data_quality_gate"] != "blocked"



def test_missing_or_invalid_live_price_hard_blocks_signal_eligibility():
    snapshot = MarketSnapshot(
        "PF_NO_PRICE", 1000, price=None, bid=9.99, ask=10.01,
        bid_depth=50000, ask_depth=50000,
        source_status={
            "trade_subscription": "subscribed", "trades": "ok",
            "orderbook": "stream_ok_checksum_valid", "stream_status": "connected",
        },
    )
    result = RiskClassificationEngine().evaluate(snapshot)
    assert result.values["data_quality_gate"] == "blocked"
    assert "price_missing_or_invalid" in result.values["risk_flags"]
