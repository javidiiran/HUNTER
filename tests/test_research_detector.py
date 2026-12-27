from app.research_detector import ResearchPatternDetector


def test_pump_and_dump_are_evaluated_independently_with_three_sigma_thresholds():
    detector = ResearchPatternDetector()
    result = detector.evaluate(
        {
            "literature_1h_volume_z": 3.4,
            "literature_1h_volume_3sigma": True,
            "literature_1h_rush_trade_coverage": False,
        },
        {
            "cvd_imbalance_robust_z": 3.2,
            "buy_sell_ratio_robust_z": 2.8,
            "notional_imbalance": 0.35,
        },
    )
    assert result["pump"]["eligible"] is True
    assert result["dump"]["eligible"] is False
    assert result["pump"]["independent_confirmations"] == 2


def test_correlated_flow_metrics_are_one_family_not_two_votes():
    result = ResearchPatternDetector().evaluate(
        {"literature_1h_trades_z": 3.5, "literature_1h_trades_3sigma": True},
        {"cvd_imbalance_robust_z": 3.4, "buy_sell_ratio_robust_z": 4.0,
         "notional_imbalance": 0.3},
    )
    assert result["pump"]["independent_confirmations"] == 2
    assert result["pump"]["directional_flow"]["family"] == "taker_trade_flow_single_correlated_family"


def test_dump_requires_negative_flow_anomaly_and_negative_taker_imbalance():
    result = ResearchPatternDetector().evaluate(
        {"literature_1h_volume_z": 3.1, "literature_1h_volume_3sigma": True},
        {"cvd_imbalance_robust_z": -3.8, "buy_sell_ratio_robust_z": -3.2,
         "notional_imbalance": -0.42},
    )
    assert result["dump"]["eligible"] is True
    assert result["pump"]["eligible"] is False


def test_missing_rush_coverage_cannot_trigger_rush_participation():
    result = ResearchPatternDetector().evaluate(
        {"literature_1h_rush_volume_z": 8.0,
         "literature_1h_rush_volume_3sigma": True,
         "literature_1h_rush_trade_coverage": False},
        {"cvd_imbalance_robust_z": 3.2, "notional_imbalance": 0.4},
    )
    assert result["pump"]["participation"]["passed"] is False


def test_flow_zscore_without_aligned_current_imbalance_is_not_directional():
    result = ResearchPatternDetector().evaluate(
        {"literature_1h_volume_z": 3.2, "literature_1h_volume_3sigma": True},
        {"cvd_imbalance_robust_z": 4.0, "notional_imbalance": -0.2},
    )
    assert result["pump"]["eligible"] is False
    assert result["dump"]["eligible"] is False


def test_detector_reports_compression_then_ignition_sequence_without_extra_vote():
    result = ResearchPatternDetector().evaluate(
        {
            "literature_1h_volume_z": 3.3,
            "literature_1h_volume_3sigma": True,
            "literature_compression_available": True,
            "literature_compression_below_prior_7h_median": True,
            "literature_compression_ratio": 0.4,
        },
        {"cvd_imbalance_robust_z": 3.5, "notional_imbalance": 0.4},
    )
    pump = result["pump"]
    assert pump["eligible"] is True
    assert pump["pattern_stage"] == "six_family_evidence_qualified"
    assert pump["independent_confirmations"] == 2



def test_detector_exposes_all_six_research_families_for_both_directions():
    result = ResearchPatternDetector().evaluate(
        {
            "literature_1h_volume_z": 3.5,
            "literature_1h_volume_3sigma": True,
            "literature_compression_available": True,
            "literature_compression_ratio": 0.6,
            "literature_compression_below_prior_7h_median": True,
            "median_recent_trade_notional": 2500,
            "median_trade_notional": 1000,
        },
        {
            "cvd_imbalance_robust_z": 3.4, "notional_imbalance": 0.4,
            "ofi": 12, "order_book_imbalance": 0.3,
            "ask_depth_change_fraction": -0.15,
        },
        {
            "3h": {"net_return": 0.01, "signed_persistence": 0.6,
                   "path_efficiency": 0.5, "realized_volatility": 0.02},
        },
        {"open_interest_change_5m": 0.03, "funding_rate": 0.0002},
        {"available": True, "btc_trend": "bullish", "btc_return_1h": 0.01,
         "btc_beta_12h": 1.1, "btc_correlation_12h": 0.7,
         "relative_strength_residual_1h": 0.004},
        {"spread_fraction": 0.001, "minimum_side_depth_quote": 25000,
         "data_quality_gate": "usable"},
    )
    pump = result["pump"]
    assert len(result["family_order"]) == 6
    assert list(pump["families"]) == result["family_order"]
    assert pump["families"]["1_trade_flow"]["passed"] is True
    assert pump["required_core_families"] == ["1_trade_flow", "2_abnormal_participation"]
    assert "mandatory" in pump["threshold_policy"]["directional_flow"]
    assert pump["families"]["2_abnormal_participation"]["passed"] is True
    assert pump["families"]["3_order_book_liquidity"]["directional_confirmation"] is True
    assert pump["families"]["4_volatility_compression"]["below_prior_7h_median"] is True
    assert pump["families"]["5_price_behavior"]["directional_confirmation"] is True
    assert pump["families"]["6_btc_and_derivatives_context"]["btc"]["trend"] == "bullish"
    assert pump["eligible"] is True


def test_missing_sixth_family_inputs_are_reported_unavailable_not_zero():
    result = ResearchPatternDetector().evaluate(
        {"literature_1h_volume_z": 3.1, "literature_1h_volume_3sigma": True},
        {"cvd_imbalance_robust_z": 3.2, "notional_imbalance": 0.3},
    )
    families = result["pump"]["families"]
    assert families["3_order_book_liquidity"]["status"] == "unavailable"
    assert families["4_volatility_compression"]["status"] == "unavailable"
    assert families["6_btc_and_derivatives_context"]["status"] == "unavailable"


def test_numeric_threshold_contract_is_exposed_for_each_symbol_and_direction():
    result = ResearchPatternDetector().evaluate(
        {"literature_1h_volume_z": 3.4, "literature_1h_volume_3sigma": True,
         "literature_1h_trades_z": 2.1, "literature_1h_rush_trade_coverage": False},
        {"cvd_imbalance_robust_z": 3.6, "buy_sell_ratio_robust_z": 2.7,
         "notional_imbalance": 0.31, "ofi": 0.2,
         "order_book_imbalance": 0.1, "ask_depth_change_fraction": -0.08},
        {"3h": {"net_return": 0.001, "signed_persistence": 0.2,
               "path_efficiency": 0.1}},
    )
    pump = result["pump"]
    dump = result["dump"]
    assert pump["eligible"] is True
    assert dump["eligible"] is False
    assert pump["families"]["1_trade_flow"]["threshold_aligned_robust_z"] == 3.0
    assert pump["families"]["2_abnormal_participation"]["volume_threshold_z"] == 3.0
    assert pump["families"]["2_abnormal_participation"]["trade_count_threshold_z"] == 3.0
    assert pump["families"]["3_order_book_liquidity"]["thresholds"]["direction_aligned_ofi"] == "> 0"
    assert pump["families"]["4_volatility_compression"]["thresholds"]["compression_ratio_to_prior_7h_median"] == "<= 1.0"
    assert pump["decision_score"]["threshold_contract"]["compression_full_strength_ratio"] == "<= 0.70; 0.70-1.00 scales continuously"
    assert pump["families"]["5_price_behavior"]["thresholds"]["direction_aligned_net_return"] == "> 0"
    assert "not_reported_paper_threshold" in result["method"]
    assert "own_baseline_robust_z" in dump["threshold_policy"]["directional_flow"]


def test_six_family_score_cannot_bypass_mandatory_primary_gates():
    result = ResearchPatternDetector().evaluate(
        {"literature_1h_volume_z": 1.2},
        {"cvd_imbalance_robust_z": 2.0, "notional_imbalance": 0.25,
         "ofi": 4.0, "order_book_imbalance": 0.2,
         "ask_depth_change_fraction": -0.35},
        {"3h": {"net_return": 0.025, "signed_persistence": 0.8,
               "path_efficiency": 0.7, "realized_volatility": 0.03}},
        {},
        {"available": True, "relative_strength_residual_1h": 0.012},
    )
    pump = result["pump"]
    assert pump["participation"]["passed"] is False
    assert pump["directional_flow"]["passed"] is False
    assert pump["eligible"] is False
    assert pump["decision_score"]["score"] >= 50
    assert pump["decision_score"]["evidence_coverage"] >= 0.55
    assert pump["decision_score"]["mandatory_primary_gates"] == {
        "abnormal_participation_3sigma": False,
        "direction_aligned_taker_flow_3_robust_sigma": False,
    }
    assert "published_1h_participation_anomaly_not_met_or_unavailable" in pump["rejection_reasons"]
    assert "directional_taker_flow_3sigma_not_met_or_unavailable" in pump["rejection_reasons"]
    assert pump["score_type"] == "six_family_weighted_evidence_index_not_probability"


def test_six_family_score_does_not_count_btc_as_independent_coin_confirmation():
    result = ResearchPatternDetector().evaluate(
        {}, {},
        {},
        {},
        {"available": True, "relative_strength_residual_1h": 0.05},
    )
    pump = result["pump"]
    assert pump["eligible"] is False
    assert pump["decision_score"]["confirming_families"] == []


def test_missing_family_weights_are_not_renormalized_into_an_inflated_score():
    result = ResearchPatternDetector().evaluate(
        {"literature_1h_volume_z": 3.2, "literature_1h_volume_3sigma": True},
        {"cvd_imbalance_robust_z": 3.2, "notional_imbalance": 0.4},
    )
    score = result["pump"]["decision_score"]
    assert score["score"] == 55.0
    assert score["evidence_coverage"] == 0.55
    assert score["missing_weight_is_not_renormalized"] is True


def test_insufficient_family_coverage_blocks_qualification_even_if_available_scores_are_strong():
    result = ResearchPatternDetector().evaluate(
        {}, {},
        {"3h": {"net_return": 0.03, "signed_persistence": 0.9}},
        {},
        {"available": True, "relative_strength_residual_1h": 0.02},
    )
    score = result["pump"]["decision_score"]
    assert score["score"] < 50.0
    assert score["evidence_coverage"] < 0.55
    assert result["pump"]["eligible"] is False



def test_participation_gate_alone_cannot_qualify_without_directional_flow():
    result = ResearchPatternDetector().evaluate(
        {"literature_1h_volume_z": 4.0, "literature_1h_volume_3sigma": True},
        {"cvd_imbalance_robust_z": 1.0, "notional_imbalance": 0.5},
    )
    assert result["pump"]["participation"]["passed"] is True
    assert result["pump"]["directional_flow"]["passed"] is False
    assert result["pump"]["eligible"] is False


def test_directional_flow_gate_alone_cannot_qualify_without_participation():
    result = ResearchPatternDetector().evaluate(
        {"literature_1h_volume_z": 1.0, "literature_1h_volume_3sigma": False},
        {"cvd_imbalance_robust_z": 4.0, "notional_imbalance": 0.5},
    )
    assert result["pump"]["participation"]["passed"] is False
    assert result["pump"]["directional_flow"]["passed"] is True
    assert result["pump"]["eligible"] is False



def test_measured_abrupt_one_bar_move_is_excluded_from_gradual_alerts():
    result = ResearchPatternDetector().evaluate(
        {"literature_1h_volume_z": 4.0, "literature_1h_volume_3sigma": True},
        {"cvd_imbalance_robust_z": 4.0, "notional_imbalance": 0.6},
        {"3h": {"net_return": 0.03, "signed_persistence": 0.8,
                "path_efficiency": 0.7, "largest_bar_return": 0.04,
                "largest_move_share": 0.70}},
        abrupt_spike_flag=True,
    )
    assert result["pump"]["eligible"] is False
    assert result["pump"]["decision_score"]["abrupt_move_veto"] is True
    assert "abrupt_one_bar_move_excluded_from_gradual_scanner" in result["pump"]["rejection_reasons"]
