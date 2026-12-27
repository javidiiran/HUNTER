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
    assert pump["pattern_stage"] == "prior_quiet_compression_then_abnormal_participation_and_directional_flow"
    assert pump["independent_confirmations"] == 2
