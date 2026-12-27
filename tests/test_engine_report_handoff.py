from types import SimpleNamespace

from app.engine0_orchestrator import Orchestrator


def test_engine_report_handoff_keeps_data_collection_and_directional_discovery():
    event = SimpleNamespace(evidence={
        "activity": {"status": "ready", "values": {"relative_volume": 3.2}},
        "order_flow": {"status": "ready", "values": {"notional_imbalance": 0.62}},
        "derivatives": {"status": "partial", "values": {}},
        "gradual_move": {"status": "ready", "values": {}},
        "risk": {"status": "ready", "values": {
            "data_quality_gate": "usable", "risk_flags": [],
        }},
        "research_family_assessment": {
            "pump": {
                "eligible": True,
                "pattern_stage": "six_family_evidence_qualified",
                "independent_confirmations": 2,
                "decision_score": {"score": 76.5, "evidence_coverage": 0.82},
                "rejection_reasons": [],
            },
            "dump": {
                "eligible": False,
                "pattern_stage": "rejected",
                "independent_confirmations": 0,
                "decision_score": {"score": 21.0, "evidence_coverage": 0.4},
                "rejection_reasons": ["directional_flow_not_aligned"],
            },
        },
        "research_threshold_candidates": [{
            "eligible": True, "direction": "up", "ranking_score": 76.5,
        }],
    })
    reports = Orchestrator._engine_reports_for_event(event, "up", {"basket_qualified": True})
    assert reports["data_collection"]["data_quality_gate"] == "usable"
    assert reports["data_collection"]["activity_status"] == "ready"
    assert reports["data_collection"]["flow_status"] == "ready"
    assert reports["coin_discovery"]["status"] == "qualified"
    assert reports["coin_discovery"]["score"] == 76.5
    assert reports["coin_discovery"]["independent_confirmations"] == 2


def test_engine_report_handoff_preserves_direction_specific_rejection():
    event = SimpleNamespace(evidence={
        "activity": {"status": "ready", "values": {}},
        "order_flow": {"status": "partial", "values": {}},
        "derivatives": {"status": "partial", "values": {}},
        "gradual_move": {"status": "ready", "values": {}},
        "risk": {"status": "ready", "values": {"data_quality_gate": "degraded"}},
        "research_family_assessment": {
            "dump": {
                "eligible": False,
                "pattern_stage": "rejected",
                "independent_confirmations": 0,
                "decision_score": {"score": 18.0, "evidence_coverage": 0.3},
                "rejection_reasons": ["no_directional_taker_flow"],
            },
        },
        "research_threshold_candidates": [],
    })
    reports = Orchestrator._engine_reports_for_event(event, "down", {
        "monitoring_score": 29.0, "stage": "monitoring_not_yet_qualified",
    })
    assert reports["coin_discovery"]["status"] == "monitoring"
    assert reports["coin_discovery"]["rejection_reasons"] == ["no_directional_taker_flow"]
    assert reports["data_collection"]["data_quality_gate"] == "degraded"


def test_hot_report_prints_both_engines_for_each_selected_coin():
    report = Orchestrator._format_hot_report([{
        "symbol": "PF_TEST",
        "direction": "up",
        "basket_rank": 1,
        "monitoring_score": 74.0,
        "abnormality_score": 74.0,
        "basket_qualified": True,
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
                "score": 74.0,
                "independent_confirmations": 2,
                "evidence_coverage": 0.8,
                "rejection_reasons": [],
            },
        },
    }], 1_000_000)
    assert "PF_TEST" in report
    assert "موتور اول — جمع‌آوری داده" in report
    assert "موتور دوم — کاشف" in report
