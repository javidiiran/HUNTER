from scripts.audit_market_move_capability import history_coverage_complete


def test_history_coverage_requires_pagination_to_finish():
    assert history_coverage_complete({"pagination_complete": True, "coverage_fraction": 1.0})
    assert not history_coverage_complete({"pagination_complete": False, "coverage_fraction": 1.0})


def test_history_coverage_rejects_gaps_below_95_percent():
    assert history_coverage_complete({"pagination_complete": True, "coverage_fraction": 0.95})
    assert not history_coverage_complete({"pagination_complete": True, "coverage_fraction": 0.9499})
    assert not history_coverage_complete({"pagination_complete": True})


def test_market_audit_accepts_partial_coverage_at_ninety_percent():
    from scripts.audit_market_move_capability import market_coverage_acceptable
    assert market_coverage_acceptable(192, 184)
    assert not market_coverage_acceptable(192, 172)
    assert not market_coverage_acceptable(0, 0)
