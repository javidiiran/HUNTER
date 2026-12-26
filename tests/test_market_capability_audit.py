from scripts.audit_market_move_capability import history_coverage_complete


def test_history_coverage_requires_pagination_to_finish():
    assert history_coverage_complete({"pagination_complete": True, "coverage_fraction": 1.0})
    assert not history_coverage_complete({"pagination_complete": False, "coverage_fraction": 1.0})


def test_history_coverage_rejects_gaps_below_95_percent():
    assert history_coverage_complete({"pagination_complete": True, "coverage_fraction": 0.95})
    assert not history_coverage_complete({"pagination_complete": True, "coverage_fraction": 0.9499})
    assert not history_coverage_complete({"pagination_complete": True})
