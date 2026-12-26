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



def test_training_ranking_key_ignores_holdout_metrics():
    from scripts.audit_market_move_capability import training_ranking_key

    stronger_train = {
        "train_capacity_score": 0.8,
        "train_p90_excursion_pct": 18.0,
        "train_target_hit_rate_pct": 12.0,
        "holdout_target_hit_rate_pct": 1.0,
    }
    weaker_train = {
        "train_capacity_score": 0.7,
        "train_p90_excursion_pct": 15.0,
        "train_target_hit_rate_pct": 10.0,
        "holdout_target_hit_rate_pct": 99.0,
    }
    assert training_ranking_key(stronger_train) > training_ranking_key(weaker_train)

    changed_holdout = {**stronger_train, "holdout_target_hit_rate_pct": 100.0}
    assert training_ranking_key(changed_holdout) == training_ranking_key(stronger_train)
