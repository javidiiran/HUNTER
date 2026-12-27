"""Research-derived, direction-separated early-pressure detector.

The published 3-sigma abnormal-participation screen is sourced to Fantazzini &
Xiao (2023). The directional 3-sigma taker-flow threshold is a transparent
statistical hypothesis applied to each contract's own rolling baseline; it is
not claimed as a cutoff published by that paper and must be validated on Kraken.

CVD and buy/sell-ratio deviations are one correlated family, never two votes.
Compression, absorption, price-path and derivatives are reported as contextual
pattern stages and do not silently become extra independent confirmations.
"""
from __future__ import annotations

THREE_SIGMA = 3.0


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _participation(activity: dict) -> tuple[bool, list[str], dict]:
    evidence = []
    volume = activity.get("literature_1h_volume_z")
    trades = activity.get("literature_1h_trades_z")
    rush = activity.get("literature_1h_rush_volume_z")
    if activity.get("literature_1h_volume_3sigma") is True and _number(volume) and volume >= THREE_SIGMA:
        evidence.append("volume_3sigma")
    if activity.get("literature_1h_trades_3sigma") is True and _number(trades) and trades >= THREE_SIGMA:
        evidence.append("trade_count_3sigma")
    if (activity.get("literature_1h_rush_trade_coverage") is True
            and activity.get("literature_1h_rush_volume_3sigma") is True
            and _number(rush) and rush >= THREE_SIGMA):
        evidence.append("rush_order_volume_3sigma")
    return bool(evidence), evidence, {
        "threshold_sigma": THREE_SIGMA, "volume_z": volume,
        "trade_count_z": trades, "rush_volume_z": rush,
        "rush_coverage": activity.get("literature_1h_rush_trade_coverage") is True,
    }


def _directional_flow(flow: dict, direction: int) -> tuple[bool, dict]:
    """One-sided own-baseline abnormality; correlated flow metrics are one family."""
    candidates = []
    cvd_z = flow.get("cvd_imbalance_robust_z")
    ratio_z = flow.get("buy_sell_ratio_robust_z")
    imbalance = flow.get("notional_imbalance")
    for name, value in (("cvd_imbalance", cvd_z), ("buy_sell_ratio", ratio_z)):
        if _number(value):
            candidates.append((direction * float(value), name))
    best = max(candidates, default=None, key=lambda item: item[0])
    signed_imbalance = direction * float(imbalance) if _number(imbalance) else None
    passed = bool(best and best[0] >= THREE_SIGMA
                  and signed_imbalance is not None and signed_imbalance > 0)
    return passed, {
        "threshold_sigma": THREE_SIGMA,
        "selected_metric": best[1] if best else None,
        "selected_aligned_z": best[0] if best else None,
        "cvd_imbalance_robust_z": cvd_z,
        "buy_sell_ratio_robust_z": ratio_z,
        "directional_notional_imbalance": signed_imbalance,
        "family": "taker_trade_flow_single_correlated_family",
    }


class ResearchPatternDetector:
    """Produces independent Pump and Dump evidence gates from causal live features."""

    def evaluate(self, activity: dict | None, flow: dict | None,
                 path_metrics: dict | None = None, derivatives: dict | None = None) -> dict:
        activity = activity if isinstance(activity, dict) else {}
        flow = flow if isinstance(flow, dict) else {}
        path_metrics = path_metrics if isinstance(path_metrics, dict) else {}
        derivatives = derivatives if isinstance(derivatives, dict) else {}
        participation_ok, participation_evidence, participation_details = _participation(activity)
        result = {}
        for direction, label in ((1, "pump"), (-1, "dump")):
            flow_ok, flow_details = _directional_flow(flow, direction)
            absorption_key = "sell_pressure_absorption_proxy" if direction > 0 else "buy_pressure_absorption_proxy"
            absorption = flow.get(absorption_key)
            aligned_paths = [
                item for item in path_metrics.values()
                if isinstance(item, dict)
                and _number(item.get("net_return"))
                and _number(item.get("signed_persistence"))
                and float(item["net_return"]) * direction > 0
                and float(item["signed_persistence"]) * direction > 0
            ]
            oi_change = derivatives.get("open_interest_change_5m")
            missing = []
            if not participation_ok:
                missing.append("published_1h_participation_anomaly_not_met_or_unavailable")
            if not flow_ok:
                missing.append("directional_taker_flow_3sigma_not_met_or_unavailable")
            compression_preceded = (
                activity.get("literature_compression_available") is True
                and activity.get("literature_compression_below_prior_7h_median") is True
            )
            stage = (
                "prior_quiet_compression_then_abnormal_participation_and_directional_flow"
                if participation_ok and flow_ok and compression_preceded
                else "abnormal_participation_and_directional_flow"
                if participation_ok and flow_ok
                else "monitoring_incomplete_research_pattern"
            )
            result[label] = {
                "pattern_stage": stage,
                "eligible": participation_ok and flow_ok,
                "direction": label,
                "independent_confirmations": int(participation_ok) + int(flow_ok),
                "participation": {"passed": participation_ok,
                                  "evidence": participation_evidence, **participation_details},
                "directional_flow": {"passed": flow_ok, **flow_details},
                "quiet_compression": {
                    "available": activity.get("literature_compression_available") is True,
                    "below_prior_7h_median": activity.get("literature_compression_below_prior_7h_median") is True,
                    "ratio_to_prior_7h_median": activity.get("literature_compression_ratio"),
                    "role": "contextual_pattern_not_mandatory_gate",
                },
                "absorption": {
                    "proxy": absorption_key, "value": absorption,
                    "observed": _number(absorption) and absorption > 0,
                    "role": "contextual_pattern_not_mandatory_gate",
                },
                "price_confirmation": {
                    "aligned_path_horizons": len(aligned_paths),
                    "role": "path_gate_is_evaluated_separately",
                },
                "derivatives_context": {
                    "open_interest_change_5m": oi_change,
                    "open_interest_expanding": _number(oi_change) and oi_change > 0,
                    "funding_rate": derivatives.get("funding_rate"),
                    "role": "non_directional_corroboration_only",
                },
                "rejection_reasons": missing,
                "score_type": "rule_based_research_evidence_gate_not_probability",
            }
        result["method"] = "published_30s_1h_participation_3sigma_plus_experimental_own_baseline_taker_flow_3sigma"
        return result
