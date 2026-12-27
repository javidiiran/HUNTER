"""Research-derived, direction-separated early-pressure detector.

This module deliberately avoids heuristic weighted scores. The primary numerical
cutoff is the one-sided 3-sigma abnormality screen used by Fantazzini & Xiao
(2023). Taker-flow fields are one correlated family: CVD and buy/sell-ratio
deviations are never counted as independent confirmations.

This is a candidate gate, not a probability model. It requires sufficient
per-contract history and returns explicit missing/rejection reasons.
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
        "threshold_sigma": THREE_SIGMA,
        "volume_z": volume,
        "trade_count_z": trades,
        "rush_volume_z": rush,
        "rush_coverage": activity.get("literature_1h_rush_trade_coverage") is True,
    }


def _directional_flow(flow: dict, direction: int) -> tuple[bool, dict]:
    """One-sided own-baseline abnormality; correlated flow metrics are one family."""
    candidates = []
    cvd_z = flow.get("cvd_imbalance_robust_z")
    ratio_z = flow.get("buy_sell_ratio_robust_z")
    imbalance = flow.get("notional_imbalance")

    # CVD imbalance and buy/sell ratio come from the same taker stream. Use the
    # strongest available aligned deviation, but count the family only once.
    for name, value in (("cvd_imbalance", cvd_z), ("buy_sell_ratio", ratio_z)):
        if _number(value):
            candidates.append((direction * float(value), name, float(value)))
    best = max(candidates, default=None, key=lambda item: item[0])
    signed_imbalance = direction * float(imbalance) if _number(imbalance) else None

    # A z-score alone cannot create a directional vote: the current signed
    # taker imbalance must point the same way.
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

    def evaluate(self, activity: dict | None, flow: dict | None,\n                 path_metrics: dict | None = None, derivatives: dict | None = None) -> dict:
        activity = activity if isinstance(activity, dict) else {}
        flow = flow if isinstance(flow, dict) else {}
        participation_ok, participation_evidence, participation_details = _participation(activity)
        result = {}
        for direction, label in ((1, "pump"), (-1, "dump")):
            flow_ok, flow_details = _directional_flow(flow, direction)
            missing = []
            if not participation_ok:
                missing.append("published_1h_participation_anomaly_not_met_or_unavailable")
            if not flow_ok:
                missing.append("directional_taker_flow_3sigma_not_met_or_unavailable")
            result[label] = {
                "eligible": participation_ok and flow_ok,
                "direction": label,
                "independent_confirmations": int(participation_ok) + int(flow_ok),
                "participation": {
                    "passed": participation_ok,
                    "evidence": participation_evidence,
                    **participation_details,
                },
                "directional_flow": {"passed": flow_ok, **flow_details},
                "rejection_reasons": missing,
                "score_type": "rule_based_research_evidence_gate_not_probability",
            }
        result["method"] = "Fantazzini_Xiao_2023_30s_1h_3sigma_plus_directional_taker_flow_own_baseline_3sigma"
        return result
