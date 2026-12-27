"""Six-family, direction-separated research-pattern detector.

The live scanner exposes all six research families independently. Only the
published short-chunk participation screen (3 sigma) and the explicitly
experimental own-baseline directional-flow screen (3 robust sigma) are hard
early-pressure gates. L2, volatility, price response, BTC and derivatives are
measured and reported without fabricating missing observations or claiming
unpublished universal thresholds.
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
        "threshold_sigma": THREE_SIGMA, "volume_threshold_z": THREE_SIGMA,
        "trade_count_threshold_z": THREE_SIGMA, "rush_volume_threshold_z": THREE_SIGMA,
        "threshold_scope": "per_symbol_rolling_30s_chunks_previous_1h",
        "threshold_source": "Fantazzini_Xiao_2023_feature_window_and_3sigma_abnormal_volume_screen",
        "volume_z": volume,
        "trade_count_z": trades, "rush_volume_z": rush,
        "rush_coverage": activity.get("literature_1h_rush_trade_coverage") is True,
        "relative_volume_1m": activity.get("relative_volume"),
        "relative_trade_count_1m": activity.get("relative_trade_count"),
        "rush_trade_share_1m": activity.get("rush_trade_share_1m"),
        "rush_trade_notional_share_1m": activity.get("rush_trade_notional_share_1m"),
        "median_recent_trade_notional": activity.get("median_recent_trade_notional"),
        "median_trade_notional_own_baseline": activity.get("median_trade_notional"),
        "intertrade_seconds_median": activity.get("intertrade_seconds_median"),
        "volume_acceleration_ratio": activity.get("acceleration_ratio"),
        "trade_count_acceleration_ratio": activity.get("trade_count_acceleration_ratio"),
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
        "threshold_aligned_robust_z": THREE_SIGMA,
        "threshold_notional_imbalance": 0.0,
        "threshold_scope": "per_symbol_rolling_taker_flow_baseline",
        "threshold_method": "direction_aligned_robust_z_from_own_baseline; positive_signed_notional_imbalance",
        "threshold_source": "research_z_score_feature_method_plus_explicit_operational_3_robust_sigma_cutoff; not a paper-reported universal cutoff",
        "selected_metric": best[1] if best else None,
        "selected_aligned_z": best[0] if best else None,
        "cvd_imbalance_robust_z": cvd_z,
        "buy_sell_ratio_robust_z": ratio_z,
        "directional_notional_imbalance": signed_imbalance,
        "cvd_delta": flow.get("cvd_delta"),
        "buy_sell_notional_ratio": flow.get("buy_sell_notional_ratio"),
        "family": "taker_trade_flow_single_correlated_family",
    }


def _liquidity_family(flow: dict, direction: int, risk: dict | None = None) -> dict:
    risk = risk if isinstance(risk, dict) else {}
    ofi = flow.get("ofi")
    imbalance = flow.get("order_book_imbalance")
    opposing_depth_change = flow.get(
        "ask_depth_change_fraction" if direction > 0 else "bid_depth_change_fraction"
    )
    absorption = flow.get(
        "sell_pressure_absorption_proxy" if direction > 0 else "buy_pressure_absorption_proxy"
    )
    aligned_ofi = direction * float(ofi) if _number(ofi) else None
    aligned_book = direction * float(imbalance) if _number(imbalance) else None
    return {
        "status": "available" if any(_number(x) for x in (ofi, imbalance, opposing_depth_change, absorption, risk.get("spread_fraction"), risk.get("minimum_side_depth_quote"))) else "unavailable",
        "ofi": ofi, "direction_aligned_ofi": aligned_ofi,
        "order_book_imbalance": imbalance, "direction_aligned_book_imbalance": aligned_book,
        "opposing_depth_change_fraction": opposing_depth_change,
        "absorption_proxy": absorption,
        "spread_fraction": risk.get("spread_fraction"),
        "minimum_side_depth_quote": risk.get("minimum_side_depth_quote"),
        "data_quality_gate": risk.get("data_quality_gate"),
        "risk_flags": risk.get("risk_flags", []),
        "directional_confirmation": aligned_ofi > 0 if aligned_ofi is not None else None,
        "thresholds": {"direction_aligned_ofi": "> 0", "direction_aligned_book_imbalance": "> 0",
                       "opposing_depth_change_fraction": "< 0",
                       "method": "directional_sign_confirmation_only_no_published_universal_magnitude_cutoff"},
        "role": "independent_L2_confirmation_when_checksum_valid_OFI_is_available; depth/absorption_are_context",
    }


def _volatility_family(activity: dict, path_metrics: dict) -> dict:
    ratio = activity.get("literature_compression_ratio")
    available = activity.get("literature_compression_available") is True and _number(ratio)
    realized = {
        horizon: item.get("realized_volatility")
        for horizon, item in path_metrics.items()
        if isinstance(item, dict) and _number(item.get("realized_volatility"))
    }
    return {
        "status": "available" if available or realized else "unavailable",
        "compression_available": available,
        "compression_ratio_to_prior_7h_median": ratio,
        "thresholds": {"compression_ratio_to_prior_7h_median": "<= 1.0", "full_strength_ratio": "<= 0.70", "scaled_range": "0.70-1.00",
                       "method": "within_symbol_prior_seven_completed_hour_median"},
        "below_prior_7h_median": (
            activity.get("literature_compression_below_prior_7h_median") is True
            if available else None
        ),
        "realized_volatility_by_horizon": realized,
        "role": "pre-move_compression_and_volatility_context_not_a_directional_vote",
    }


def _price_family(path_metrics: dict, direction: int) -> dict:
    aligned = {}
    for horizon, item in path_metrics.items():
        if not isinstance(item, dict):
            continue
        net = item.get("net_return")
        persistence = item.get("signed_persistence")
        if (_number(net) and _number(persistence)
                and float(net) * direction > 0
                and float(persistence) * direction > 0):
            aligned[horizon] = {
                "net_return": net, "signed_persistence": persistence,
                "path_efficiency": item.get("path_efficiency"),
                "retracement_fraction": item.get("retracement_fraction"),
                "largest_move_share": item.get("largest_move_share"),
            }
    return {
        "status": "available" if path_metrics else "unavailable",
        "aligned_horizons": aligned,
        "directional_confirmation": bool(aligned),
        "thresholds": {"direction_aligned_net_return": "> 0",
                       "direction_aligned_signed_persistence": "> 0",
                       "method": "directional_sign_only_no_published_universal_return_cutoff"},
        "role": "price_response_and_path_persistence; descriptive confirmation not forecast",
    }


def _clamp01(value):
    return max(0.0, min(1.0, float(value)))


def _six_family_score(flow_ok: bool, flow_details: dict, participation_ok: bool,
                      participation_details: dict, liquidity: dict, volatility: dict,
                      price: dict, market: dict, direction: int) -> dict:
    """Evidence-weighted score; this is a ranking index, never a probability."""
    aligned_flow = flow_details.get("selected_aligned_z")
    signed_flow = flow_details.get("directional_notional_imbalance")
    flow_score = (_clamp01(aligned_flow / 3.0)
                  if _number(aligned_flow) and _number(signed_flow) and signed_flow > 0 else None)

    activity_z = [participation_details.get(k) for k in ("volume_z", "trade_count_z", "rush_volume_z")]
    activity_z = [float(x) for x in activity_z if _number(x) and float(x) > 0]
    participation_score = (_clamp01(max(activity_z) / 3.0)
                            if participation_ok and activity_z else None)

    liquidity_parts = []
    for key in ("direction_aligned_ofi", "direction_aligned_book_imbalance"):
        value = liquidity.get(key)
        if _number(value):
            liquidity_parts.append(1.0 if value > 0 else 0.0)
    depth = liquidity.get("opposing_depth_change_fraction")
    if _number(depth):
        liquidity_parts.append(_clamp01(-float(depth) / 0.30))
    liquidity_score = (sum(liquidity_parts) / len(liquidity_parts)
                       if liquidity_parts else None)

    ratio = volatility.get("compression_ratio_to_prior_7h_median")
    volatility_score = (_clamp01((1.0 - float(ratio)) / 0.30)
                        if volatility.get("compression_available") and _number(ratio)
                        else None)

    aligned_paths = price.get("aligned_horizons") or {}
    path_scores = []
    for item in aligned_paths.values():
        net = item.get("net_return")
        persistence = item.get("signed_persistence")
        if _number(net) and _number(persistence):
            path_scores.append(0.5 * _clamp01(direction * float(net) / 0.02)
                               + 0.5 * _clamp01(direction * float(persistence)))
    price_score = max(path_scores) if path_scores else None

    btc = market.get("btc") or {}
    residual = btc.get("relative_strength_residual_1h")
    market_score = (_clamp01(direction * float(residual) / 0.01)
                    if _number(residual) else None)

    # Evidence-tier weights: trade flow and participation lead; price and
    # liquidity corroborate; compression and BTC context are lower-weight modifiers.
    weights = {
        "trade_flow": 0.30, "abnormal_participation": 0.25,
        "order_book_liquidity": 0.15, "volatility_compression": 0.10,
        "price_behavior": 0.15, "btc_derivatives_context": 0.05,
    }
    values = {
        "trade_flow": flow_score, "abnormal_participation": participation_score,
        "order_book_liquidity": liquidity_score, "volatility_compression": volatility_score,
        "price_behavior": price_score, "btc_derivatives_context": market_score,
    }
    available = [(name, value, weights[name]) for name, value in values.items()
                 if value is not None]
    available_weight = sum(weight for _, _, weight in available)
    # Fixed family weights prevent missing observations from silently inflating
    # the score. Coverage is exposed and independently gated.
    total_weight = sum(weights.values())
    score = (100.0 * sum(value * weight for _, value, weight in available) / total_weight
             if total_weight else 0.0)
    coverage = available_weight / total_weight if total_weight else 0.0
    # BTC context can modify ranking but cannot count as a coin-specific confirmation.
    confirmations = [name for name in (
        "trade_flow", "abnormal_participation", "order_book_liquidity",
        "volatility_compression", "price_behavior")
        if values[name] is not None and values[name] >= 0.50]
    # Both primary research gates are mandatory: published abnormal participation
    # AND direction-aligned own-baseline taker flow. The six-family score may rank
    # a candidate only after these two independent gates have passed.
    eligible = (flow_ok and participation_ok
                and score >= 50.0 and coverage >= 0.55 and len(confirmations) >= 2
                and any(name in confirmations for name in ("trade_flow", "price_behavior")))
    return {
        "score": round(score, 2), "eligible": eligible,
        "available_families": [name for name, _, _ in available],
        "evidence_coverage": round(coverage, 4),
        "available_weight": round(available_weight, 4),
        "missing_weight_is_not_renormalized": True,
        "confirming_families": confirmations,
        "family_scores": {name: round(value, 4) if value is not None else None
                          for name, value in values.items()},
        "family_weights": weights,
        "minimum_score": 50.0, "minimum_evidence_coverage": 0.55,
        "minimum_independent_families": 2,
        "mandatory_primary_gates": {
            "abnormal_participation_3sigma": bool(participation_ok),
            "direction_aligned_taker_flow_3_robust_sigma": bool(flow_ok),
        },
        "threshold_class": "analytical_design_proposal_not_paper_reported_probability",
        "threshold_contract": {
            "flow_full_strength_aligned_robust_z": ">= 3.0 with positive signed notional imbalance",
            "participation_full_strength_z": ">= 3.0 with valid 1h coverage",
            "opposing_depth_withdrawal_full_strength": ">= 30% within the measured short window",
            "compression_full_strength_ratio": "<= 0.70; 0.70-1.00 scales continuously",
            "price_full_strength_directional_return": ">= 2% with aligned persistence",
            "btc_relative_strength_full_strength": ">= 1% direction-aligned residual; contextual modifier only",
            "qualification": "fixed-weight score >= 50/100, >=55% family-weight coverage, and at least two independent coin-specific confirmations; BTC cannot count",
        },
    }


def _market_family(btc_context: dict, derivatives: dict, direction: int) -> dict:
    btc = btc_context if isinstance(btc_context, dict) else {}
    deriv = derivatives if isinstance(derivatives, dict) else {}
    oi = deriv.get("open_interest_change_fraction")
    liq_buy = deriv.get("liquidation_buy_notional")
    liq_sell = deriv.get("liquidation_sell_notional")
    liq_total = (float(liq_buy or 0) + float(liq_sell or 0)
                 if _number(liq_buy) or _number(liq_sell) else None)
    aligned_liquidation = None
    if liq_total and liq_total > 0:
        aligned_liquidation = (float(liq_buy or 0) if direction > 0 else float(liq_sell or 0)) / liq_total
    return {
        "status": "available" if btc.get("available") or any(
            _number(deriv.get(k)) for k in (
                "open_interest_change_5m", "open_interest_change_15m",
                "open_interest_change_1h", "funding_rate")
        ) else "unavailable",
        "btc": {
            "available": btc.get("available", False),
            "trend": btc.get("btc_trend"),
            "return_15m": btc.get("btc_return_15m"),
            "return_1h": btc.get("btc_return_1h"),
            "return_4h": btc.get("btc_return_4h"),
            "return_12h": btc.get("btc_return_12h"),
            "beta_12h": btc.get("btc_beta_12h"),
            "correlation_12h": btc.get("btc_correlation_12h"),
            "relative_strength_residual_1h": btc.get("relative_strength_residual_1h"),
            "taker_notional_imbalance": btc.get("btc_taker_notional_imbalance"),
        },
        "derivatives": {
            "open_interest_change_5m": deriv.get("open_interest_change_5m"),
            "open_interest_change_15m": deriv.get("open_interest_change_15m"),
            "open_interest_change_1h": deriv.get("open_interest_change_1h"),
            "funding_rate": deriv.get("funding_rate"),
            "funding_rate_change": deriv.get("funding_rate_change"),
            "liquidation_buy_notional": liq_buy,
            "liquidation_sell_notional": liq_sell,
            "direction_aligned_liquidation_share": aligned_liquidation,
        },
        "market_cap": {"status": "unavailable", "reason": "not supplied by the Kraken Futures live feed"},
        "social_buzz": {"status": "unavailable", "reason": "no social-data source is connected to this scanner"},
        "thresholds": {"btc": "context_only_no_universal_directional_cutoff",
                       "open_interest": "context_only_no_directional_cutoff",
                       "funding": "context_only_no_directional_cutoff"},
        "role": "BTC_transmission_and_derivatives_context; OI/funding_are_not_directional_votes",
    }


class ResearchPatternDetector:
    """Expose all six research families for Pump and Dump on every live scan."""

    def evaluate(self, activity: dict | None, flow: dict | None,
                 path_metrics: dict | None = None, derivatives: dict | None = None,
                 btc_context: dict | None = None, risk_context: dict | None = None,
                 abrupt_spike_flag: bool | None = None) -> dict:
        activity = activity if isinstance(activity, dict) else {}
        flow = flow if isinstance(flow, dict) else {}
        path_metrics = path_metrics if isinstance(path_metrics, dict) else {}
        derivatives = derivatives if isinstance(derivatives, dict) else {}
        btc_context = btc_context if isinstance(btc_context, dict) else {}
        risk_context = risk_context if isinstance(risk_context, dict) else {}
        participation_ok, participation_evidence, participation_details = _participation(activity)
        result = {}
        for direction, label in ((1, "pump"), (-1, "dump")):
            flow_ok, flow_details = _directional_flow(flow, direction)
            liquidity = _liquidity_family(flow, direction, risk_context)
            volatility = _volatility_family(activity, path_metrics)
            price = _price_family(path_metrics, direction)
            market = _market_family(btc_context, derivatives, direction)
            absorption_key = "sell_pressure_absorption_proxy" if direction > 0 else "buy_pressure_absorption_proxy"
            absorption = flow.get(absorption_key)
            compression_preceded = volatility["below_prior_7h_median"] is True
            missing = []
            if not participation_ok:
                missing.append("published_1h_participation_anomaly_not_met_or_unavailable")
            if not flow_ok:
                missing.append("directional_taker_flow_3sigma_not_met_or_unavailable")
            stage = (
                "compression_then_participation_flow_and_price_response"
                if participation_ok and flow_ok and compression_preceded and price["directional_confirmation"]
                else "compression_then_participation_and_directional_flow"
                if participation_ok and flow_ok and compression_preceded
                else "participation_flow_and_price_response"
                if participation_ok and flow_ok and price["directional_confirmation"]
                else "abnormal_participation_and_directional_flow"
                if participation_ok and flow_ok
                else "monitoring_incomplete_research_pattern"
            )
            families = {
                "1_trade_flow": {
                    "status": "confirmed" if flow_ok else "not_confirmed",
                    "passed": flow_ok, **flow_details,
                },
                "2_abnormal_participation": {
                    "status": "confirmed" if participation_ok else "not_confirmed",
                    "passed": participation_ok, "evidence": participation_evidence,
                    **participation_details,
                },
                "3_order_book_liquidity": liquidity,
                "4_volatility_compression": volatility,
                "5_price_behavior": price,
                "6_btc_and_derivatives_context": market,
            }
            l2_vote = liquidity.get("directional_confirmation") is True
            price_vote = price.get("directional_confirmation") is True
            confirmations = int(flow_ok) + int(participation_ok) + int(l2_vote) + int(price_vote)
            decision = _six_family_score(
                flow_ok, flow_details, participation_ok, participation_details,
                liquidity, volatility, price, market, direction
            )
            # This scanner targets gradual continuation, not a one-bar jump.
            # Missing path data is neutral for early discovery; a measured abrupt
            # 3h path is an explicit exclusion.
            decision["abrupt_move_veto"] = abrupt_spike_flag is True
            if abrupt_spike_flag is True:
                decision["eligible"] = False
            if decision["eligible"]:
                stage = "six_family_evidence_qualified"
                missing = []
            else:
                if abrupt_spike_flag is True:
                    missing.append("abrupt_one_bar_move_excluded_from_gradual_scanner")
                missing.append("six_family_score_or_independent_confirmation_requirement_not_met")
            result[label] = {
                "pattern_stage": stage,
                "eligible": decision["eligible"],
                "direction": label,
                "independent_confirmations": confirmations,
                "required_core_families": ["1_trade_flow", "2_abnormal_participation"],
                "decision_score": decision,
                "families": families,
                # Stable compatibility aliases consumed by the existing ranker.
                "participation": {
                    "passed": participation_ok, "evidence": participation_evidence,
                    **participation_details,
                },
                "directional_flow": {"passed": flow_ok, **flow_details},
                "quiet_compression": {
                    "available": volatility["compression_available"],
                    "below_prior_7h_median": volatility["below_prior_7h_median"],
                    "ratio_to_prior_7h_median": volatility["compression_ratio_to_prior_7h_median"],
                    "role": "contextual_pattern_not_mandatory_gate",
                },
                "absorption": {
                    "proxy": absorption_key, "value": absorption,
                    "observed": _number(absorption) and absorption > 0,
                    "role": "L2/trade-price contextual proxy; not proof of hidden orders",
                },
                "price_confirmation": price,
                "derivatives_context": market["derivatives"],
                "rejection_reasons": missing,
                "score_type": "six_family_weighted_evidence_index_not_probability",
                "threshold_policy": {
                    "participation": "per_symbol_3sigma_on_completed_30s_chunks_over_1h",
                    "directional_flow": "mandatory direction-aligned own-baseline robust-Z >= 3.0 with positive signed notional imbalance",
                    "order_book": "directional sign plus opposing-depth withdrawal scaled to 30%; analytical threshold",
                    "compression": "per_symbol_ratio; <=0.70 is full-strength compression evidence, 0.70-1.00 scales continuously",
                    "price": "directional return scaled to 2% and directional persistence; analytical threshold",
                    "btc_derivatives": "context_only_no_hard_gate",
                },
            }
        result["family_order"] = [
            "1_trade_flow", "2_abnormal_participation", "3_order_book_liquidity",
            "4_volatility_compression", "5_price_behavior", "6_btc_and_derivatives_context",
        ]
        result["method"] = "six_family_weighted_evidence_index; paper_reported_3sigma_is_full_strength_reference; additional thresholds are explicit analytical design proposals; score_is_not_probability; thresholds_not_reported_paper_threshold"
        return result
