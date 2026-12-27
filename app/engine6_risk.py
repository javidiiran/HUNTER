"""Engine 6: market-wide continuation ranking with transparent, non-probabilistic evidence."""
from math import log2, tanh
from app.models import EngineResult, ScanEvent
from app.research_detector import ResearchPatternDetector


class RiskClassificationEngine:
    def __init__(self, max_spread_fraction=0.01, min_depth_quote=10000,
                 low_volume_percentile=0.10, min_candidate_score=42.0):
        self.max_spread_fraction = float(max_spread_fraction)
        self.min_depth_quote = float(min_depth_quote)
        self.low_volume_percentile = float(low_volume_percentile)
        self.min_candidate_score = float(min_candidate_score)

    def evaluate(self, snapshot):
        spread = None
        if snapshot.bid and snapshot.ask and snapshot.bid > 0 and snapshot.ask >= snapshot.bid:
            spread = (snapshot.ask - snapshot.bid) / ((snapshot.ask + snapshot.bid) / 2)
        depth = min(snapshot.bid_depth, snapshot.ask_depth) if snapshot.bid_depth is not None and snapshot.ask_depth is not None else None
        q = snapshot.source_status or {}
        flags = []
        if not isinstance(snapshot.price, (int, float)) or snapshot.price <= 0:
            flags.append("price_missing_or_invalid")
        if spread is None: flags.append("spread_missing")
        elif spread > self.max_spread_fraction: flags.append("spread_too_wide")
        if depth is None: flags.append("l2_depth_missing")
        elif depth < self.min_depth_quote: flags.append("thin_l2_depth")
        trade_subscription_ready=(q.get("trade_subscription")=="subscribed"
            or ("trade_subscription" not in q and q.get("trades")=="ok"))
        if not trade_subscription_ready:
            flags.append("trade_stream_not_ready")
        elif q.get("trades") in ("stale", "subscribed_no_recent_trade"):
            # A quiet market is not a broken socket; it simply has no fresh trade event.
            flags.append("no_recent_trade_event")
        if q.get("orderbook") != "stream_ok_checksum_valid": flags.append("l2_book_not_checksum_valid")
        if q.get("stream_status") != "connected": flags.append("stream_not_connected")
        percentile = q.get("quote_volume_percentile")
        low_volume = percentile is not None and percentile <= self.low_volume_percentile
        if low_volume: flags.append("low_universe_quote_volume")
        score = min(100, 30 * (spread is None or spread > self.max_spread_fraction)
                    + 25 * (depth is None or depth < self.min_depth_quote)
                    + 25 * (not trade_subscription_ready)
                    + 20 * (q.get("stream_status") != "connected")
                    + 10 * low_volume)
        hard_blocks = {"price_missing_or_invalid", "spread_too_wide", "thin_l2_depth",
                       "trade_stream_not_ready", "stream_not_connected"}
        # A subscribed but currently quiet market is not a broken feed, but its
        # trade-flow evidence is incomplete and must be shown as degraded, not usable.
        quality_flags = flags
        gate = "blocked" if any(flag in hard_blocks for flag in flags) else "degraded" if quality_flags else "usable"
        return EngineResult("risk", snapshot.symbol, snapshot.timestamp_ms,
            "blocked" if gate == "blocked" else "partial" if flags else "ready",
            {"spread_fraction": spread, "minimum_side_depth_quote": depth,
             "quote_volume_24h": snapshot.quote_volume, "quote_volume_percentile": percentile,
             "descriptive_risk_index": int(score), "risk_flags": flags,
             "data_quality_gate": gate, "classification": "pending_evidence",
             "btc_context": q.get("btc_context", {})},
            ["Risk thresholds are initial heuristics; the index is not a probability."])

    @staticmethod
    def _clamp(value, low=0.0, high=1.0):
        return max(low, min(high, float(value)))

    @classmethod
    def _activity_family(cls, values, btc_context=None):
        # All volume/trade-count/rush measures are one correlated participation family.
        ratios = [values.get(k) for k in (
            "relative_volume", "relative_trade_count", "acceleration_ratio",
            "relative_volume_30s", "relative_trade_count_30s",
            "relative_volume_30s_7h", "relative_trade_count_30s_7h")]
        ratios = [float(x) for x in ratios if isinstance(x, (int, float)) and x > 0]
        ratio_score = None
        if ratios:
            strength = sorted(ratios)[len(ratios) // 2]
            ratio_score = tanh(max(0.0, log2(max(1.0, strength))) / 3.0)
        robust_z = [values.get(k) for k in (
            "volume_robust_z_30s", "trade_count_robust_z_30s",
            "volume_robust_z_30s_7h", "trade_count_robust_z_30s_7h")]
        robust_z = [float(x) for x in robust_z if isinstance(x, (int, float))]
        z_score = tanh(max(0.0, max(robust_z)) / 10.0) if robust_z else None
        rush_share = values.get("rush_trade_share_1m")
        rush_notional_share = values.get("rush_trade_notional_share_1m")
        rush_components = []
        if isinstance(rush_share, (int, float)):
            rush_components.append(cls._clamp(float(rush_share) / 0.30))
        if isinstance(rush_notional_share, (int, float)):
            rush_components.append(cls._clamp(float(rush_notional_share) / 0.50))
        rush_score = max(rush_components) if rush_components else None
        components = [x for x in (ratio_score, z_score, rush_score) if x is not None]
        if not components:
            return None
        # Median of sub-signals avoids counting multiple correlated volume measures as votes.
        own_score = sorted(components)[len(components) // 2]
        btc_volume = (btc_context or {}).get("btc_relative_volume_1m")
        own_volume = values.get("relative_volume")
        if isinstance(btc_volume, (int, float)) and btc_volume > 1 and isinstance(own_volume, (int, float)):
            # Discount market-wide participation shared with BTC; retain coin-specific excess.
            relative = float(own_volume) / float(btc_volume)
            relative_score = tanh(max(0.0, log2(max(1.0, relative))) / 3.0)
            return 0.80 * own_score + 0.20 * relative_score
        return own_score

    @classmethod
    def _extreme_participation(cls, values):
        """Use the published 3-sigma abnormal-volume screen on 30s/1h features.

        No fixed x-times baseline or rush-share percentage is substituted when
        the research feature is unavailable. Rush-order evidence is accepted
        only when the full rolling-window trade buffer is present.
        """
        volume_z = values.get("literature_1h_volume_z")
        rush_z = values.get("literature_1h_rush_volume_z")
        volume_flag = values.get("literature_1h_volume_3sigma") is True
        rush_flag = (
            values.get("literature_1h_rush_trade_coverage") is True
            and values.get("literature_1h_rush_volume_3sigma") is True
        )
        extreme = bool(volume_flag or rush_flag)
        return extreme, {
            "method": "Fantazzini_Xiao_2023_30s_chunks_1h_moving_window_3sigma_volume_screen",
            "threshold_sigma": 3.0,
            "volume_z_1h": volume_z,
            "rush_volume_z_1h": rush_z,
            "trade_count_z_1h": values.get("literature_1h_trades_z"),
            "volume_3sigma": volume_flag,
            "rush_volume_3sigma": rush_flag,
            "rush_trade_coverage": values.get("literature_1h_rush_trade_coverage", False),
            "legacy_relative_activity": values.get("relative_volume"),
            "legacy_robust_z": values.get("volume_robust_z"),
        }

    @classmethod
    def _flow_family(cls, values, direction):
        # Directional flow weights reflect the archived study: CVD 30%,
        # buy/sell notional ratio 25%, taker notional imbalance 25%,
        # checksum-valid OFI 15%, liquidation flow 5%.
        components = []
        buy_qty, sell_qty = values.get("aggressive_buy_qty"), values.get("aggressive_sell_qty")
        if all(isinstance(x, (int, float)) and x >= 0 for x in (buy_qty, sell_qty)):
            total_qty = float(buy_qty) + float(sell_qty)
            if total_qty > 0:
                cvd_aligned = direction * (float(buy_qty) - float(sell_qty)) / total_qty
                components.append((cls._clamp((cvd_aligned + 0.10) / 0.70), 0.30))
        buy_notional, sell_notional = values.get("buy_notional"), values.get("sell_notional")
        if all(isinstance(x, (int, float)) and x >= 0 for x in (buy_notional, sell_notional)):
            aligned_buy = float(buy_notional) if direction > 0 else float(sell_notional)
            aligned_sell = float(sell_notional) if direction > 0 else float(buy_notional)
            if aligned_buy + aligned_sell > 0:
                ratio = aligned_buy / max(aligned_sell, 1e-12)
                ratio_score = cls._clamp((log2(max(ratio, 1e-12)) + 0.25) / 1.75)
                components.append((ratio_score, 0.25))
        imbalance = values.get("notional_imbalance")
        if isinstance(imbalance, (int, float)):
            aligned = float(imbalance) * direction
            components.append((cls._clamp((aligned + 0.10) / 0.70), 0.25))
        ofi = values.get("ofi")
        if isinstance(ofi, (int, float)):
            components.append((1.0 if float(ofi) * direction > 0 else 0.0, 0.15))
        liq_buy, liq_sell = values.get("liquidation_buy_notional"), values.get("liquidation_sell_notional")
        if all(isinstance(x, (int, float)) and x >= 0 for x in (liq_buy, liq_sell)):
            liq_total = float(liq_buy) + float(liq_sell)
            traded_total = (float(buy_notional) + float(sell_notional)
                            if isinstance(buy_notional, (int, float))
                            and isinstance(sell_notional, (int, float)) else 0.0)
            if liq_total > 0 and traded_total > 0 and liq_total / traded_total >= 0.05:
                aligned_liq = float(liq_buy) if direction > 0 else float(liq_sell)
                liq_score = cls._clamp((aligned_liq / liq_total + 0.10) / 0.70)
                components.append((liq_score, 0.05))
        if not components:
            return None
        return sum(score * weight for score, weight in components) / sum(
            weight for _, weight in components
        )

    @classmethod
    def _directional_flow_confirmations(cls, values, direction):
        """Count independent families, not correlated fields from the same trade stream."""
        trade_votes = []
        buy_qty, sell_qty = values.get("aggressive_buy_qty"), values.get("aggressive_sell_qty")
        if all(isinstance(x, (int, float)) and x >= 0 for x in (buy_qty, sell_qty)):
            total = float(buy_qty) + float(sell_qty)
            if total > 0:
                aligned_cvd = direction * (float(buy_qty) - float(sell_qty)) / total
                trade_votes.append(aligned_cvd >= 0.20)
        buy_notional, sell_notional = values.get("buy_notional"), values.get("sell_notional")
        if all(isinstance(x, (int, float)) and x >= 0 for x in (buy_notional, sell_notional)):
            aligned_buy = float(buy_notional) if direction > 0 else float(sell_notional)
            aligned_sell = float(sell_notional) if direction > 0 else float(buy_notional)
            total = aligned_buy + aligned_sell
            if total > 0:
                trade_votes.append(aligned_buy / total >= 0.60)
        imbalance = values.get("notional_imbalance")
        if isinstance(imbalance, (int, float)):
            trade_votes.append(float(imbalance) * direction >= 0.20)

        confirmations = {}
        if trade_votes:
            # CVD, buy/sell notional and notional imbalance are all derived from
            # the same taker-trade stream. They form one majority-vote family.
            confirmations["taker_trade_flow"] = (
                sum(trade_votes) > len(trade_votes) / 2
            )

        # OFI is a separate L2 family and is emitted only after checksum-valid
        # incremental book updates. It is optional because historical coverage is sparse.
        ofi = values.get("ofi")
        if isinstance(ofi, (int, float)):
            confirmations["checksum_valid_ofi"] = float(ofi) * direction > 0
        return sum(confirmations.values()), confirmations

    @classmethod
    def _liquidity_family(cls, values, direction):
        """Independent L2 liquidity context; missing book history stays unavailable."""
        components = []
        imbalance = values.get("order_book_imbalance")
        if isinstance(imbalance, (int, float)):
            components.append((cls._clamp(0.5 + 0.5 * float(direction) * float(imbalance)), 0.40))

        # A declining opposing-side depth is a liquidity-pull proxy, not spoof detection.
        pull = values.get("ask_depth_change_fraction" if direction > 0 else "bid_depth_change_fraction")
        if isinstance(pull, (int, float)):
            components.append((cls._clamp((-float(pull) + 0.05) / 0.25), 0.30))

        absorption = values.get(
            "sell_pressure_absorption_proxy" if direction > 0 else "buy_pressure_absorption_proxy"
        )
        if isinstance(absorption, (int, float)):
            components.append((cls._clamp(float(absorption)), 0.30))

        if not components:
            return None
        return sum(score * weight for score, weight in components) / sum(
            weight for _, weight in components
        )

    @classmethod
    def _toxicity_context(cls, values):
        # VPIN is direction-neutral jump/toxicity context, never a long/short vote.
        z = values.get("vpin_robust_z")
        if not isinstance(z, (int, float)):
            return None
        return tanh(max(0.0, float(z)) / 4.0)

    @classmethod
    def _btc_family(cls, context, direction):
        """Direction-relative BTC transmission score; neutral when dependency is unknown."""
        if not isinstance(context, dict) or not context.get("available"):
            return None, {"status": "unavailable"}
        beta = context.get("btc_beta_12h")
        corr = context.get("btc_correlation_12h")
        btc_return = context.get("btc_return_1h")
        trend_score = context.get("btc_trend_score")
        if isinstance(beta, (int, float)) and isinstance(corr, (int, float)) and isinstance(btc_return, (int, float)):
            expected = float(beta) * float(btc_return)
            directional = float(direction) * expected
            # Published NARDL evidence finds short-run BTC downside shocks can
            # transmit more strongly to altcoins than equal-sized upside shocks.
            downside_multiplier = 1.25 if expected < 0 else 1.0
            raw = cls._clamp(0.5 + directional * downside_multiplier / 0.03, 0.0, 1.0)
            dependency = cls._clamp(abs(float(corr)))
            score = 0.5 + (raw - 0.5) * dependency
            basis = "rolling_beta_correlation_and_btc_1h_return"
        elif isinstance(trend_score, (int, float)):
            score = cls._clamp(0.5 + 0.35 * float(direction) * float(trend_score))
            dependency = 0.35
            expected = None
            basis = "btc_multi_horizon_trend_fallback"
        else:
            return None, {"status": "insufficient_btc_history"}
        residual = context.get("relative_strength_residual_1h")
        relative_strength = (
            cls._clamp(0.5 + float(direction) * float(residual) / 0.04)
            if isinstance(residual, (int, float)) else None
        )
        # Blend relative strength only as a secondary coin-specific adjustment.
        components = [(score, 0.70)]
        if relative_strength is not None:
            components.append((relative_strength, 0.15))
        btc_flow = context.get("btc_taker_notional_imbalance")
        if isinstance(btc_flow, (int, float)):
            flow_score = cls._clamp(0.5 + float(direction) * float(btc_flow) / 1.5)
            components.append((flow_score, 0.15))
        score = sum(value * weight for value, weight in components) / sum(weight for _, weight in components)
        return score, {
            "status": "available", "score": round(score, 4),
            "btc_trend": context.get("btc_trend"),
            "btc_return_15m": context.get("btc_return_15m"),
            "btc_return_1h": btc_return, "btc_return_4h": context.get("btc_return_4h"),
            "btc_return_12h": context.get("btc_return_12h"),
            "btc_beta_12h": beta, "btc_correlation_12h": corr,
            "btc_expected_asset_component_1h": expected,
            "btc_downside_asymmetry_multiplier": downside_multiplier if isinstance(beta, (int, float)) and isinstance(corr, (int, float)) and isinstance(btc_return, (int, float)) else None,
            "relative_strength_residual_1h": residual,
            "btc_taker_notional_imbalance": context.get("btc_taker_notional_imbalance"),
            "btc_relative_volume_1m": context.get("btc_relative_volume_1m"),
            "dependency_strength": round(dependency, 4), "basis": basis,
            "hard_veto": False,
        }

    @classmethod
    def _derivatives_family(cls, values, direction):
        # Multi-window OI changes are correlated: combine as one family by median.
        changes = [values.get(k) for k in (
            "open_interest_change_5m", "open_interest_change_15m",
            "open_interest_change_1h", "open_interest_change_fraction")]
        changes = [abs(float(x)) for x in changes if isinstance(x, (int, float))]
        if not changes:
            return None
        magnitude = sorted(changes)[len(changes) // 2]
        # OI expansion/contraction measures positioning activity, not direction.
        # Direction must come from signed taker flow and/or liquidation side.
        return cls._clamp(magnitude / 0.06)

    @classmethod
    def _path_family(cls, metrics, direction):
        if not metrics:
            return None
        candidates = []
        for horizon, path in metrics.items():
            if not isinstance(path, dict):
                continue
            net = path.get("net_return")
            persistence = path.get("signed_persistence")
            efficiency = path.get("path_efficiency")
            if not all(isinstance(x, (int, float)) for x in (net, persistence, efficiency)):
                continue
            aligned_return = float(net) * direction
            path_direction = path.get("direction")
            aligned_persistence = float(persistence) * direction
            if aligned_return <= 0 or aligned_persistence <= 0:
                continue
            if path_direction is not None and int(path_direction) != direction:
                continue
            # Engine 5 stores signed persistence: positive for up, negative for down.
            # Magnitude saturates at 10%; this is not a hard +5% exclusion.
            magnitude = cls._clamp(aligned_return / 0.10)
            persistence_score = cls._clamp(aligned_persistence)
            efficiency_score = cls._clamp(efficiency)
            score = 0.45 * magnitude + 0.35 * persistence_score + 0.20 * efficiency_score
            retrace = path.get("retracement_fraction")
            if isinstance(retrace, (int, float)):
                # Penalize deterioration, but do not reject a healthy pullback automatically.
                score *= 1.0 - 0.55 * cls._clamp((float(retrace) - 0.02) / 0.18)
            candidates.append((score, horizon, path))
        return max(candidates, key=lambda x: x[0]) if candidates else None

    @staticmethod
    def _market_regime_allows(context, direction):
        """BTC regime is retained as context; no unvalidated directional hard veto."""
        if not isinstance(context, dict) or not context.get("available"):
            return True, "market_regime_unavailable_context_only"
        return True, "btc_regime_context_only_until_kraken_walk_forward_calibration"

    @classmethod
    def _correction_recovery_path(cls, metrics, direction):
        """Find a strong prior directional leg, deep retracement, and directional recovery."""
        matches = []
        for horizon, path in (metrics or {}).items():
            if not isinstance(path, dict):
                continue
            net = path.get("net_return")
            retrace = path.get("retracement_fraction")
            persistence = path.get("signed_persistence")
            efficiency = path.get("path_efficiency")
            if not all(isinstance(x, (int, float)) for x in (net, retrace, persistence, efficiency)):
                continue
            # Price must still retain a meaningful part of the prior impulse and
            # the latest path must already be recovering in that same direction.
            if (float(net) * direction >= 0.03 and float(retrace) >= 0.08
                    and float(persistence) * direction > 0
                    and float(efficiency) >= 0.20):
                score = (0.40 * cls._clamp(float(net) * direction / 0.12)
                         + 0.35 * cls._clamp(float(persistence) * direction)
                         + 0.25 * cls._clamp(float(efficiency)))
                matches.append((score, horizon, path))
        return max(matches, key=lambda x: x[0]) if matches else None

    def _continuation_candidate(self, event):
        evidence = event.evidence
        mv = (evidence.get("gradual_move") or {}).get("values", {})
        av = (evidence.get("activity") or {}).get("values", {})
        fv = (evidence.get("order_flow") or {}).get("values", {})
        dv = (evidence.get("derivatives") or {}).get("values", {})
        rv = (evidence.get("risk") or {}).get("values", {})
        btc_context = rv.get("btc_context", {})
        if rv.get("data_quality_gate") == "blocked":
            evidence["candidate_rejection_diagnostics"] = [{
                "reason": "data_quality_blocked", "risk_flags": rv.get("risk_flags", [])
            }]
            return None
        options = []
        rejection_diagnostics = []
        research_entry_gate_directions = []
        research_patterns = ResearchPatternDetector().evaluate(
            av, fv, mv.get("path_metrics", {}), dv, btc_context, rv,
            abrupt_spike_flag=mv.get("abrupt_spike_flag"),
        )
        evidence["research_family_assessment"] = research_patterns
        for direction, label in ((1, "up"), (-1, "down")):
            market_allowed, market_reason = self._market_regime_allows(btc_context, direction)
            if not market_allowed:
                rejection_diagnostics.append({"direction": label, "reason": market_reason,
                    "btc_trend": btc_context.get("btc_trend"),
                    "btc_trend_score": btc_context.get("btc_trend_score")})
                continue
            flow_score = self._flow_family(fv, direction)
            activity_score = self._activity_family(av, btc_context)
            oi_score = self._derivatives_family(dv, direction)
            btc_score, btc_details = self._btc_family(btc_context, direction)
            liquidity_score = self._liquidity_family(fv, direction)
            path_result = self._path_family(mv.get("path_metrics", {}), direction)
            path_score, horizon, path = path_result if path_result is not None else (None, None, {})
            families = {"price_path": path_score, "activity": activity_score,
                        "order_flow": flow_score, "liquidity": liquidity_score,
                        "derivatives": oi_score,
                        "toxicity_context": self._toxicity_context(fv),
                        "bitcoin_market_context": btc_score}
            available = {k: v for k, v in families.items() if v is not None}
            # BTC regime and VPIN are contextual modifiers, not independent
            # coin-specific confirmations. They must never manufacture eligibility.
            confirmations = sum(1 for k in ("activity", "order_flow", "liquidity", "derivatives")
                                if available.get(k) is not None and available[k] >= 0.35)
            # Permit a developing move without an arbitrary fixed +5% cutoff.
            # Reject only a material counter-move; exhaustion is handled by the score penalty.
            directional_returns = [
                float(item.get("net_return")) * direction
                for item in (mv.get("path_metrics") or {}).values()
                if isinstance(item, dict) and isinstance(item.get("net_return"), (int, float))
            ]
            # Early-warning trigger must not wait for a completed price path:
            # absent path history is reported as unavailable and treated as zero expansion,
            # while directional participation and taker-flow thresholds remain mandatory.
            initial_move = max(directional_returns) if directional_returns else 0.0
            worst_counter_move = min(directional_returns) if directional_returns else 0.0
            recovery_result = self._correction_recovery_path(mv.get("path_metrics", {}), direction)
            recovery_score, recovery_horizon, recovery_path = (
                recovery_result if recovery_result is not None else (None, None, {}))
            # No arbitrary counter-move percentage is used: the latest path
            # must be non-negative in the candidate direction, or no candidate is formed.
            within_entry_window = initial_move >= 0.0
            extreme_participation, anomaly_details = self._extreme_participation(av)
            if not within_entry_window:
                rejection_diagnostics.append({"direction": label, "reason": "price_path_outside_entry_window",
                    "initial_move_pct": round(initial_move * 100.0, 3),
                    "worst_counter_move_pct": round(worst_counter_move * 100.0, 3)})
                continue
            # The historical capability profile is attached after a preliminary pass.
            # Missing/short history is not treated as zero; it blocks final selection.
            capability_profile = rv.get("move_capability_profile")
            capability_score = None
            if capability_profile is not None and capability_profile.get("status") == "available":
                directional_profile = (capability_profile.get("directions") or {}).get(label)
                capability_score = directional_profile.get("capacity_score") if isinstance(directional_profile, dict) else None
                if not isinstance(capability_score, (int, float)):
                    capability_score = None
            # Historical move capacity is descriptive context only; it never delays or vetoes
            # a threshold-crossing early-warning alert.\n            # Eligibility is now controlled by explicit research-derived rules:
            # (1) published one-sided 3-sigma abnormal participation and
            # (2) direction-aligned taker-flow deviation of at least 3 robust sigmas.
            # CVD and buy/sell ratio are one correlated family, never two votes.
            pattern = research_patterns["pump" if direction > 0 else "dump"]
            if not pattern["eligible"]:
                rejection_diagnostics.append({
                    "direction": label,
                    "reason": "research_pattern_gate_failed",
                    "research_pattern": pattern,
                })
                continue
            # This direction has now passed both the entry-window check and the
            # research-family gates. The final cross-market ranker must use this
            # exact allow-list rather than rebuilding eligibility from the pattern
            # score alone.
            research_entry_gate_directions.append(label)
            flow_confirmation_count, flow_confirmation_details = (
                self._directional_flow_confirmations(fv, direction)
            )
            confirmations = pattern["independent_confirmations"]
            # No hand-weighted composite or arbitrary score cutoff controls eligibility.
            # Rank qualified candidates by the strongest standardized anomaly; both
            # independent research families have already passed their own 3-sigma gates.
            decision_score = pattern.get("decision_score") or {}
            final_score = float(decision_score.get("score", 0.0))
            retrace = path.get("retracement_fraction")
            flow = fv.get("notional_imbalance")
            opposing_flow = isinstance(flow, (int, float)) and float(flow) * direction < 0
            exhaustion = 0.0
            if isinstance(retrace, (int, float)):
                exhaustion = max(0.0, float(retrace))
            # The ranking key remains descriptive; it is not a probability.
            options.append({
                "eligible": True, "direction": label, "ranking_score": round(final_score, 2),
                "candidate_stage": ("correction_recovery_continuation" if recovery_result is not None
                    else "pre_move_pressure" if initial_move <= 0.02 else "developing_move"),
                "correction_recovery_priority": recovery_result is not None,
                "correction_recovery_score": round(recovery_score, 4) if recovery_score is not None else None,
                "correction_recovery_horizon": recovery_horizon,
                "correction_recovery_path": recovery_path if recovery_result is not None else None,
                "market_regime_gate": market_reason,
                "initial_move_pct": round(initial_move * 100.0, 3),
                "entry_window_max_initial_move_pct": None,
                "worst_counter_move_pct": round(worst_counter_move * 100.0, 3),
                "score_type": "six_family_weighted_evidence_index_not_probability",
                "move_capacity_score": round(float(capability_score), 4) if capability_score is not None else None,
                "move_capacity_profile": capability_profile,
                "best_observed_path_horizon": horizon,
                "observed_path_return": path.get("net_return"),
                "path_persistence": path.get("signed_persistence"),
                "path_efficiency": path.get("path_efficiency"),
                "retracement_fraction": retrace,
                "exhaustion_penalty_fraction": round(exhaustion, 3),
                "independent_confirmation_families": confirmations,
                "evidence_family_scores": {
                    "price_path": path_score, "activity": activity_score,
                    "taker_order_flow": flow_score, "l2_liquidity": liquidity_score,
                    "derivatives": oi_score, "toxicity_context": self._toxicity_context(fv),
                    "bitcoin_market_context": btc_score,
                },
                "liquidity_context": {
                    "order_book_imbalance": fv.get("order_book_imbalance"),
                    "bid_depth_change_fraction": fv.get("bid_depth_change_fraction"),
                    "ask_depth_change_fraction": fv.get("ask_depth_change_fraction"),
                    "sell_pressure_absorption_proxy": fv.get("sell_pressure_absorption_proxy"),
                    "buy_pressure_absorption_proxy": fv.get("buy_pressure_absorption_proxy"),
                },
                "extreme_participation_gate": anomaly_details,
                "research_pattern_gate": pattern,
                "research_families": pattern["families"],
                "research_family_order": research_patterns["family_order"],
                "pre_main_move_only": initial_move <= 0.05,
                "price_path_available": bool(directional_returns),
                "alert_trigger": "per_symbol_research_threshold_crossing",
                "move_already_started": initial_move > 0.0,
                "directional_confirmation_policy": "six_family_weighted_evidence_score; minimum_two_independent_coin_specific_families; BTC_is_context_only_and_cannot_create_eligibility",
                "family_scores": decision_score.get("family_scores", {}),
                "indicator_readings": {
                    "relative_volume": av.get("relative_volume"),
                    "relative_trade_count": av.get("relative_trade_count"),
                    "taker_notional_imbalance": fv.get("notional_imbalance"),
                    "cvd_delta": fv.get("cvd_delta"),
                    "buy_notional": fv.get("buy_notional"),
                    "sell_notional": fv.get("sell_notional"),
                    "vpin_robust_z": fv.get("vpin_robust_z"),
                    "open_interest_change": dv.get("open_interest_change_fraction"),
                },
                "missing_families": [k for k, v in families.items() if v is None],
                "bitcoin_context": btc_details,
                "vpin_robust_z": fv.get("vpin_robust_z"),
                "vpin_change_5scans": fv.get("vpin_change_5scans"),
                "reasons": ["extreme participation anomaly versus the instrument's own baseline",
                            "directionally aligned taker flow",
                            "independent confirmation supports the early-entry window",
                            "future continuation is evaluated from the scan decision price"],
            })
        evidence["research_entry_gate_directions"] = research_entry_gate_directions
        evidence["candidate_rejection_diagnostics"] = rejection_diagnostics
        return max(options, key=lambda x: x["ranking_score"]) if options else None

    def classify(self, snapshot, results):
        by = {r.engine: r for r in results}
        av = by.get("activity").values if by.get("activity") else {}
        fv = by.get("order_flow").values if by.get("order_flow") else {}
        dv = by.get("derivatives").values if by.get("derivatives") else {}
        mv = by.get("gradual_move").values if by.get("gradual_move") else {}
        rv = by.get("risk").values if by.get("risk") else {}
        direction = "undetermined"; event = "monitoring"; reasons = []
        if rv.get("data_quality_gate") == "blocked":
            event = "data_or_liquidity_block"; reasons.extend(rv.get("risk_flags", []))
        else:
            net = mv.get("net_return_3h"); flow = fv.get("notional_imbalance")
            activity = av.get("relative_volume"); trade_count = av.get("relative_trade_count")
            micro_volume = av.get("relative_volume_30s"); micro_trades = av.get("relative_trade_count_30s")
            price_direction = "up" if net is not None and net > 0 else "down" if net is not None and net < 0 else "undetermined"
            flow_up = flow is not None and flow > 0.10; flow_down = flow is not None and flow < -0.10
            flow_aligned = (price_direction == "up" and flow_up) or (price_direction == "down" and flow_down)
            flow_opposed = (price_direction == "up" and flow_down) or (price_direction == "down" and flow_up)
            if flow_aligned or flow_opposed: direction = price_direction
            active = any(x is not None and x >= 1.5 for x in (activity, trade_count, micro_volume, micro_trades))
            gradual = mv.get("gradualness_score"); path = mv.get("path_metrics", {}).get("3h", {})
            retracement = path.get("retracement_fraction") if path else None
            oi = dv.get("open_interest_change_fraction")
            if mv.get("abrupt_spike_flag") is True:
                if active and retracement is not None and retracement >= 0.02:
                    event = "suspected_pump_dump"; reasons.extend(["abrupt_price_expansion", "participation_anomaly", "material_retracement"])
                else: event = "suspected_abrupt_move"; reasons.append("single_bar_dominates_recent_path")
            elif flow_opposed and retracement is not None and retracement >= 0.02:
                event = "exhaustion_watch"; reasons.append("price_retracement_with_opposing_taker_flow")
            elif oi is not None and oi <= -0.02 and flow_aligned:
                event = "squeeze_candidate"; reasons.append("open_interest_contraction_with_aligned_price_and_taker_flow")
            elif active and flow_aligned and gradual is not None and gradual >= 0.15:
                event = "sustained_move_candidate"; reasons.extend(["participation_anomaly", "directional_taker_flow", "gradual_price_path"])
                if oi is not None and oi > 0: reasons.append("open_interest_expansion_context")
            elif active: event = "early_anomaly"; reasons.append("activity_anomaly_without_full_directional_confirmation")
            elif flow_aligned: event = "directional_impulse"; reasons.append("price_and_taker_flow_aligned")
            else: event = "monitoring"; reasons.append("insufficient_independent_confirmation")
        ev = {r.engine: {"status": r.status, "values": r.values, "reasons": r.reasons} for r in results}
        result = ScanEvent(snapshot.symbol, snapshot.timestamp_ms, direction, event,
            av.get("activity_score"), fv.get("notional_imbalance"), dv, mv.get("persistence_score"),
            rv.get("descriptive_risk_index"), None, None, reasons, ev)
        candidate = self._continuation_candidate(result)
        result.evidence["continuation_candidate"] = candidate or {"eligible": False, "reason": "insufficient_directional_or_independent_confirmation"}
        # The detector evaluates Pump and Dump independently. Keep both qualified
        # sides: the legacy continuation ranker retained only the strongest side.
        assessment = result.evidence.get("research_family_assessment") or {}
        path_metrics = ((result.evidence.get("gradual_move") or {}).get("values", {}).get("path_metrics") or {})
        research_candidates = []
        entry_gate_directions = set(result.evidence.get("research_entry_gate_directions") or [])
        for label in ("pump", "dump"):
            pattern = assessment.get(label) or {}
            if not pattern.get("eligible") or label not in entry_gate_directions:
                continue
            participation = pattern.get("participation") or {}
            flow = pattern.get("directional_flow") or {}
            decision_score = pattern.get("decision_score") or {}
            score = float(decision_score.get("score", 0.0))
            direction = "up" if label == "pump" else "down"
            sign = 1 if direction == "up" else -1
            moves = [float(path.get("net_return")) * sign for path in path_metrics.values()
                if isinstance(path, dict) and isinstance(path.get("net_return"), (int, float))]
            initial_move = max(moves) if moves else 0.0
            families = pattern.get("families", {})
            research_candidates.append({
                "eligible": True, "symbol": result.symbol, "direction": direction,
                "ranking_score": round(score, 3),
                "candidate_stage": "pre_move_pressure" if initial_move <= 0.02 else "developing_move",
                "initial_move_pct": round(initial_move * 100.0, 3),
                "price_path_available": bool(moves),
                "alert_trigger": "per_symbol_research_threshold_crossing",
                "independent_confirmation_families": pattern.get("independent_confirmations", 2),
                "research_pattern_gate": pattern,
                "threshold_policy": pattern.get("threshold_policy", {}),
                "research_families": families,
                "research_family_order": assessment.get("family_order", []),
                "family_scores": decision_score.get("family_scores", {}),
                "bitcoin_context": (families.get("6_btc_and_derivatives_context") or {}).get("btc", {}),
                "indicator_readings": {
                    "volume_z": participation.get("volume_z"),
                    "trade_count_z": participation.get("trade_count_z"),
                    "rush_volume_z": participation.get("rush_volume_z"),
                    "directional_flow_z": flow.get("selected_aligned_z"),
                    "directional_notional_imbalance": flow.get("directional_notional_imbalance"),
                },
                "score_type": "six_family_weighted_evidence_index_not_probability",
            })
        result.evidence["research_threshold_candidates"] = research_candidates
        return result


    @classmethod
    def _own_baseline_anomaly(cls, values, flow_values=None, direction=1):
        """Direction-specific own-baseline anomaly score; weights follow observed study evidence.

        The archive is descriptive (event-only, no controls), so these are evidence-tier
        weights, not fitted predictive coefficients or calibrated probabilities.
        """
        values = values or {}
        flow_values = flow_values or {}

        ratios = [values.get(k) for k in (
            "relative_volume", "relative_trade_count", "relative_volume_30s",
            "relative_trade_count_30s", "relative_volume_30s_7h",
            "relative_trade_count_30s_7h")]
        ratios = [float(x) for x in ratios if isinstance(x, (int, float)) and x > 0]
        strongest_ratio = max(ratios) if ratios else None
        ratio_score = (cls._clamp(log2(max(1.0, strongest_ratio)) / 3.0)
                       if strongest_ratio is not None else None)

        robust = [values.get(k) for k in (
            "volume_robust_z", "trade_count_robust_z",
            "volume_robust_z_30s", "trade_count_robust_z_30s",
            "volume_robust_z_30s_7h", "trade_count_robust_z_30s_7h")]
        robust = [float(x) for x in robust if isinstance(x, (int, float))]
        strongest_z = max(robust) if robust else None
        z_score = cls._clamp(max(0.0, strongest_z) / 8.0) if strongest_z is not None else None

        rush_parts = []
        rush_count = values.get("rush_trade_share_1m")
        rush_notional = values.get("rush_trade_notional_share_1m")
        if isinstance(rush_count, (int, float)):
            rush_parts.append(cls._clamp(float(rush_count) / 0.30))
        if isinstance(rush_notional, (int, float)):
            rush_parts.append(cls._clamp(float(rush_notional) / 0.50))
        rush_score = max(rush_parts) if rush_parts else None

        # Volume, trade-count and rush measures are correlated participation views:
        # collapse them into one family so they cannot outvote order-flow by repetition.
        activity_parts = [x for x in (ratio_score, z_score, rush_score) if x is not None]
        activity_score = (sorted(activity_parts)[len(activity_parts) // 2]
                          if activity_parts else None)

        recent_size = values.get("median_recent_trade_notional")
        baseline_size = values.get("median_trade_notional")
        large_trade_ratio = None
        if (isinstance(recent_size, (int, float)) and recent_size > 0
                and isinstance(baseline_size, (int, float)) and baseline_size > 0):
            large_trade_ratio = float(recent_size) / float(baseline_size)
        size_score = (cls._clamp(log2(max(1.0, large_trade_ratio)) / 3.0)
                      if large_trade_ratio is not None else None)

        # CVD and buy/sell robust-Z are correlated observations from one taker stream.
        # Use their direction-aligned median as one family, never as separate votes.
        flow_z = [flow_values.get("cvd_imbalance_robust_z"),
                  flow_values.get("buy_sell_ratio_robust_z")]
        aligned_flow_z = [float(x) * int(direction) for x in flow_z
                          if isinstance(x, (int, float))]
        directional_flow_z = (sorted(aligned_flow_z)[len(aligned_flow_z) // 2]
                              if aligned_flow_z else None)
        flow_score = (cls._clamp(max(0.0, directional_flow_z) / 6.0)
                      if directional_flow_z is not None else None)

        vpin_z = flow_values.get("vpin_robust_z")
        vpin_score = (cls._clamp(abs(float(vpin_z)) / 6.0)
                      if isinstance(vpin_z, (int, float)) else None)

        # Evidence tiers come from the 349-event archive:
        # flow confirmation: Pump CVD 52.6% / B-S 50.6%; Dump 67.9% / 64.7%.
        # large-trade increase: Pump 40.2%; Dump 53.4%.
        # RVOL/participation is stage context, not a directional hard condition.
        # VPIN is down-weighted because paired coverage is sparse (47 Pump, 68 Dump).
        if int(direction) > 0:
            weights = {
                "correlated_taker_flow_family": 40,
                "large_trade_size_vs_own_baseline": 20,
                "participation_activity_family": 35,
                "vpin_context": 5,
            }
            direction_name = "pump"
        else:
            weights = {
                "correlated_taker_flow_family": 50,
                "large_trade_size_vs_own_baseline": 25,
                "participation_activity_family": 20,
                "vpin_context": 5,
            }
            direction_name = "dump"

        components = [
            (flow_score, weights["correlated_taker_flow_family"]),
            (size_score, weights["large_trade_size_vs_own_baseline"]),
            (activity_score, weights["participation_activity_family"]),
            (vpin_score, weights["vpin_context"]),
        ]
        available = [(v, w) for v, w in components if v is not None]
        if not available:
            return None, {"status": "own_baseline_unavailable", "direction": direction_name}
        score = 100.0 * sum(v * w for v, w in available) / sum(w for _, w in available)
        return round(score, 2), {
            "status": "available",
            "direction": direction_name,
            "strongest_relative_activity": round(strongest_ratio, 3) if strongest_ratio is not None else None,
            "strongest_robust_z": round(strongest_z, 3) if strongest_z is not None else None,
            "rush_trade_share_1m": rush_count,
            "rush_trade_notional_share_1m": rush_notional,
            "median_recent_trade_notional_vs_own_baseline": round(large_trade_ratio, 3) if large_trade_ratio is not None else None,
            "ratio_component": round(ratio_score, 4) if ratio_score is not None else None,
            "robust_z_component": round(z_score, 4) if z_score is not None else None,
            "rush_component": round(rush_score, 4) if rush_score is not None else None,
            "participation_activity_component": round(activity_score, 4) if activity_score is not None else None,
            "large_trade_size_component": round(size_score, 4) if size_score is not None else None,
            "directional_flow_robust_z": round(directional_flow_z, 3) if directional_flow_z is not None else None,
            "directional_flow_component": round(flow_score, 4) if flow_score is not None else None,
            "vpin_robust_z": vpin_z,
            "vpin_context_component": round(vpin_score, 4) if vpin_score is not None else None,
            "weights": weights,
            "weight_basis": "observed_event_prevalence_and_data_coverage; descriptive_not_predictive",
        }

    def rank_hot_watchlist(self, events, qualified, limit_per_direction=10):
        """Rank the strongest abnormal deviations from each contract's own normal behavior."""
        qualified_keys = {(x.get("symbol"), x.get("direction")) for x in qualified}
        pools = {"up": [], "down": []}
        for event in events:
            evidence = event.evidence
            mv = (evidence.get("gradual_move") or {}).get("values", {})
            av = (evidence.get("activity") or {}).get("values", {})
            fv = (evidence.get("order_flow") or {}).get("values", {})
            rv = (evidence.get("risk") or {}).get("values", {})
            if rv.get("data_quality_gate") == "blocked":
                continue
            btc = rv.get("btc_context", {})
            if not isinstance(btc, dict):
                btc = {}
            paths = mv.get("path_metrics", {})
            up_flow = self._flow_family(fv, 1)
            down_flow = self._flow_family(fv, -1)
            path_up = self._path_family(paths, 1)
            path_down = self._path_family(paths, -1)
            for direction, label, flow, path in (
                (1, "up", up_flow, path_up), (-1, "down", down_flow, path_down)
            ):
                anomaly_score, anomaly_details = self._own_baseline_anomaly(av, fv, direction)
                # A watchlist entry needs real own-baseline deviation; missing
                # flow history remains missing and is not imputed as confirmation.
                if anomaly_score is None or anomaly_score < 25.0:
                    continue
                if (event.symbol, label) in qualified_keys:
                    continue
                allowed, regime_reason = self._market_regime_allows(btc, direction)
                if not allowed:
                    continue
                # Direction comes from aligned taker flow or a persistent price path.
                flow_confirms = flow is not None and flow >= 0.55
                path_confirms = path is not None
                if not (flow_confirms or path_confirms):
                    continue
                path_score, horizon, path_values = path if path is not None else (None, None, {})
                net = path_values.get("net_return")
                flow_component = flow if flow is not None else None
                path_component = path_score if path_score is not None else None
                parts = [(anomaly_score / 100.0, 0.75),
                         (flow_component, 0.15), (path_component, 0.10)]
                parts = [(v, w) for v, w in parts if v is not None]
                score = 100.0 * sum(v * w for v, w in parts) / sum(w for _, w in parts)
                pools[label].append({
                    "symbol": event.symbol, "direction": label,
                    "monitoring_score": round(score, 2),
                    "abnormality_score": anomaly_score,
                    "current_move_pct": round(float(net) * 100.0, 3) if isinstance(net, (int, float)) else 0.0,
                    "path_horizon": horizon,
                    "market_regime_gate": regime_reason,
                    "directional_flow_score": round(flow, 4) if flow is not None else None,
                    "price_path_score": round(path_score, 4) if path_score is not None else None,
                    "own_baseline_deviation": anomaly_details,
                    "event_class": event.event_class,
                    "indicator_readings": {
                        "relative_volume_1m": av.get("relative_volume"),
                        "relative_trade_count_1m": av.get("relative_trade_count"),
                        "relative_volume_30s": av.get("relative_volume_30s"),
                        "relative_trade_count_30s": av.get("relative_trade_count_30s"),
                        "volume_robust_z_1m": av.get("volume_robust_z"),
                        "trade_count_robust_z_1m": av.get("trade_count_robust_z"),
                        "volume_robust_z_30s": av.get("volume_robust_z_30s"),
                        "trade_count_robust_z_30s": av.get("trade_count_robust_z_30s"),
                        "rush_trade_share_1m": av.get("rush_trade_share_1m"),
                        "rush_trade_notional_share_1m": av.get("rush_trade_notional_share_1m"),
                        "median_recent_trade_notional": av.get("median_recent_trade_notional"),
                        "median_trade_notional_own_baseline": av.get("median_trade_notional"),
                        "taker_notional_imbalance": fv.get("notional_imbalance"),
                        "cvd_delta": fv.get("cvd_delta"),
                        "vpin_robust_z": fv.get("vpin_robust_z"),
                        "cvd_imbalance_robust_z": fv.get("cvd_imbalance_robust_z"),
                        "buy_sell_ratio_robust_z": fv.get("buy_sell_ratio_robust_z"),
                        "buy_sell_notional_ratio": fv.get("buy_sell_notional_ratio"),
                    },
                    "stage": "monitoring_not_yet_qualified",
                })
        result = []
        for label in ("up", "down"):
            group = sorted(pools[label], key=lambda x: (
                x["abnormality_score"], x["monitoring_score"]), reverse=True)
            for rank, item in enumerate(group[:max(0, int(limit_per_direction))], 1):
                item["directional_watch_rank"] = rank
                result.append(item)
        return result

    @staticmethod
    def rank_candidates(events, limit=10):
        """Build one cross-direction basket of the strongest qualified, distinct contracts."""
        candidates = []
        for event in events:
            threshold_candidates = event.evidence.get("research_threshold_candidates")
            source = threshold_candidates if threshold_candidates is not None else [
                event.evidence.get("continuation_candidate", {})
            ]
            for candidate in source:
                if not candidate or not candidate.get("eligible"):
                    continue
                item = {"symbol": event.symbol, **candidate}
                item["ranking_score"] = float(item.get("ranking_score") or 0.0)
                candidates.append(item)

        # A contract occupies at most one slot; keep its strongest direction.
        best_by_symbol = {}
        for candidate in candidates:
            symbol = candidate.get("symbol")
            previous = best_by_symbol.get(symbol)
            key = (candidate["ranking_score"], 1 if candidate.get("direction") == "up" else 0)
            previous_key = ((previous or {}).get("ranking_score", -1.0),
                            1 if (previous or {}).get("direction") == "up" else 0)
            if symbol and (previous is None or key > previous_key):
                best_by_symbol[symbol] = candidate

        ordered = sorted(best_by_symbol.values(),
                         key=lambda x: (x["ranking_score"], x.get("symbol", "")),
                         reverse=True)
        for rank, candidate in enumerate(ordered, 1):
            candidate["basket_rank"] = rank
            candidate["basket_member"] = rank <= max(0, int(limit))
            candidate["top_ten_daily_leader"] = candidate["basket_member"]
            candidate["top_five_indicator_leader"] = rank <= 5
            candidate["directional_market_rank"] = 1 + sum(
                1 for other in ordered
                if other.get("direction") == candidate.get("direction")
                and other["ranking_score"] > candidate["ranking_score"])
        return ordered
