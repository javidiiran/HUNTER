"""Engine 0: resilient lifecycle, temporary rolling history and evidence handoff."""
import time
from collections import Counter
from app.kraken_client import KrakenFuturesClient
from app.kraken_stream import KrakenMarketStream
from app.temporary_history import TemporaryHistoryStore
from app.engine1_market_data import MarketDataEngine
from app.engine2_activity import ActivityAnomalyEngine
from app.engine3_order_flow import OrderFlowEngine
from app.engine4_derivatives import DerivativesEngine
from app.engine5_gradual_move import GradualMoveEngine
from app.engine6_risk import RiskClassificationEngine
from app.btc_context import build_btc_context
from app.telegram_notifier import TelegramNotifier
from app.technical_ratings import fetch_technical_snapshot
class Orchestrator:
    def __init__(self,settings,client=None,history=None,stream=None):
        self.settings=settings;self.client=client or KrakenFuturesClient(settings.base_url)
        self.history=history or TemporaryHistoryStore()
        self.stream=stream or KrakenMarketStream()
        self.market_engine=MarketDataEngine(self.client,enrichment_limit=settings.enrichment_limit,
            candle_count=settings.candle_count,min_quote_volume_usd=settings.min_quote_volume_usd)
        self.activity=ActivityAnomalyEngine(resolution="1m",baseline_bars=60,min_samples=20)
        self.flow=OrderFlowEngine();self.derivatives=DerivativesEngine()
        self._restored_flow_symbols=set()
        self.gradual=GradualMoveEngine();self.risk=RiskClassificationEngine()
        self.notifier=TelegramNotifier(getattr(settings,"telegram_bot_token",""),getattr(settings,"telegram_chat_id",""))
        if not self.notifier.enabled:print("telegram_status=disabled_missing_TELEGRAM_BOT_TOKEN_or_TELEGRAM_CHAT_ID",flush=True)
        self._last_rest_enrichment=0.0
        self._stream_startup_waited=False
        self._latest_hot=[]
        self._telegram_update_offset=None
        self._telegram_menu_sent=False
    @staticmethod
    def _should_log_symbol_diagnostic(event, has_research_candidate=False):
        if event.symbol in ("PF_XAUTUSD", "PF_XBTUSD", "PI_XBTUSD"):
            return True
        continuation = (event.evidence or {}).get("continuation_candidate") or {}
        return bool(has_research_candidate or continuation.get("eligible"))

    @staticmethod
    def _select_btc_snapshot(snapshots):
        return next((s for s in snapshots if s.symbol == "PF_XBTUSD"), None) or next(
            (s for s in snapshots if s.symbol == "PI_XBTUSD"), None
        )

    @staticmethod
    def _mark_trade_freshness(snapshot, max_age_ms=120000, future_tolerance_ms=5000, now_ms=None):
        """Measure trade freshness against evaluation time, not the earlier REST snapshot time."""
        # REST enrichment may finish after snapshot creation; use evaluation time.
        reference_ms = int(now_ms if now_ms is not None else snapshot.timestamp_ms)
        stamps = [
            int(t["timestamp_ms"]) for t in (snapshot.trades or [])
            if isinstance(t, dict) and isinstance(t.get("timestamp_ms"), (int, float))
        ]
        latest = max(stamps) if stamps else None
        age_ms = reference_ms - latest if latest is not None else None
        snapshot.source_status["latest_trade_age_seconds"] = (
            round(age_ms / 1000.0, 3) if age_ms is not None else None
        )
        if age_ms is None:
            snapshot.source_status["trades"] = (
                "subscribed_no_recent_trade"
                if snapshot.source_status.get("trade_subscription") == "subscribed"
                else "stream_pending"
            )
        elif age_ms > max_age_ms or age_ms < -future_tolerance_ms:
            snapshot.source_status["trades"] = "stale"
        else:
            snapshot.source_status["trades"] = "ok"
        return snapshot.source_status["trades"] == "ok"

    @staticmethod
    def _return_3h(snapshot):
        bars=sorted([x for x in snapshot.candles if x.get("resolution")=="5m" and
            x.get("time",0)+300000<=snapshot.timestamp_ms],key=lambda x:x["time"])
        if len(bars)<37:return None
        window=bars[-37:]
        if any(int(b["time"])-int(a["time"])!=300000 for a,b in zip(window,window[1:])):
            return None
        expected_last_start=(int(snapshot.timestamp_ms)//300000)*300000-300000
        if int(window[-1]["time"])!=expected_last_start:return None
        start=float(window[0]["close"]);end=float(window[-1]["close"])
        return end/start-1 if start>0 and end>0 else None

    def _evaluate_flow(self, snapshot):
        if snapshot.symbol not in self._restored_flow_symbols:
            loader = getattr(self.history, "load_flow_baseline", None)
            rows = loader(snapshot.symbol, 240) if callable(loader) else []
            self.flow.restore_baseline(snapshot.symbol, rows)
            self._restored_flow_symbols.add(snapshot.symbol)
        result = self.flow.evaluate(snapshot)
        saver = getattr(self.history, "save_flow_baseline", None)
        if callable(saver):
            saver(snapshot.symbol, snapshot.timestamp_ms,
                  result.values.get("notional_imbalance"),
                  result.values.get("buy_sell_notional_ratio"))
        return result

    def _format_threshold_outcomes(self):
        summaries = getattr(self.history, "threshold_outcome_summary", lambda: [])()
        lines = ["<b>عملکرد آستانه‌های پژوهشی — بازده فرضی ناخالص</b>",
                 "بازده از قیمت لحظه عبور آستانه محاسبه شده؛ کارمزد و لغزش لحاظ نشده است."]
        if not summaries:
            lines.append("هنوز نمونه‌ای از عبور آستانه‌ها ثبت نشده است.")
        for item in summaries:
            indicator_labels = {
                "volume_3sigma": "حجم غیرعادی ۳ سیگما",
                "trade_count_3sigma": "تعداد معاملات ۳ سیگما",
                "rush_order_volume_3sigma": "حجم سفارش‌های سریع ۳ سیگما",
                "taker_flow_cvd_imbalance": "جریان CVD",
                "taker_flow_buy_sell_ratio": "نسبت خرید به فروش",
                "combined_core_thresholds": "عبور هم‌زمان آستانه‌های اصلی",
            }
            indicator = indicator_labels.get(item.get("triggered_indicator"), item.get("triggered_indicator", "نامشخص"))
            lines.append("\n<b>{} | {} | شاخص: {} | آستانه {}</b>".format(
                item.get("symbol", "نامشخص"),
                "PUMP" if item["direction"] == "up" else "DUMP", indicator,
                item["threshold_fingerprint"]))
            for horizon, metrics in item["horizons"].items():
                measured = metrics["measured"]
                pending = metrics["pending"]
                unavailable = metrics["unavailable"]
                if not measured:
                    lines.append("{}: اندازه‌گیری‌شده={} | در انتظار={} | داده ناموجود={}".format(
                        horizon, measured, pending, unavailable))
                    continue
                lines.append("{}: اندازه‌گیری‌شده={} | در انتظار={} | داده ناموجود={} | بازده میانگین={:.2f}% | لمس هدف ۱۰٪={:.1f}% | MFE={:.2f}% | MAE={:.2f}%".format(
                    horizon, measured, pending, unavailable,
                    metrics["average_mark_return"] * 100,
                    metrics["target_10pct_hit_rate"] * 100,
                    metrics["average_max_favorable_excursion"] * 100,
                    metrics["average_max_adverse_excursion"] * 100))
        return "\n".join(lines)

    def _format_recent_signal_results(self, limit=10):
        signals = self.history.latest_research_signals(limit)
        lines = ["<b>نتیجه هشدارهای ارسال‌شده</b>",
                 "قیمت ورود و بازده‌ها فرضی‌اند؛ کارمزد و لغزش لحاظ نشده است."]
        if not signals:
            lines.append("هنوز سیگنال ارسال‌شده‌ای برای ارزیابی ثبت نشده است.")
        from datetime import datetime
        from zoneinfo import ZoneInfo
        for signal in signals:
            local_time = datetime.fromtimestamp(
                signal["timestamp_ms"] / 1000, tz=ZoneInfo("Asia/Tehran")
            ).strftime("%m-%d %H:%M")
            lines.append("\n<b>{} | {} | {}</b> | ورود: {}".format(
                local_time, signal["symbol"],
                "PUMP" if signal["direction"] == "up" else "DUMP",
                signal["entry_price"]))
            for horizon in ("3h", "6h", "12h"):
                outcome = signal["outcomes"].get(horizon)
                if not outcome:
                    lines.append("{}: در انتظار قیمت آینده".format(horizon))
                elif outcome.get("status") != "measured":
                    lines.append("{}: داده آینده ناموجود".format(horizon))
                else:
                    lines.append("{}: بازده جهت‌دار {:+.2f}% | هدف ۱۰٪: {}".format(
                        horizon, outcome["mark_to_market_return"] * 100,
                        "بله" if outcome["target_10pct_hit"] else "خیر"))
        return "\n".join(lines)

    def _handle_telegram_updates(self, timestamp_ms):
        if not self.notifier.enabled or not hasattr(self.notifier, "get_updates"):
            return
        try:
            updates = self.notifier.get_updates(self._telegram_update_offset)
            for update in updates:
                self._telegram_update_offset = int(update.get("update_id", 0)) + 1
                message = update.get("message") or {}
                chat = message.get("chat") or {}
                if str(chat.get("id")) != str(getattr(self.settings, "telegram_chat_id", "")):
                    continue
                command = str(message.get("text", "")).strip()
                if command in ("هشدارهای ثبت شده", "آخرین هشدارها", "/alerts"):
                    alerts = self.history.latest_alerts(10)
                    lines = ["<b>آخرین هشدارهای ثبت‌شده</b>"]
                    if not alerts:
                        lines.append("هنوز هشداری ثبت نشده است.")
                    for item in alerts:
                        lines.append("{} | {} | <code>{}</code> | {}".format(
                            item.get("time_tehran", ""), item.get("kind", "alert"),
                            item.get("symbol", ""), item.get("direction", "")))
                    self.notifier.send_report("\n".join(lines))
                elif command in ("۱۰ ارز برتر", "۱۰ ارز داغ", "ده ارز داغ", "/hot"):
                    self.notifier.send_report(self._format_hot_report(self._latest_hot, timestamp_ms))
                elif command in ("عملکرد آستانه‌ها", "بازده پامپ دامپ", "/thresholds"):
                    self.notifier.send_report(self._format_threshold_outcomes())
                elif command in ("نتایج هشدارها", "نتیجه سیگنال‌ها", "/signalresults"):
                    self.notifier.send_report(self._format_recent_signal_results(10))
                elif command in ("وضعیت کاشف", "/status"):
                    self.notifier.send_report(
                        "<b>وضعیت کاشف</b>\nتعداد ارزهای داغ در آخرین چرخه: {}\n"
                        "سیگنال قوی فقط پس از عبور از فیلترهای نهایی ارسال می‌شود.".format(len(self._latest_hot)))
        except Exception as exc:
            print({"telegram_report_error": "{}:{}".format(type(exc).__name__, exc)}, flush=True)

    @staticmethod
    def _engine_reports_for_event(event, direction, selected_item=None):
        evidence = event.evidence or {}
        activity = evidence.get("activity") or {}
        flow = evidence.get("order_flow") or {}
        derivatives = evidence.get("derivatives") or {}
        path = evidence.get("gradual_move") or {}
        risk = evidence.get("risk") or {}
        risk_values = risk.get("values") or {}
        data_report = {
            "data_quality_gate": risk_values.get("data_quality_gate", "unknown"),
            "activity_status": activity.get("status", "unknown"),
            "flow_status": flow.get("status", "unknown"),
            "derivatives_status": derivatives.get("status", "unknown"),
            "price_path_status": path.get("status", "unknown"),
            "risk_flags": risk_values.get("risk_flags") or [],
            "relative_volume": (activity.get("values") or {}).get("relative_volume"),
            "relative_trade_count": (activity.get("values") or {}).get("relative_trade_count"),
            "taker_notional_imbalance": (flow.get("values") or {}).get("notional_imbalance"),
        }
        label = "pump" if direction == "up" else "dump"
        pattern = (evidence.get("research_family_assessment") or {}).get(label) or {}
        qualified = next((
            row for row in (evidence.get("research_threshold_candidates") or [])
            if row.get("direction") == direction and row.get("eligible")
        ), None)
        selected_item = selected_item or {}
        decision = pattern.get("decision_score") or {}
        is_qualified = bool(qualified or selected_item.get("basket_qualified"))
        discovery_report = {
            "status": "qualified" if is_qualified else "monitoring",
            "score": (qualified or {}).get("ranking_score",
                     selected_item.get("abnormality_score",
                     selected_item.get("monitoring_score", decision.get("score")))),
            "independent_confirmations": pattern.get("independent_confirmations"),
            "evidence_coverage": decision.get("evidence_coverage"),
            "pattern_stage": pattern.get("pattern_stage") or selected_item.get("stage"),
            "rejection_reasons": pattern.get("rejection_reasons") or [],
            "reason": selected_item.get("market_regime_gate"),
        }
        return {"data_collection": data_report, "coin_discovery": discovery_report}

    @staticmethod
    def _format_hot_report(items, timestamp_ms):
        from datetime import datetime
        from zoneinfo import ZoneInfo
        stamp = datetime.fromtimestamp(timestamp_ms / 1000, tz=ZoneInfo("Asia/Tehran")).strftime("%Y-%m-%d %H:%M:%S")
        lines = ["<b>۱۰ ارز با بیشترین رفتار غیرعادی</b> | زمان تهران: {}".format(stamp),
                 "<i>مبنای رتبه: انحراف حجم، تعداد معاملات، معاملات درشت و جریان بازار از خط پایه خود همان ارز؛ این‌ها هنوز سیگنال نهایی نیستند.</i>"]
        for direction in ("up", "down"):
            group = [x for x in items if x.get("direction") == direction][:10]
            if group:
                lines.append("\n<b>{}</b>".format("PUMP / BUY" if direction == "up" else "DUMP / SELL"))
            for item in group:
                readings = item.get("indicator_readings", {})
                deviation = item.get("own_baseline_deviation", {})
                rank = item.get("basket_rank") or item.get("directional_watch_rank", "-")
                state = "عبور از فیلترهای هشدار" if item.get("basket_qualified") else "پایش؛ هنوز واجد هشدار نیست"
                lines.append(
                    "{}. <code>{}</code> | امتیاز {}/100 | {} | حجم {}x | تعداد معاملات {}x | "
                    "Robust-Z {} | جریان تیکر {} | CVD-Z {} | B/S-Z {} | VPIN-Z {} | حرکت قیمت {}%".format(
                        rank, item.get("symbol", ""),
                        item.get("abnormality_score", item.get("monitoring_score", "-")), state,
                        deviation.get("strongest_relative_activity", readings.get("relative_volume_1m", "-")),
                        readings.get("relative_trade_count_1m", "-"),
                        deviation.get("strongest_robust_z", "-"),
                        readings.get("taker_notional_imbalance", "-"),
                        readings.get("cvd_imbalance_robust_z", "-"),
                        readings.get("buy_sell_ratio_robust_z", "-"),
                        readings.get("vpin_robust_z", "-"),
                        item.get("current_move_pct", "-")))
                lines.extend(TelegramNotifier._engine_report_lines(item))
        if len(lines) == 2:
            lines.append("در این چرخه موردی با شواهد کافی برای فهرست داغ وجود ندارد.")
        return "\n".join(lines)

    def _ensure_telegram_menu(self):
        if not self.notifier.enabled or self._telegram_menu_sent:
            return
        try:
            if self.notifier.send_menu():
                self._telegram_menu_sent = True
                print({"telegram_menu": "sent"}, flush=True)
        except Exception as exc:
            print({"telegram_menu": "error",
                   "error": f"{type(exc).__name__}:{exc}"}, flush=True)

    @staticmethod
    def _alert_candidates(ranked):
        # The Telegram path must obey the same ten-contract basket shown to users.
        return [
            candidate for candidate in ranked
            if candidate.get("eligible") and candidate.get("basket_member")
        ]

    def run_once(self):
        prune_history=getattr(self.history,"prune_expired",None)
        if callable(prune_history):prune_history()
        now=time.monotonic()
        refresh=max(60,int(getattr(self.settings,"watchlist_refresh_seconds",300)))
        enrich=now-self._last_rest_enrichment>=refresh
        # Fetch only the instrument/ticker universe first. Start the live stream
        # before any per-symbol REST enrichment so slow sequential REST calls can
        # never consume the scanner's initial market-history warmup.
        snapshots = self.market_engine.collect(enrich=False)
        self.stream.start([s.symbol for s in snapshots])
        self._ensure_telegram_menu()
        # The first scan otherwise evaluates before the asynchronous socket has
        # delivered its initial trade/book snapshots.
        if not self._stream_startup_waited:
            deadline = time.monotonic() + 10.0
            while self.stream.status != "connected" and time.monotonic() < deadline:
                time.sleep(0.25)
            self._stream_startup_waited = True
        if enrich:
            self.market_engine.enrich_snapshots(snapshots)
            # REST enrichment may take several minutes. Refresh ticker prices and
            # timestamps before evaluation; the WebSocket has collected in parallel.
            self.market_engine.refresh_tickers(snapshots)
            self._last_rest_enrichment = time.monotonic()
        for snapshot in snapshots:
            self.stream.apply(snapshot)
            self._mark_trade_freshness(snapshot, now_ms=int(time.time() * 1000))
            for resolution,limit in (("30s",2400),("1m",1800),("5m",200),("15m",100)):
                prior=self.history.load_candles(snapshot.symbol,resolution,snapshot.timestamp_ms,limit)
                merged={c["time"]:c for c in prior}
                merged.update({c["time"]:c for c in snapshot.candles if c.get("resolution")==resolution})
                snapshot.candles=[c for c in snapshot.candles if c.get("resolution")!=resolution]
                snapshot.candles.extend({**c,"resolution":resolution} for c in merged.values())
            snapshot.candles.sort(key=lambda c:(c.get("resolution",""),c.get("time",0)))
        btc=self._select_btc_snapshot(snapshots)
        volumes=sorted(s.quote_volume for s in snapshots if s.quote_volume is not None)
        for snapshot in snapshots:
            btc_context=build_btc_context(btc,snapshot)
            snapshot.source_status["btc_context"]=btc_context
            snapshot.source_status["btc_return_3h"]=self._return_3h(btc) if btc else None
            snapshot.source_status["relative_strength_3h"]=(
                self._return_3h(snapshot)-self._return_3h(btc)
                if btc and self._return_3h(snapshot) is not None and self._return_3h(btc) is not None else None)
            if snapshot.quote_volume is not None and volumes:
                rank=sum(1 for v in volumes if v<=snapshot.quote_volume)-1
                snapshot.source_status["quote_volume_percentile"]=rank/max(1,len(volumes)-1)
            else:snapshot.source_status["quote_volume_percentile"]=None
        # Compute BTC's own live activity and taker-flow once per cycle, then
        # expose them as market-wide context to every altcoin's feature interpretation.
        btc_activity_result=self.activity.evaluate(btc) if btc else None
        btc_flow_result=self._evaluate_flow(btc) if btc else None
        btc_market_context={}
        if btc_activity_result and btc_flow_result:
            ba=btc_activity_result.values; bf=btc_flow_result.values
            btc_market_context={
                "btc_relative_volume_1m":ba.get("relative_volume"),
                "btc_relative_trade_count_1m":ba.get("relative_trade_count"),
                "btc_activity_anomaly_score":ba.get("activity_score"),
                "btc_taker_notional_imbalance":bf.get("notional_imbalance"),
                "btc_taker_trade_imbalance":bf.get("trade_imbalance"),
                "btc_order_flow_imbalance":bf.get("ofi"),
                "btc_cvd_delta":bf.get("cvd_delta"),
                "btc_vpin":bf.get("vpin"),
            }
        for snapshot in snapshots:
            snapshot.source_status.setdefault("btc_context",{}).update(btc_market_context)
        events=[]
        for snapshot in snapshots:
            prior=self.history.recent(snapshot.symbol,snapshot.timestamp_ms,limit=500)
            activity_result=(btc_activity_result if btc and snapshot.symbol==btc.symbol
                             else self.activity.evaluate(snapshot))
            flow_result=(btc_flow_result if btc and snapshot.symbol==btc.symbol
                         else self._evaluate_flow(snapshot))
            results=[activity_result,flow_result,
                self.derivatives.evaluate(snapshot,prior),self.gradual.evaluate(snapshot),self.risk.evaluate(snapshot)]
            event=self.risk.classify(snapshot,results)
            self.history.save(snapshot)
            matured = getattr(self.history, "update_research_outcomes", lambda *args: [])(
                snapshot.symbol, snapshot.timestamp_ms, snapshot.price)
            if matured:
                print({"research_threshold_outcomes_matured": matured}, flush=True)
            self.history.save_event(event);events.append(event)
            family_assessment = event.evidence.get("research_family_assessment", {})
            family_status = {
                side: {
                    "eligible": (family_assessment.get(side) or {}).get("eligible", False),
                    "stage": (family_assessment.get(side) or {}).get("pattern_stage"),
                    "families": {
                        name: item.get("status", "available" if item.get("compression_available") or item.get("aligned_horizons") else "unavailable")
                        for name, item in ((family_assessment.get(side) or {}).get("families") or {}).items()
                    },
                }
                for side in ("pump", "dump")
            }
            research_candidates = event.evidence.get("research_threshold_candidates") or []
            continuation = event.evidence.get("continuation_candidate") or {}
            if self._should_log_symbol_diagnostic(event, bool(research_candidates)):
                activity_evidence = event.evidence.get("activity") or {}
                flow_evidence = event.evidence.get("order_flow") or {}
                source = snapshot.source_status or {}
                print({"symbol":event.symbol,"direction":event.direction,"class":event.event_class,
                    "activity":event.activity_score,"activity_status":activity_evidence.get("status"),
                    "flow":event.flow_score,"flow_status":flow_evidence.get("status"),
                    "trade_feed_status":source.get("trades"),
                    "latest_trade_age_seconds":source.get("latest_trade_age_seconds"),
                    "trade_subscription":source.get("trade_subscription"),
                    "book_subscription":source.get("book_subscription"),
                    "stream_symbol_status":source.get("stream_status"),
                    "orderbook_status":source.get("orderbook"),
                    "risk":event.risk_score,
                    "research_six_family_status":family_status,
                    "candidate":continuation,
                    "reasons":event.reasons},flush=True)
        # One global market ranking across all scanned Kraken Futures contracts.
        ranked=self.risk.rank_candidates(events, limit=10)
        monitoring=self.risk.rank_hot_watchlist(events, ranked, limit_per_direction=10)
        events_by_symbol = {event.symbol: event for event in events}
        for candidate in ranked:
            source_event = events_by_symbol.get(candidate.get("symbol"))
            if source_event is not None:
                candidate["engine_reports"] = self._engine_reports_for_event(
                    source_event, candidate.get("direction"), candidate
                )
        for item in monitoring:
            source_event = events_by_symbol.get(item.get("symbol"))
            if source_event is not None:
                item["engine_reports"] = self._engine_reports_for_event(
                    source_event, item.get("direction"), item
                )
        # One visible ten-contract basket: qualified candidates lead; strongest
        # not-yet-qualified anomalies fill any remaining slots. Only qualified
        # members of this basket can reach the Telegram signal path below.
        basket=[]
        for candidate in ranked:
            if not candidate.get("basket_member"):
                continue
            basket.append({
                "symbol": candidate.get("symbol"), "direction": candidate.get("direction"),
                "monitoring_score": candidate.get("ranking_score", 0.0),
                "abnormality_score": candidate.get("ranking_score", 0.0),
                "current_move_pct": candidate.get("initial_move_pct", 0.0),
                "stage": "qualified_alert_candidate", "basket_qualified": True,
                "basket_rank": candidate.get("basket_rank"),
                "directional_watch_rank": candidate.get("basket_rank"),
                "own_baseline_deviation": candidate.get("extreme_participation_gate", {}),
                "family_scores": candidate.get("family_scores", {}),
                "engine_reports": candidate.get("engine_reports", {}),
                "indicator_readings": {
                    "relative_volume_1m": (candidate.get("indicator_readings") or {}).get("relative_volume"),
                    "relative_trade_count_1m": (candidate.get("indicator_readings") or {}).get("relative_trade_count"),
                    "taker_notional_imbalance": (candidate.get("indicator_readings") or {}).get("taker_notional_imbalance"),
                    "cvd_imbalance_robust_z": None,
                    "buy_sell_ratio_robust_z": None,
                    "vpin_robust_z": candidate.get("vpin_robust_z"),
                },
            })
        basket_symbols={x["symbol"] for x in basket}
        for item in monitoring:
            if item.get("symbol") not in basket_symbols:
                basket.append(item)
        basket.sort(key=lambda x: (
            1 if x.get("basket_qualified") else 0,
            float(x.get("monitoring_score") or 0.0)), reverse=True)
        self._latest_hot=basket[:10]
        snapshot_by_symbol = {s.symbol: s for s in snapshots}
        ranking_timestamp = events[0].timestamp_ms if events else int(time.time() * 1000)
        rejection_counts=Counter()
        research_gate_rejection_counts=Counter()
        quality_counts=Counter()
        activity_status_counts=Counter()
        path_status_counts=Counter()
        trade_feed_status_counts=Counter()
        for event in events:
            for item in event.evidence.get("candidate_rejection_diagnostics", []):
                rejection_counts[item.get("reason", "unknown")] += 1
                pattern = item.get("research_pattern") or {}
                for reason in pattern.get("rejection_reasons", []):
                    research_gate_rejection_counts[reason] += 1
            risk_values=(event.evidence.get("risk") or {}).get("values", {})
            quality_counts[risk_values.get("data_quality_gate", "unknown")] += 1
            activity_status=(event.evidence.get("activity") or {}).get("status", "unknown")
            activity_status_counts[activity_status] += 1
            path_status=(event.evidence.get("gradual_move") or {}).get("status", "unknown")
            path_status_counts[path_status] += 1
        stream_symbol_status=Counter(s.source_status.get("stream_status","unknown") for s in snapshots)
        trade_feed_status_counts=Counter(s.source_status.get("trades","unknown") for s in snapshots)
        reference_symbols = {}
        for snapshot in snapshots:
            if snapshot.symbol in ("PF_XAUTUSD", "PF_XBTUSD", "PI_XBTUSD"):
                source = snapshot.source_status or {}
                reference_symbols[snapshot.symbol] = {
                    "trade_feed_status": source.get("trades"),
                    "latest_trade_age_seconds": source.get("latest_trade_age_seconds"),
                    "trade_subscription": source.get("trade_subscription"),
                    "book_subscription": source.get("book_subscription"),
                    "stream_status": source.get("stream_status"),
                    "orderbook_status": source.get("orderbook"),
                }
        print({"scan_health":{"contracts_scanned":len(events),"qualified_candidates":len(ranked),
            "stream_symbol_status":dict(stream_symbol_status),
            "trade_feed_status":dict(trade_feed_status_counts),
            "reference_symbols":reference_symbols,
            "data_quality":dict(quality_counts),"activity_status":dict(activity_status_counts),
            "price_path_status":dict(path_status_counts),
            "stream_status":self.stream.status,"stream_last_error":self.stream.last_error,
            "telegram_configured":bool(self.notifier.enabled),
            "candidate_rejection_counts":dict(rejection_counts),
            "research_gate_rejection_counts":dict(research_gate_rejection_counts)}},flush=True)
        if self.notifier.enabled:
            cooldown_ms=max(0,int(getattr(self.settings,"telegram_alert_cooldown_seconds",21600)))*1000
            for candidate in self._alert_candidates(ranked):
                symbol=candidate.get("symbol");direction=candidate.get("direction")
                if not symbol or direction not in ("up","down"):
                    continue
                if not self.history.alert_due(symbol,direction,ranking_timestamp,cooldown_ms):
                    continue
                try:
                    try:
                        candidate["technical_snapshot"] = fetch_technical_snapshot(symbol)
                    except Exception as technical_exc:
                        print({"technical_snapshot_error": symbol,
                               "error": f"{type(technical_exc).__name__}:{technical_exc}"}, flush=True)
                        candidate["technical_snapshot"] = {}
                    self.notifier.send(candidate,ranking_timestamp)
                    research_signal_id = None
                    try:
                        signal_snapshot = snapshot_by_symbol.get(symbol)
                        research_signal_id = self.history.record_research_threshold(
                            candidate, ranking_timestamp,
                            signal_snapshot.price if signal_snapshot else None)
                        if research_signal_id:
                            print({"research_signal_recorded": {
                                "signal_id": research_signal_id, "symbol": symbol,
                                "direction": direction, "entry_price": signal_snapshot.price,
                                "timestamp_ms": ranking_timestamp
                            }}, flush=True)
                    except Exception as outcome_exc:
                        print({"research_signal_record_error": {
                            "symbol": symbol, "direction": direction,
                            "error": f"{type(outcome_exc).__name__}:{outcome_exc}"
                        }}, flush=True)
                    self.history.record_alert_sent(symbol,direction,ranking_timestamp)
                    from datetime import datetime
                    from zoneinfo import ZoneInfo
                    self.history.save_alert_record({"timestamp_ms": ranking_timestamp, "time_tehran": datetime.fromtimestamp(ranking_timestamp / 1000, tz=ZoneInfo("Asia/Tehran")).strftime("%m-%d %H:%M:%S"), "kind": "سیگنال قوی", "symbol": symbol, "direction": direction, "score": candidate.get("ranking_score"), "research_signal_id": research_signal_id})
                    print({"telegram_alert":"sent","symbol":symbol,"direction":direction},flush=True)
                except Exception as exc:
                    print({"telegram_alert":"error","symbol":symbol,"direction":direction,
                           "error":f"{type(exc).__name__}:{exc}"},flush=True)
        else:
            pass
        local_trading_date=self.history.save_ranking(ranking_timestamp,ranked,timezone_name="Asia/Tehran")
        self._handle_telegram_updates(ranking_timestamp)
        daily_leaders=self.history.daily_leaders(local_trading_date)
        for event in events:
            event.evidence["market_wide_top_ten_by_direction"] = ranked
            event.evidence["daily_best_top_ten_by_direction"] = daily_leaders
            # Keep the legacy key as a compatibility alias for existing consumers.
            event.evidence["market_wide_top_five"] = ranked
            self.history.save_event(event)
        print({"local_trading_date":local_trading_date,
            "market_wide_indicator_leaders":ranked,
            "daily_best_leaders_so_far":daily_leaders,
            "note":"full qualified ranking held in RAM only; up to ten leaders per direction are flagged; heuristic evidence rank, not calibrated probability"},flush=True)
        return events
    def run_forever(self):
        interval=max(5,int(self.settings.scan_interval_seconds))
        while True:
            started=time.monotonic()
            try:self.run_once()
            except Exception as exc:print(f"scan_cycle_error={type(exc).__name__}:{exc}",flush=True)
            time.sleep(max(0.0,interval-(time.monotonic()-started)))
    def close(self):
        self.stream.close();self.client.close();self.notifier.close()
        close_history=getattr(self.history,"close",None)
        if callable(close_history):close_history()
