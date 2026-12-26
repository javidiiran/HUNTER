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
class Orchestrator:
    def __init__(self,settings,client=None,history=None,stream=None):
        self.settings=settings;self.client=client or KrakenFuturesClient(settings.base_url)
        self.history=history or TemporaryHistoryStore()
        self.stream=stream or KrakenMarketStream()
        self.market_engine=MarketDataEngine(self.client,enrichment_limit=settings.enrichment_limit,
            candle_count=settings.candle_count,min_quote_volume_usd=settings.min_quote_volume_usd)
        self.activity=ActivityAnomalyEngine(resolution="1m",baseline_bars=60,min_samples=20)
        self.flow=OrderFlowEngine();self.derivatives=DerivativesEngine()
        self.gradual=GradualMoveEngine();self.risk=RiskClassificationEngine()
        self.notifier=TelegramNotifier(getattr(settings,"telegram_bot_token",""),getattr(settings,"telegram_chat_id",""))
        if not self.notifier.enabled:print("telegram_status=disabled_missing_TELEGRAM_BOT_TOKEN_or_TELEGRAM_CHAT_ID",flush=True)
        self._last_rest_enrichment=0.0
        self._stream_startup_waited=False
        self._latest_hot=[]
        self._telegram_update_offset=None
        self._telegram_menu_sent=False
    @staticmethod
    def _mark_trade_freshness(snapshot, max_age_ms=120000, future_tolerance_ms=5000):
        """Do not let an old buffered trade stream qualify a live alert."""
        stamps = [
            int(t["timestamp_ms"]) for t in (snapshot.trades or [])
            if isinstance(t, dict) and isinstance(t.get("timestamp_ms"), (int, float))
        ]
        latest = max(stamps) if stamps else None
        age_ms = int(snapshot.timestamp_ms) - latest if latest is not None else None
        snapshot.source_status["latest_trade_age_seconds"] = (
            round(age_ms / 1000.0, 3) if age_ms is not None else None
        )
        if age_ms is None or age_ms > max_age_ms or age_ms < -future_tolerance_ms:
            snapshot.source_status["trades"] = "stale" if stamps else "stream_pending"
        else:
            snapshot.source_status["trades"] = "ok"
        return snapshot.source_status["trades"] == "ok"

    @staticmethod
    def _return_3h(snapshot):
        bars=sorted([x for x in snapshot.candles if x.get("resolution")=="5m" and
            x.get("time",0)+300000<=snapshot.timestamp_ms],key=lambda x:x["time"])
        if len(bars)<37:return None
        start=float(bars[-37]["close"]);end=float(bars[-1]["close"])
        return end/start-1 if start>0 else None

    def _handle_telegram_updates(self, timestamp_ms):
        if not self.notifier.enabled or not hasattr(self.notifier, "get_updates"):
            return
        try:
            if not self._telegram_menu_sent:
                # Deliver the keyboard before polling updates. A polling error
                # (for example, an existing webhook) must not prevent the menu
                # from being displayed in Telegram.
                self.notifier.send_menu()
                self._telegram_menu_sent = True
                print({"telegram_menu":"sent"}, flush=True)
            updates = self.notifier.get_updates(self._telegram_update_offset)
            for update in updates:
                self._telegram_update_offset = int(update.get("update_id", 0)) + 1
                message = update.get("message") or {}
                chat = message.get("chat") or {}
                if str(chat.get("id")) != str(getattr(self.settings, "telegram_chat_id", "")):
                    continue
                command = str(message.get("text", "")).strip()
                if command in ("آخرین هشدارها", "/alerts"):
                    alerts = self.history.latest_alerts(10)
                    lines = ["<b>آخرین هشدارهای ثبت‌شده</b>"]
                    if not alerts:
                        lines.append("هنوز هشداری ثبت نشده است.")
                    for item in alerts:
                        lines.append("{} | {} | <code>{}</code> | {}".format(
                            item.get("time_tehran", ""), item.get("kind", "alert"),
                            item.get("symbol", ""), item.get("direction", "")))
                    self.notifier.send_report("\n".join(lines))
                elif command in ("۱۰ ارز داغ", "ده ارز داغ", "/hot"):
                    self.notifier.send_report(self._format_hot_report(self._latest_hot, timestamp_ms))
                elif command in ("وضعیت کاشف", "/status"):
                    self.notifier.send_report(
                        "<b>وضعیت کاشف</b>\nتعداد ارزهای داغ در آخرین چرخه: {}\n"
                        "سیگنال قوی فقط پس از عبور از فیلترهای نهایی ارسال می‌شود.".format(len(self._latest_hot)))
                elif command in ("گزارش عملکرد سیگنال‌ها", "/performance", "گزارش سود"):
                    self.notifier.send_report(self._format_performance_report(timestamp_ms))
        except Exception as exc:
            print({"telegram_report_error": "{}:{}".format(type(exc).__name__, exc)}, flush=True)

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
                lines.append(
                    "{}. <code>{}</code> | ناهنجاری {}/100 | حجم {}x | تعداد معاملات {}x | "
                    "Robust-Z {} | معاملات درشت {} | جریان تیکر {} | CVD-Z {} | B/S-Z {} | VPIN-Z {} | حرکت قیمت {}%".format(
                        item.get("directional_watch_rank", "-"), item.get("symbol", ""),
                        item.get("abnormality_score", "-"),
                        deviation.get("strongest_relative_activity", "-"),
                        readings.get("relative_trade_count_1m", "-"),
                        deviation.get("strongest_robust_z", "-"),
                        readings.get("rush_trade_notional_share_1m", "-"),
                        readings.get("taker_notional_imbalance", "-"),
                        readings.get("cvd_imbalance_robust_z", "-"),
                        readings.get("buy_sell_ratio_robust_z", "-"),
                        readings.get("vpin_robust_z", "-"),
                        item.get("current_move_pct", "-")))
        if len(lines) == 2:
            lines.append("در این چرخه موردی با شواهد کافی برای فهرست داغ وجود ندارد.")
        return "\n".join(lines)

    def _format_performance_report(self, now_ms):
        """Mark signal follow-through from its recorded alert price; never claim executed P&L."""
        from statistics import mean
        alerts = [x for x in self.history.latest_alerts(50) if x.get("kind") == "سیگنال قوی"]
        rows = []
        for alert in alerts:
            entry = alert.get("entry_price")
            stamp = int(alert.get("timestamp_ms", 0))
            symbol = alert.get("symbol")
            direction = alert.get("direction")
            if not isinstance(entry, (int, float)) or entry <= 0 or direction not in ("up", "down"):
                continue
            history = self.history.recent(symbol, int(now_ms) + 1, limit=500)
            later = [x for x in history if int(x.get("timestamp_ms", 0)) >= stamp]
            if not later:
                continue
            latest = max(later, key=lambda x: int(x.get("timestamp_ms", 0)))
            price = latest.get("price")
            if not isinstance(price, (int, float)) or price <= 0:
                continue
            move = (float(price) / float(entry) - 1.0) * (1 if direction == "up" else -1) * 100.0
            rows.append({**alert, "move_pct": move, "last_price": price})
        lines = ["<b>گزارش عملکرد سیگنال‌های کاشف</b>",
                 "<i>بازده فرضی از قیمت ثبت‌شده هنگام هشدار تا آخرین قیمت موجود؛ بدون اجرای معامله، کارمزد و فاندینگ.</i>"]
        if not rows:
            lines.append("هنوز داده قیمت کافی پس از سیگنال‌ها برای محاسبه عملکرد وجود ندارد.")
            return "\n".join(lines)
        wins = sum(1 for x in rows if x["move_pct"] > 0)
        lines.append("تعداد سیگنال‌های قابل ارزیابی: {} | موفق در جهت سیگنال: {} ({:.1f}%)".format(
            len(rows), wins, 100.0 * wins / len(rows)))
        lines.append("میانگین حرکت هم‌جهت: {:+.2f}%".format(mean(x["move_pct"] for x in rows)))
        for item in rows[:15]:
            marker = "🟢🟢" if item.get("direction") == "up" else "🔴🔴"
            lines.append("{} <code>{}</code> | حرکت هم‌جهت {:+.2f}% | قیمت فعلی {}".format(
                marker, item.get("symbol", ""), item["move_pct"], item["last_price"]))
        return "\n".join(lines)

    def run_once(self):
        prune_history=getattr(self.history,"prune_expired",None)
        if callable(prune_history):prune_history()
        now=time.monotonic()
        refresh=max(60,int(getattr(self.settings,"watchlist_refresh_seconds",300)))
        enrich=now-self._last_rest_enrichment>=refresh
        snapshots=self.market_engine.collect(enrich=enrich)
        if enrich:self._last_rest_enrichment=now
        self.stream.start([s.symbol for s in snapshots])
        # The first scan otherwise evaluates before the asynchronous socket has
        # delivered its initial trade/book snapshots.
        if not self._stream_startup_waited:
            deadline = time.monotonic() + 10.0
            while self.stream.status != "connected" and time.monotonic() < deadline:
                time.sleep(0.25)
            self._stream_startup_waited = True
        for snapshot in snapshots:
            self.stream.apply(snapshot)
            self._mark_trade_freshness(snapshot)
            for resolution,limit in (("30s",2400),("1m",1800),("5m",200),("15m",100)):
                prior=self.history.load_candles(snapshot.symbol,resolution,snapshot.timestamp_ms,limit)
                merged={c["time"]:c for c in prior}
                merged.update({c["time"]:c for c in snapshot.candles if c.get("resolution")==resolution})
                snapshot.candles=[c for c in snapshot.candles if c.get("resolution")!=resolution]
                snapshot.candles.extend({**c,"resolution":resolution} for c in merged.values())
            snapshot.candles.sort(key=lambda c:(c.get("resolution",""),c.get("time",0)))
        btc=next((s for s in snapshots if s.symbol in ("PF_XBTUSD","PI_XBTUSD")),None)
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
        btc_flow_result=self.flow.evaluate(btc) if btc else None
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
                         else self.flow.evaluate(snapshot))
            results=[activity_result,flow_result,
                self.derivatives.evaluate(snapshot,prior),self.gradual.evaluate(snapshot),self.risk.evaluate(snapshot)]
            event=self.risk.classify(snapshot,results)
            self.history.save(snapshot);self.history.save_event(event);events.append(event)
            print({"symbol":event.symbol,"direction":event.direction,"class":event.event_class,
                "activity":event.activity_score,"flow":event.flow_score,"risk":event.risk_score,
                "candidate":event.evidence.get("continuation_candidate"),
                "reasons":event.reasons},flush=True)
        # One global market ranking across all scanned Kraken Futures contracts.
        ranked=self.risk.rank_candidates(events)
        self._latest_hot=self.risk.rank_hot_watchlist(events, ranked, limit_per_direction=10)
        snapshot_by_symbol = {s.symbol: s for s in snapshots}
        rejection_counts=Counter()
        quality_counts=Counter()
        activity_status_counts=Counter()
        path_status_counts=Counter()
        for event in events:
            for item in event.evidence.get("candidate_rejection_diagnostics", []):
                rejection_counts[item.get("reason", "unknown")] += 1
            risk_values=(event.evidence.get("risk") or {}).get("values", {})
            quality_counts[risk_values.get("data_quality_gate", "unknown")] += 1
            activity_status=(event.evidence.get("activity") or {}).get("status", "unknown")
            activity_status_counts[activity_status] += 1
            path_status=(event.evidence.get("gradual_move") or {}).get("status", "unknown")
            path_status_counts[path_status] += 1
        print({"scan_health":{"contracts_scanned":len(events),"qualified_candidates":len(ranked),
            "data_quality":dict(quality_counts),"activity_status":dict(activity_status_counts),
            "price_path_status":dict(path_status_counts),
            "stream_status":self.stream.status,"stream_last_error":self.stream.last_error,
            "candidate_rejection_counts":dict(rejection_counts)}},flush=True)
        ranking_timestamp=events[0].timestamp_ms if events else int(time.time()*1000)
        if self.notifier.enabled:
            # Engine 1's early abnormal-behavior warning is separate from the
            # stricter Engine 6 discovery alert, with its own short cooldown.
            anomaly_cooldown_ms=max(0,int(getattr(self.settings,"telegram_anomaly_cooldown_seconds",900)))*1000
            anomaly_classes={"suspected_pump_dump","suspected_abrupt_move","early_anomaly","exhaustion_watch"}
            for event in events:
                if event.event_class not in anomaly_classes:
                    continue
                activity_values=(event.evidence.get("activity") or {}).get("values",{})
                if not any(isinstance(activity_values.get(k),(int,float)) and activity_values[k] >= threshold
                           for k,threshold in (("relative_volume",2.0),("relative_trade_count",2.0),
                                               ("relative_volume_30s",2.0),("relative_trade_count_30s",2.0))):
                    continue
                anomaly_key=f"anomaly:{event.event_class}"
                if not self.history.alert_due(event.symbol,anomaly_key,ranking_timestamp,anomaly_cooldown_ms):
                    continue
                try:
                    self.notifier.send_anomaly(event,ranking_timestamp)
                    self.history.record_alert_sent(event.symbol,anomaly_key,ranking_timestamp)
                    from datetime import datetime
                    from zoneinfo import ZoneInfo
                    self.history.save_alert_record({"timestamp_ms": ranking_timestamp, "time_tehran": datetime.fromtimestamp(ranking_timestamp / 1000, tz=ZoneInfo("Asia/Tehran")).strftime("%m-%d %H:%M:%S"), "kind": "هشدار غیرعادی", "symbol": event.symbol, "direction": event.direction})
                    print({"telegram_anomaly_alert":"sent","symbol":event.symbol,
                           "event_class":event.event_class},flush=True)
                except Exception as exc:
                    print({"telegram_anomaly_alert":"error","symbol":event.symbol,
                           "error":f"{type(exc).__name__}:{exc}"},flush=True)
            cooldown_ms=max(0,int(getattr(self.settings,"telegram_alert_cooldown_seconds",21600)))*1000
            for candidate in ranked:
                symbol=candidate.get("symbol");direction=candidate.get("direction")
                if not symbol or direction not in ("up","down"):
                    continue
                if not self.history.alert_due(symbol,direction,ranking_timestamp,cooldown_ms):
                    continue
                try:
                    self.notifier.send(candidate,ranking_timestamp)
                    self.history.record_alert_sent(symbol,direction,ranking_timestamp)
                    from datetime import datetime
                    from zoneinfo import ZoneInfo
                    self.history.save_alert_record({"timestamp_ms": ranking_timestamp, "time_tehran": datetime.fromtimestamp(ranking_timestamp / 1000, tz=ZoneInfo("Asia/Tehran")).strftime("%m-%d %H:%M:%S"), "kind": "سیگنال قوی", "symbol": symbol, "direction": direction, "score": candidate.get("ranking_score"), "entry_price": getattr(snapshot_by_symbol.get(symbol), "price", None)})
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
