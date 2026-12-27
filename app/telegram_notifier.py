"""Persian Telegram reporting for qualified scanner candidates."""
from datetime import datetime
from html import escape
from zoneinfo import ZoneInfo

import httpx

TIMEFRAMES = (("5m", "۵د"), ("15m", "۱۵د"), ("30m", "۳۰د"), ("1h", "۱س"), ("4h", "۴س"), ("1d", "روز"))
DOTS = {"BULLISH": "🟢", "BEARISH": "🔴", "NEUTRAL": "🟡", None: "⚪"}
PERSIAN_KEYS = {
    "relative_volume": "حجم نسبی", "relative_trade_count": "تعداد معاملات نسبی",
    "taker_notional_imbalance": "عدم‌تعادل ارزش معاملات تیکر",
    "cvd_delta": "تغییر جریان تجمعی معاملات", "buy_notional": "ارزش خرید",
    "sell_notional": "ارزش فروش", "vpin_robust_z": "انحراف VPIN",
    "open_interest_change": "تغییر موقعیت‌های باز",
}
STAGE_LABELS = {
    "correction_recovery_continuation": "ادامه حرکت پس از اصلاح و بازیابی",
    "pre_move_pressure": "فشار پیش از حرکت اصلی",
    "developing_move": "حرکت در حال شکل‌گیری",
}
BTC_BASIS_LABELS = {
    "rolling_beta_correlation_and_btc_1h_return": "بتا و همبستگی متحرک همراه با بازده یک‌ساعته بیت‌کوین",
    "btc_multi_horizon_trend_fallback": "روند بیت‌کوین در چند بازه زمانی",
}
HORIZON_LABELS = {"3h": "۳ ساعت", "6h": "۶ ساعت", "12h": "۱۲ ساعت"}


def _fmt(value):
    return "ناموجود" if value is None else str(value)


class TelegramNotifier:
    def __init__(self, bot_token="", chat_id="", client=None):
        self.bot_token = str(bot_token or "").strip()
        self.chat_id = str(chat_id or "").strip()
        self.enabled = bool(self.bot_token and self.chat_id)
        self.client = client or httpx.Client(timeout=12.0)

    @staticmethod
    def _report_keyboard():
        return {
            "keyboard": [
                [{"text": "هشدارهای ثبت شده"}, {"text": "۱۰ ارز برتر"}],
                [{"text": "نتایج هشدارها"}, {"text": "عملکرد آستانه‌ها"}],
            ],
            "resize_keyboard": True,
            "is_persistent": True,
        }

    @staticmethod
    def _technical_lines(candidate):
        technical = candidate.get("technical_snapshot") or {}
        frames = technical.get("timeframes") or {}
        rating = "  ".join(f"{label}:{DOTS.get((frames.get(tf) or {}).get('rating'), '⚪')}"
                           for tf, label in TIMEFRAMES)
        macd = "  ".join(f"{label}:{DOTS.get((frames.get(tf) or {}).get('macd_direction'), '⚪')}"
                         for tf, label in TIMEFRAMES)
        return [
            f"رتبه‌بندی تکنیکال ALL [۵د، ۱۵د، ۳۰د، ۱س، ۴س، روز]: {rating}",
            f"مکدی [۵د، ۱۵د، ۳۰د، ۱س، ۴س، روز]: {macd}",
            "منبع داده تکنیکال: تریدینگ‌ویو" if technical.get("status") == "ok"
            else "اطلاعات تکنیکال این ارز در حال حاضر در دسترس نیست.",
        ]

    @staticmethod
    def _research_family_lines(candidate):
        families = candidate.get("research_families") or {}
        trade = families.get("1_trade_flow") or {}
        activity = families.get("2_abnormal_participation") or {}
        book = families.get("3_order_book_liquidity") or {}
        volatility = families.get("4_volatility_compression") or {}
        price = families.get("5_price_behavior") or {}
        market = families.get("6_btc_and_derivatives_context") or {}
        btc = market.get("btc") or {}
        deriv = market.get("derivatives") or {}
        aligned = price.get("aligned_horizons") or {}
        aligned_labels = "،".join(aligned.keys()) if aligned else "ندارد/ناموجود"
        recent_size = activity.get("median_recent_trade_notional")
        baseline_size = activity.get("median_trade_notional_own_baseline")
        size_ratio = recent_size / baseline_size if isinstance(recent_size, (int, float)) and isinstance(baseline_size, (int, float)) and baseline_size else None
        return [
            "<b>آستانه‌های عددی فعال برای همین نماد</b>",
            f"جریان تیکر: Z هم‌جهت ≥ {_fmt(trade.get('threshold_aligned_robust_z'))} و عدم‌تعادل علامت‌دار > 0",
            f"مشارکت ۳۰ثانیه/۱ساعت: حجم-Z ≥ {_fmt(activity.get('volume_threshold_z'))}، تعداد معاملات-Z ≥ {_fmt(activity.get('trade_count_threshold_z'))}، Rush-Z ≥ {_fmt(activity.get('rush_volume_threshold_z'))}",
            "دفتر سفارش: OFI و عدم‌تعادل عمق هم‌جهت > 0؛ کاهش عمق سمت مقابل < 0",
            "فشردگی: نسبت نوسان به میانه ۷ ساعت قبل ≤ 1؛ رفتار قیمت: بازده و ماندگاری هم‌جهت > 0",
            "BTC، OI و Funding فقط زمینه‌ای‌اند و آستانه مستقل رد/قبول ندارند.",
            "<b>شش خانواده شاخص پژوهشی</b>",
            f"۱ جریان معاملات: CVD-Z={_fmt(trade.get('cvd_imbalance_robust_z'))} | نسبت خرید/فروش-Z={_fmt(trade.get('buy_sell_ratio_robust_z'))} | عدم‌تعادل={_fmt(trade.get('directional_notional_imbalance'))}",
            f"۲ مشارکت غیرعادی: حجم-Z={_fmt(activity.get('volume_z'))} | معاملات-Z={_fmt(activity.get('trade_count_z'))} | Rush-Z={_fmt(activity.get('rush_volume_z'))} | نسبت اندازه معامله={_fmt(size_ratio)}",
            f"   شتاب حجم/تعداد={_fmt(activity.get('volume_acceleration_ratio'))}/{_fmt(activity.get('trade_count_acceleration_ratio'))} | فاصله معاملات (ثانیه)={_fmt(activity.get('intertrade_seconds_median'))}",
            f"۳ دفتر سفارش: OFI هم‌جهت={_fmt(book.get('direction_aligned_ofi'))} | عدم‌تعادل عمق={_fmt(book.get('order_book_imbalance'))} | تغییر عمق مقابل={_fmt(book.get('opposing_depth_change_fraction'))} | اسپرد={_fmt(book.get('spread_fraction'))}",
            f"۴ فشردگی/نوسان: نسبت نوسان به ۷ ساعت قبل={_fmt(volatility.get('compression_ratio_to_prior_7h_median'))} | فشردگی={_fmt(volatility.get('below_prior_7h_median'))}",
            f"۵ رفتار قیمت: افق‌های هم‌جهت={escape(aligned_labels)} | تأیید مسیر={_fmt(price.get('directional_confirmation'))}",
            f"۶ BTC/مشتقات: روند BTC={escape(str(btc.get('trend') or 'ناموجود'))} | بازده ۱س={_fmt(btc.get('return_1h'))} | بتا={_fmt(btc.get('beta_12h'))} | OI ۵د={_fmt(deriv.get('open_interest_change_5m'))} | Funding={_fmt(deriv.get('funding_rate'))} | سهم لیکوییدیشن هم‌جهت={_fmt(deriv.get('direction_aligned_liquidation_share'))}",
            "   ارزش بازار و داده شبکه‌های اجتماعی: ناموجود (منبع به اسکنر متصل نیست)",
        ]

    @staticmethod
    def _engine_report_lines(candidate):
        reports = candidate.get("engine_reports") or {}
        data = reports.get("data_collection") or {}
        discovery = reports.get("coin_discovery") or {}
        if not reports:
            return []
        gate_labels = {
            "usable": "قابل استفاده", "degraded": "ناقص", "blocked": "مسدود",
            "unknown": "نامشخص",
        }
        discovery_labels = {
            "qualified": "تأییدشده برای هشدار",
            "monitoring": "انتخاب‌شده برای پایش؛ هنوز واجد هشدار نیست",
            "rejected": "ردشده",
            "unknown": "نامشخص",
        }
        reasons = discovery.get("rejection_reasons") or []
        reason_text = "، ".join(str(x) for x in reasons[:3]) or discovery.get("reason") or "بدون علت رد ثبت‌شده"
        return [
            "<b>گزارش دو موتور برای همین ارز</b>",
            "موتور اول — جمع‌آوری داده: کیفیت {} | فعالیت {} | جریان معاملات {} | مشتقات {} | مسیر قیمت {}".format(
                gate_labels.get(data.get("data_quality_gate"), "نامشخص"),
                _fmt(data.get("activity_status")), _fmt(data.get("flow_status")),
                _fmt(data.get("derivatives_status")), _fmt(data.get("price_path_status"))),
            "موتور دوم — کاشف: {} | امتیاز شواهد {} | تأیید مستقل {} | پوشش {}".format(
                discovery_labels.get(discovery.get("status"), "نامشخص"),
                _fmt(discovery.get("score")), _fmt(discovery.get("independent_confirmations")),
                _fmt(discovery.get("evidence_coverage"))),
            "وضعیت/علت موتور کاشف: {}".format(escape(str(reason_text))),
        ]

    @staticmethod
    def format_message(candidate, timestamp_ms):
        direction = candidate.get("direction", "unknown")
        direction_label = "🟢🟢 پامپ / خرید" if direction == "up" else "🔴🔴 دامپ / فروش"
        local_time = datetime.fromtimestamp(
            int(timestamp_ms) / 1000, tz=ZoneInfo("Asia/Tehran")
        ).strftime("%Y-%m-%d %H:%M:%S")
        score = candidate.get("ranking_score")
        move = candidate.get("initial_move_pct")
        rank = candidate.get("directional_market_rank")
        horizon = HORIZON_LABELS.get(candidate.get("best_observed_path_horizon"), "نامشخص")
        confirmations = candidate.get("independent_confirmation_families")
        family = candidate.get("family_scores") or {}
        indicators = candidate.get("indicator_readings") or {}
        indicator_lines = [f"{PERSIAN_KEYS.get(key, key)}: {_fmt(value)}"
                           for key, value in indicators.items()]
        capability = candidate.get("move_capacity_profile") or {}
        directional_capacity = (capability.get("directions") or {}).get(direction, {})
        capacity_score = candidate.get("move_capacity_score")
        capacity_lines = []
        if isinstance(capacity_score, (int, float)) and directional_capacity:
            p90 = directional_capacity.get("p90_excursion")
            hit_rate = directional_capacity.get("target_hit_rate")
            capacity_lines.append(
                f"ظرفیت تاریخی حرکت ۱۲ساعته: {float(capacity_score) * 100:.1f}/۱۰۰"
            )
            if isinstance(p90, (int, float)):
                capacity_lines.append(f"صدک ۹۰ حرکت مساعد تاریخی: {float(p90) * 100:.2f}٪")
            if isinstance(hit_rate, (int, float)):
                capacity_lines.append(f"نرخ تاریخی لمس هدف ۱۰٪: {float(hit_rate) * 100:.2f}٪")
        lines = [
            f"<b>{direction_label}</b>",
            f"ارز: <code>{escape(str(candidate.get('symbol', '')))}</code>",
            f"امتیاز شواهد: <b>{_fmt(score)}/۱۰۰</b>",
            f"حرکت اولیه: {_fmt(move)}٪",
            f"رتبه در جهت حرکت: {_fmt(rank)}",
            f"بازه مسیر مشاهده‌شده: {escape(str(horizon))}",
            f"مرحله حرکت: {STAGE_LABELS.get(candidate.get('candidate_stage'), 'نامشخص')}",
            f"تعداد خانواده‌های مستقل تأییدکننده: {_fmt(confirmations)}",
            f"امتیاز فعالیت بازار: {_fmt(family.get('activity'))}",
            f"امتیاز جریان سفارش: {_fmt(family.get('order_flow'))}",
            f"امتیاز مسیر قیمت: {_fmt(family.get('price_path'))}",
            *capacity_lines,
            *TelegramNotifier._engine_report_lines(candidate),
            *TelegramNotifier._research_family_lines(candidate),
            f"وضعیت بیت‌کوین: {BTC_BASIS_LABELS.get((candidate.get('bitcoin_context') or {}).get('basis'), 'اطلاعات کافی در دسترس نیست')}",
            *indicator_lines,
            *TelegramNotifier._technical_lines(candidate),
            f"زمان تهران: {local_time}",
            "<i>این هشدار بر پایه شواهد آماری است؛ احتمال کالیبره‌شده یا دستور اجرای معامله نیست.</i>",
        ]
        return "\n".join(lines)

    def send(self, candidate, timestamp_ms):
        if not self.enabled:
            return False
        response = self.client.post(
            f"https://api.telegram.org/bot{self.bot_token}/sendMessage",
            json={"chat_id": self.chat_id, "text": self.format_message(candidate, timestamp_ms),
                  "parse_mode": "HTML", "disable_web_page_preview": True,
                  "reply_markup": self._report_keyboard()},
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or payload.get("ok") is not True:
            raise RuntimeError(f"Telegram rejected alert: {payload}")
        return True

    def send_anomaly(self, event, timestamp_ms):
        if not self.enabled:
            return False
        activity = (event.evidence.get("activity") or {}).get("values", {})
        flow = (event.evidence.get("order_flow") or {}).get("values", {})
        local_time = datetime.fromtimestamp(
            int(timestamp_ms) / 1000, tz=ZoneInfo("Asia/Tehran")
        ).strftime("%Y-%m-%d %H:%M:%S")
        direction = event.direction if event.direction in ("up", "down") else "undetermined"
        direction_label = {"up": "صعودی", "down": "نزولی", "undetermined": "تأییدنشده"}[direction]
        event_labels = {
            "suspected_pump_dump": "احتمال پامپ یا دامپ", "suspected_abrupt_move": "حرکت ناگهانی مشکوک",
            "early_anomaly": "ناهنجاری اولیه", "exhaustion_watch": "احتمال خستگی حرکت",
        }
        lines = [
            "<b>هشدار رفتار غیرعادی بازار</b>",
            f"ارز: <code>{escape(str(event.symbol))}</code>",
            f"نوع رویداد: <b>{event_labels.get(event.event_class, 'رویداد تحت بررسی')}</b>",
            f"جهت: <b>{direction_label}</b>",
            f"حجم نسبی (۱ دقیقه): {_fmt(activity.get('relative_volume'))}",
            f"تعداد معاملات نسبی (۱ دقیقه): {_fmt(activity.get('relative_trade_count'))}",
            f"حجم نسبی (۳۰ ثانیه): {_fmt(activity.get('relative_volume_30s'))}",
            f"عدم‌تعادل ارزش معاملات تیکر: {_fmt(flow.get('notional_imbalance'))}",
            f"دلایل: {escape('، '.join(str(x) for x in event.reasons))}",
            f"زمان تهران: {local_time}",
            "<i>این هشدار اولیه است و به‌تنهایی سیگنال قطعی یا دستور معامله نیست.</i>",
        ]
        response = self.client.post(
            f"https://api.telegram.org/bot{self.bot_token}/sendMessage",
            json={"chat_id": self.chat_id, "text": "\n".join(lines),
                  "parse_mode": "HTML", "disable_web_page_preview": True,
                  "reply_markup": self._report_keyboard()},
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or payload.get("ok") is not True:
            raise RuntimeError(f"Telegram rejected anomaly alert: {payload}")
        return True

    def send_menu(self):
        if not self.enabled:
            return False
        keyboard = {
            "keyboard": [[{"text": "هشدارهای ثبت شده"}, {"text": "۱۰ ارز برتر"}]],
            "resize_keyboard": True, "is_persistent": True,
        }
        response = self.client.post(
            f"https://api.telegram.org/bot{self.bot_token}/sendMessage",
            json={"chat_id": self.chat_id, "text": "گزارش‌های اسکنر XAUT Direction",
                  "reply_markup": keyboard},
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or payload.get("ok") is not True:
            raise RuntimeError(f"Telegram menu rejected: {payload}")
        return True

    def send_report(self, text):
        if not self.enabled:
            return False
        response = self.client.post(
            f"https://api.telegram.org/bot{self.bot_token}/sendMessage",
            json={"chat_id": self.chat_id, "text": text, "parse_mode": "HTML",
                  "disable_web_page_preview": True, "reply_markup": self._report_keyboard()},
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or payload.get("ok") is not True:
            raise RuntimeError(f"Telegram report rejected: {payload}")
        return True

    def get_updates(self, offset=None):
        if not self.enabled:
            return []
        params = {"timeout": 0, "allowed_updates": ["message"]}
        if offset is not None:
            params["offset"] = int(offset)
        response = self.client.get(
            f"https://api.telegram.org/bot{self.bot_token}/getUpdates", params=params,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or payload.get("ok") is not True:
            raise RuntimeError(f"Telegram updates rejected: {payload}")
        return payload.get("result", [])

    def close(self):
        if self.client:
            self.client.close()
