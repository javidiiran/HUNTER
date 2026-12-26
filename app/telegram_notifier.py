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
            "keyboard": [[{"text": "هشدارهای ثبت شده"}, {"text": "۱۰ ارز برتر"}]],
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
