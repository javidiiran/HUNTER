"""Optional Telegram alert delivery for qualified scanner candidates."""
from datetime import datetime
from html import escape
from zoneinfo import ZoneInfo

import httpx


class TelegramNotifier:
    def __init__(self, bot_token="", chat_id="", client=None):
        self.bot_token = str(bot_token or "").strip()
        self.chat_id = str(chat_id or "").strip()
        self.enabled = bool(self.bot_token and self.chat_id)
        self.client = client or httpx.Client(timeout=12.0)

    @staticmethod
    def format_message(candidate, timestamp_ms):
        direction = candidate.get("direction", "unknown")
        direction_label = ("🟢🟢 PUMP / BUY" if direction == "up" else "🔴🔴 DUMP / SELL")
        local_time = datetime.fromtimestamp(
            int(timestamp_ms) / 1000, tz=ZoneInfo("Asia/Tehran")
        ).strftime("%Y-%m-%d %H:%M:%S")
        score = candidate.get("ranking_score")
        move = candidate.get("initial_move_pct")
        rank = candidate.get("directional_market_rank")
        horizon = candidate.get("best_observed_path_horizon") or "n/a"
        lines = [
            f"<b>{direction_label} candidate</b>",
            f"Symbol: <code>{escape(str(candidate.get('symbol', '')))}</code>",
            f"Evidence rank: <b>{score if score is not None else 'n/a'}/100</b>",
            f"Initial move: {move if move is not None else 'n/a'}%",
            f"Market rank: {rank if rank is not None else 'n/a'}",
            f"Observed path: {escape(str(horizon))}",
            f"Stage: {escape(str(candidate.get('candidate_stage', 'n/a')))}",
            f"Independent confirmations: {candidate.get('independent_confirmation_families', 'n/a')}",
            f"Activity score: {candidate.get('family_scores', {}).get('activity', 'n/a')}",
            f"Order-flow score: {candidate.get('family_scores', {}).get('order_flow', 'n/a')}",
            f"Price-path score: {candidate.get('family_scores', {}).get('price_path', 'n/a')}",
            f"BTC context: {escape(str(candidate.get('bitcoin_context', {}).get('basis', 'n/a')))}",
            f"Indicators: {escape(str(candidate.get('indicator_readings', {})))}",
            f"Time (Tehran): {local_time}",
            "<i>Heuristic research alert, not a calibrated probability or trade execution.</i>",
        ]
        return "\n".join(lines)

    def send(self, candidate, timestamp_ms):
        if not self.enabled:
            return False
        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        response = self.client.post(url, json={
            "chat_id": self.chat_id,
            "text": self.format_message(candidate, timestamp_ms),
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        })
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
        direction_label = {"up": "UP", "down": "DOWN", "undetermined": "UNCONFIRMED"}[direction]
        lines = [
            "<b>ABNORMAL MARKET BEHAVIOR</b>",
            f"Symbol: <code>{escape(str(event.symbol))}</code>",
            f"Event: <b>{escape(str(event.event_class))}</b>",
            f"Direction: <b>{direction_label}</b>",
            f"Relative volume (1m): {activity.get('relative_volume', 'n/a')}",
            f"Relative trades (1m): {activity.get('relative_trade_count', 'n/a')}",
            f"Relative volume (30s): {activity.get('relative_volume_30s', 'n/a')}",
            f"Taker imbalance: {flow.get('notional_imbalance', 'n/a')}",
            f"Reason: {escape(', '.join(str(x) for x in event.reasons))}",
            f"Time (Tehran): {local_time}",
            "<i>Early anomaly warning; not a confirmed signal or trade execution.</i>",
        ]
        response = self.client.post(
            f"https://api.telegram.org/bot{self.bot_token}/sendMessage",
            json={"chat_id": self.chat_id, "text": "\n".join(lines),
                  "parse_mode": "HTML", "disable_web_page_preview": True},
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
            "keyboard": [
                [{"text": "آخرین هشدارها"}, {"text": "۱۰ ارز داغ"}],
                [{"text": "وضعیت کاشف"}, {"text": "گزارش عملکرد سیگنال‌ها"}],
            ],
            "resize_keyboard": True,
            "is_persistent": True,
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
                  "disable_web_page_preview": True},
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
            f"https://api.telegram.org/bot{self.bot_token}/getUpdates",
            params=params,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or payload.get("ok") is not True:
            raise RuntimeError(f"Telegram updates rejected: {payload}")
        return payload.get("result", [])

    def close(self):
        if self.client:
            self.client.close()
