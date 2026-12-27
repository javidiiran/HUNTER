"""Engine 4: multi-window OI/funding context and public liquidation flow."""
from app.models import EngineResult


class DerivativesEngine:
    def __init__(self, change_threshold=0.02):
        self.change_threshold = float(change_threshold)

    @staticmethod
    def _change(current, history, field, now_ms, window_ms, fractional=True):
        if current is None:
            return None
        # Use the closest observation at or before the target horizon, but
        # reject references that are themselves stale. The history is sampled
        # about once per minute; two minutes of scheduling tolerance is enough.
        target_ms = int(now_ms) - int(window_ms)
        max_reference_lag_ms = 120_000
        eligible = [
            row for row in history
            if row.get(field) is not None
            and isinstance(row.get("timestamp_ms"), (int, float))
            and target_ms - max_reference_lag_ms <= int(row["timestamp_ms"]) <= target_ms
        ]
        if not eligible:
            return None
        reference = max(eligible, key=lambda row: row["timestamp_ms"])
        old = float(reference[field])
        difference = float(current) - old
        return difference / old if fractional and old > 0 else (
            None if fractional else difference
        )

    def evaluate(self, snapshot, history=None):
        history = history or []
        oi_rows = [x for x in history if x.get("open_interest") is not None]
        funding_rows = [x for x in history if x.get("funding_rate") is not None]
        windows = {"5m": 300000, "15m": 900000, "1h": 3600000}
        oi_changes = {
            label: self._change(snapshot.open_interest, oi_rows, "open_interest",
                                snapshot.timestamp_ms, duration)
            for label, duration in windows.items()
        }
        funding_changes = {
            label: self._change(snapshot.funding_rate, funding_rows, "funding_rate",
                                snapshot.timestamp_ms, duration, fractional=False)
            for label, duration in windows.items()
        }
        # Compatibility fields must never substitute an arbitrary recent sample
        # for a named five-minute measurement.
        oi_change = oi_changes["5m"]
        funding_change = funding_changes["5m"]

        liq_buy = liq_sell = 0.0
        have_liq = False
        for trade in snapshot.trades or []:
            if str(trade.get("type", "")).lower() != "liquidation":
                continue
            try:
                value = float(trade["qty"]) * float(trade["price"])
            except (KeyError, TypeError, ValueError):
                continue
            if value <= 0:
                continue
            have_liq = True
            if str(trade.get("side", "")).lower() == "buy":
                liq_buy += value
            elif str(trade.get("side", "")).lower() == "sell":
                liq_sell += value

        oi_state = "unknown"
        if oi_change is not None:
            oi_state = ("expanding" if oi_change > self.change_threshold
                        else "contracting" if oi_change < -self.change_threshold else "stable")
        funding_state = "unknown" if snapshot.funding_rate is None else (
            "crowded_long_positive" if snapshot.funding_rate > 0 else
            "crowded_short_negative" if snapshot.funding_rate < 0 else "near_zero"
        )
        return EngineResult(
            "derivatives", snapshot.symbol, snapshot.timestamp_ms,
            "ready" if oi_change is not None or have_liq else "partial",
            {
                "open_interest": snapshot.open_interest,
                "open_interest_change_fraction": oi_change,
                "open_interest_change_5m": oi_changes["5m"],
                "open_interest_change_15m": oi_changes["15m"],
                "open_interest_change_1h": oi_changes["1h"],
                "funding_rate": snapshot.funding_rate,
                "funding_rate_change": funding_change,
                "funding_rate_change_5m": funding_changes["5m"],
                "funding_rate_change_15m": funding_changes["15m"],
                "funding_rate_change_1h": funding_changes["1h"],
                "oi_state": oi_state, "funding_state": funding_state,
                "liquidation_buy_notional": liq_buy if have_liq else None,
                "liquidation_sell_notional": liq_sell if have_liq else None,
                "history_samples_oi": len(oi_rows), "history_samples_funding": len(funding_rows),
            },
            [
                "OI expansion is not inherently bullish or bearish; interpret with signed trade flow.",
                "Funding extremes must be calibrated against contract history.",
                "Multi-window changes are null until a timestamped reference observation exists.",
            ],
        )
