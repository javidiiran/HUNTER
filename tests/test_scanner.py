import unittest
import pandas as pd

from scanner import crossed_up, crossed_down, rank_candidates


class Trigger15mHistoryTests(unittest.TestCase):
    def _run(self, side, values, open_last=False):
        from unittest.mock import patch
        from scanner import trigger_15m
        count = len(values) + (1 if open_last else 0)
        index = pd.date_range("2026-01-01T00:00:00Z", periods=count, freq="15min")
        frame = pd.DataFrame({"close": [100.0] * count}, index=index)
        hist = list(values) + ([999.0] if open_last else [])
        calculated = pd.DataFrame({"macd_hist": hist}, index=index)
        now = index[-1] + pd.Timedelta(minutes=5 if open_last else 15)
        with patch("scanner.macd_histogram_only", side_effect=lambda closed: calculated.loc[closed.index]):
            return trigger_15m(frame, side, now=now)

    def test_buy_v_and_sell_inverted_v(self):
        self.assertEqual(self._run("BUY", [0.8, 0.4, 0.1, 0.3, 0.6, 0.9]),
                         "2026-01-01T01:15:00+00:00")
        self.assertEqual(self._run("SELL", [0.1, 0.4, 0.8, 0.6, 0.3, 0.1]),
                         "2026-01-01T01:15:00+00:00")

    def test_zero_axis_is_irrelevant_including_crossing(self):
        self.assertIsNotNone(self._run("BUY", [0.3, 0.1, -0.2, -0.1, 0.2, 0.4]))
        self.assertIsNotNone(self._run("SELL", [-0.3, -0.1, 0.2, 0.1, -0.2, -0.4]))

    def test_open_latest_candle_is_ignored(self):
        result = self._run("BUY", [0.8, 0.4, 0.1, 0.3, 0.6, 0.9], open_last=True)
        self.assertEqual(result, "2026-01-01T01:15:00+00:00")

    def test_monotonic_histogram_does_not_form_a_v(self):
        self.assertIsNone(self._run("BUY", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]))


class ListenerStateMergeTests(unittest.TestCase):
    def test_archive_clear_preserves_latest_scanner_state_and_dedup_keys(self):
        from telegram_listener import merge_cleared_state
        current = {
            "active_setups": {"PF_NEW": {"side": "BUY"}},
            "saved_signals": [{"signal_key": "new-signal"}],
            "sent_signal_keys": ["old-key", "new-key"],
            "telegram_offset": 75,
        }
        requested = {
            "active_setups": {},
            "saved_signals": [],
            "saved_signals_cleared_at": "2026-12-28T10:00:00+00:00",
            "sent_signal_keys": ["old-key"],
        }
        merged = merge_cleared_state(current, requested)
        self.assertEqual(merged["active_setups"], current["active_setups"])
        self.assertEqual(merged["saved_signals"], [])
        self.assertEqual(merged["sent_signal_keys"], ["new-key", "old-key"])
        self.assertEqual(merged["telegram_offset"], 75)
        self.assertEqual(merged["saved_signals_cleared_at"], requested["saved_signals_cleared_at"])


class SMCFreshBreakoutTests(unittest.TestCase):
    def test_only_latest_closed_candle_can_be_a_fresh_first_breakout(self):
        from smc_breakout import Candle, OrderBlock, first_post_creation_breakout
        block = OrderBlock(bar_high=101.0, bar_low=99.0, bias=1,
                           source_index=0, created_index=0)
        candles = [
            Candle(1, 100, 101, 99, 100),
            Candle(2, 101, 103, 100, 102),
            Candle(3, 102, 104, 101, 103),
        ]
        self.assertIsNone(first_post_creation_breakout(block, candles))
        self.assertEqual(first_post_creation_breakout(block, candles[:2]), (1, "BUY"))

    def test_sell_first_breakout_on_latest_closed_candle_is_fresh(self):
        from smc_breakout import Candle, OrderBlock, first_post_creation_breakout
        block = OrderBlock(bar_high=101.0, bar_low=99.0, bias=-1,
                           source_index=0, created_index=0)
        candles = [
            Candle(1, 100, 101, 99, 100),
            Candle(2, 100, 100, 97, 98),
        ]
        self.assertEqual(first_post_creation_breakout(block, candles), (1, "SELL"))


class CrossTests(unittest.TestCase):
    def test_up(self):
        self.assertTrue(crossed_up(pd.Series([20, 31]), pd.Series([25, 25]), 1))

    def test_down(self):
        self.assertTrue(crossed_down(pd.Series([31, 20]), pd.Series([25, 25]), 1))

    def test_no_false_up(self):
        self.assertFalse(crossed_up(pd.Series([30, 31]), pd.Series([25, 25]), 1))

    def test_rank_by_equal_weight_scores_and_limit_ten(self):
        rows = [
            {"symbol": f"PF_{i}", "side": "BUY", "rsi_value": 55.0, "rsi_signal": 50.0, "rank_score": float(i + 1),
             "distance_from_24h_extreme_pct": float(15 - i)}
            for i in range(15)
        ]
        ranked = rank_candidates([{**x, "macd_value": 0.6 if x["side"] == "BUY" else 0.4, "macd_signal": 0.4 if x["side"] == "BUY" else 0.6, "macd_hist_slope": 0.1 if x["side"] == "BUY" else -0.1} for x in rows], 10)
        self.assertEqual(len(ranked), 10)
        self.assertEqual(ranked[0]["symbol"], "PF_14")
        self.assertEqual(ranked[-1]["symbol"], "PF_5")
        self.assertAlmostEqual(ranked[0]["average_score"], 75.0)

    def test_buy_proximity_uses_distance_from_24h_low(self):
        rows = [
            {"symbol": "PF_NEAR", "side": "BUY", "rsi_value": 55.0, "rsi_signal": 50.0, "rank_score": 1.0, "distance_from_24h_extreme_pct": 0.2},
            {"symbol": "PF_FAR", "side": "BUY", "rsi_value": 55.0, "rsi_signal": 50.0, "rank_score": 1.0, "distance_from_24h_extreme_pct": 2.0},
        ]
        ranked = rank_candidates([{**x, "macd_value": 0.6 if x["side"] == "BUY" else 0.4, "macd_signal": 0.4 if x["side"] == "BUY" else 0.6, "macd_hist_slope": 0.1 if x["side"] == "BUY" else -0.1} for x in rows])
        scores = {x["symbol"]: x["proximity_score"] for x in ranked}
        self.assertGreater(scores["PF_NEAR"], scores["PF_FAR"])

    def test_sell_proximity_uses_distance_from_24h_high(self):
        rows = [
            {"symbol": "PF_NEAR_HIGH", "side": "SELL", "rsi_value": 45.0, "rsi_signal": 50.0, "rank_score": 1.0, "distance_from_24h_extreme_pct": 0.2},
            {"symbol": "PF_FAR_HIGH", "side": "SELL", "rsi_value": 45.0, "rsi_signal": 50.0, "rank_score": 1.0, "distance_from_24h_extreme_pct": 2.0},
        ]
        ranked = rank_candidates([{**x, "macd_value": 0.6 if x["side"] == "BUY" else 0.4, "macd_signal": 0.4 if x["side"] == "BUY" else 0.6, "macd_hist_slope": 0.1 if x["side"] == "BUY" else -0.1} for x in rows])
        scores = {x["symbol"]: x["proximity_score"] for x in ranked}
        self.assertGreater(scores["PF_NEAR_HIGH"], scores["PF_FAR_HIGH"])

    def test_sell_more_negative_logreg_slope_gets_higher_directional_score(self):
        rows = [
            {"symbol": "PF_WEAK_SELL", "side": "SELL", "rsi_value": 45.0, "rsi_signal": 50.0, "rank_score": 0.2, "logreg_slope_pct": -0.2, "distance_from_24h_extreme_pct": 1.0},
            {"symbol": "PF_STRONG_SELL", "side": "SELL", "rsi_value": 45.0, "rsi_signal": 50.0, "rank_score": 1.2, "logreg_slope_pct": -1.2, "distance_from_24h_extreme_pct": 1.0},
        ]
        ranked = rank_candidates([{**x, "macd_value": 0.6 if x["side"] == "BUY" else 0.4, "macd_signal": 0.4 if x["side"] == "BUY" else 0.6, "macd_hist_slope": 0.1 if x["side"] == "BUY" else -0.1} for x in rows])
        scores = {x["symbol"]: x["slope_score"] for x in ranked}
        self.assertGreater(scores["PF_STRONG_SELL"], scores["PF_WEAK_SELL"])

    def test_buy_more_positive_logreg_slope_gets_higher_directional_score(self):
        rows = [
            {"symbol": "PF_WEAK_BUY", "side": "BUY", "rsi_value": 55.0, "rsi_signal": 50.0, "rank_score": 0.2, "logreg_slope_pct": 0.2, "distance_from_24h_extreme_pct": 1.0},
            {"symbol": "PF_STRONG_BUY", "side": "BUY", "rsi_value": 55.0, "rsi_signal": 50.0, "rank_score": 1.2, "logreg_slope_pct": 1.2, "distance_from_24h_extreme_pct": 1.0},
        ]
        ranked = rank_candidates([{**x, "macd_value": 0.6 if x["side"] == "BUY" else 0.4, "macd_signal": 0.4 if x["side"] == "BUY" else 0.6, "macd_hist_slope": 0.1 if x["side"] == "BUY" else -0.1} for x in rows])
        scores = {x["symbol"]: x["slope_score"] for x in ranked}
        self.assertGreater(scores["PF_STRONG_BUY"], scores["PF_WEAK_BUY"])

    def test_rank_uses_equal_weight_for_proximity_and_slope(self):
        rows = [
            {"symbol": "PF_A", "side": "BUY", "rsi_value": 55.0, "rsi_signal": 50.0, "rank_score": 1.0, "distance_from_24h_extreme_pct": 0.0},
            {"symbol": "PF_B", "side": "SELL", "rsi_value": 45.0, "rsi_signal": 50.0, "rank_score": 2.0, "distance_from_24h_extreme_pct": 1.0},
            {"symbol": "PF_C", "side": "BUY", "rsi_value": 55.0, "rsi_signal": 50.0, "rank_score": 3.0, "distance_from_24h_extreme_pct": 2.0},
            {"symbol": "PF_D", "side": "SELL", "rsi_value": 45.0, "rsi_signal": 50.0, "rank_score": 4.0, "distance_from_24h_extreme_pct": 3.0},
        ]
        ranked = rank_candidates([{**x, "macd_value": 0.6 if x["side"] == "BUY" else 0.4, "macd_signal": 0.4 if x["side"] == "BUY" else 0.6, "macd_hist_slope": 0.1 if x["side"] == "BUY" else -0.1} for x in rows])
        self.assertTrue(all(abs(x["average_score"] - (x["proximity_score"] * 0.5 + 15.0 + 10.0)) < 1e-9 for x in ranked))

    def test_rank_uses_50_30_20_proximity_er_adx_weights(self):
        rows = [
            {"symbol": "PF_A", "side": "BUY", "rsi_value": 55.0, "rsi_signal": 50.0,
             "rank_score": 1.0, "distance_from_24h_extreme_pct": 0.2, "er_1h": 0.2, "adx_1h": 10.0},
            {"symbol": "PF_B", "side": "BUY", "rsi_value": 55.0, "rsi_signal": 50.0,
             "rank_score": 1.0, "distance_from_24h_extreme_pct": 1.0, "er_1h": 0.8, "adx_1h": 40.0},
        ]
        ranked = rank_candidates([
            {**x, "macd_value": 0.6, "macd_signal": 0.4, "macd_hist_slope": 0.1}
            for x in rows
        ])
        scores = {x["symbol"]: x for x in ranked}
        self.assertAlmostEqual(scores["PF_A"]["average_score"], 50.0)
        self.assertAlmostEqual(scores["PF_B"]["average_score"], 50.0)
        self.assertEqual(scores["PF_A"]["er_score"], 0.0)
        self.assertEqual(scores["PF_B"]["er_score"], 100.0)
        self.assertEqual(scores["PF_A"]["adx_score"], 0.0)
        self.assertEqual(scores["PF_B"]["adx_score"], 100.0)

    def test_entry_is_blocked_without_touching_the_fixed_box_even_in_first_hours(self):
        from scanner import update_active_setups, entry_zone_allowed
        now = pd.Timestamp("2026-01-01T12:00:00Z")
        state = {"active_setups": {"PF_TEST": {
            "side": "BUY", "rsi_value": 55.0, "rsi_signal": 50.0, "identity": "BUY:r",
            "box_created_at": (now - pd.Timedelta(hours=2)).isoformat(),
            "zone_low": 99.0, "zone_high": 101.0,
        }}}
        setup = update_active_setups(state, None, "PF_TEST", 110.0, 1.0, now=now)
        self.assertTrue(setup["eligible"])
        self.assertFalse(setup["in_zone"])
        self.assertFalse(entry_zone_allowed(setup, 100.0, now))

    def test_box_touch_controls_eligibility_state_but_box_remains_listed(self):
        from scanner import update_active_setups
        now = pd.Timestamp("2026-01-01T12:00:00Z")
        base = {
            "side": "SELL", "rsi_value": 45.0, "rsi_signal": 50.0, "identity": "SELL:r",
            "box_created_at": (now - pd.Timedelta(hours=4)).isoformat(),
            "zone_low": 109.0, "zone_high": 111.0,
        }
        state = {"active_setups": {"PF_TEST": dict(base)}}
        outside = update_active_setups(state, None, "PF_TEST", 100.0, -1.0, now=now)
        self.assertTrue(outside["eligible"])
        self.assertFalse(outside["in_zone"])
        state["active_setups"]["PF_TEST"] = dict(base)
        inside = update_active_setups(state, None, "PF_TEST", 110.0, -1.0, now=now)
        self.assertTrue(inside["in_zone"])
        self.assertTrue(inside["signal_valid"])

    def test_entry_requires_current_and_entry_price_inside_box_at_any_time(self):
        from scanner import entry_zone_allowed
        now = pd.Timestamp("2026-01-01T12:00:00Z")
        candidate = {
            "box_created_at": (now - pd.Timedelta(hours=4)).isoformat(),
            "zone_low": 99.0, "zone_high": 101.0, "last_price": 100.0,
        }
        self.assertTrue(entry_zone_allowed(candidate, 100.5, now))
        self.assertFalse(entry_zone_allowed(candidate, 102.0, now))
        candidate["last_price"] = 102.0
        self.assertFalse(entry_zone_allowed(candidate, 100.5, now))

    def test_entry_window_is_24h_from_box_creation_without_rsi_recross(self):
        from scanner import entry_zone_allowed
        now = pd.Timestamp("2026-01-01T12:00:00Z")
        active = {
            "box_created_at": (now - pd.Timedelta(hours=23, minutes=59)).isoformat(),
            "zone_low": 99.0, "zone_high": 101.0, "last_price": 100.0,
        }
        self.assertTrue(entry_zone_allowed(active, 100.0, now))
        expired = dict(active, box_created_at=(now - pd.Timedelta(hours=24)).isoformat())
        self.assertFalse(entry_zone_allowed(expired, 100.0, now))

    def test_entry_rejects_missing_or_invalid_box_creation_time(self):
        from scanner import entry_zone_allowed
        candidate = {"zone_low": 99.0, "zone_high": 101.0, "last_price": 100.0}
        now = pd.Timestamp("2026-01-01T12:00:00Z")
        self.assertFalse(entry_zone_allowed(candidate, 100.0, now))
        candidate["box_created_at"] = "not-a-timestamp"
        self.assertFalse(entry_zone_allowed(candidate, 100.0, now))

    def test_setup_and_box_expire_after_34_hours(self):
        from scanner import update_active_setups
        now = pd.Timestamp("2026-01-02T12:00:00Z")
        state = {"active_setups": {"PF_TEST": {
            "side": "BUY", "rsi_value": 55.0, "rsi_signal": 50.0, "identity": "BUY:r",
            "box_created_at": (now - pd.Timedelta(hours=34)).isoformat(),
            "zone_low": 99.0, "zone_high": 101.0,
        }}}
        self.assertIsNone(update_active_setups(state, None, "PF_TEST", 100.0, 1.0, now=now))
        self.assertNotIn("PF_TEST", state["active_setups"])

    def test_missing_box_does_not_make_setup_eligible(self):
        from scanner import update_active_setups
        now = pd.Timestamp("2026-01-01T12:00:00Z")
        state = {"active_setups": {"PF_TEST": {
            "side": "BUY", "rsi_value": 55.0, "rsi_signal": 50.0, "identity": "BUY:r",
            "box_created_at": (now - pd.Timedelta(minutes=40)).isoformat(),
        }}}
        setup = update_active_setups(state, None, "PF_TEST", 100.0, 1.0, now=now)
        self.assertFalse(setup["eligible"])
        self.assertFalse(setup["signal_valid"])

    def test_same_cross_can_attach_its_first_valid_box_later_without_replacing_one(self):
        from scanner import update_active_setups
        now = pd.Timestamp("2026-12-28T12:00:00Z")
        state = {"active_setups": {
            "PF_TESTUSD": {
                "side": "BUY", "rsi_cross": "2026-12-28T10:00:00+00:00",
                "setup_time": "2026-12-28T10:00:00+00:00",
                "identity": "BUY:2026-12-28T10:00:00+00:00",
                "box_created_at": "2026-12-28T10:00:00+00:00",
                "zone_low": None, "zone_high": None,
            }
        }}
        detected = {
            "side": "BUY", "rsi_cross": "2026-12-28T10:00:00+00:00",
            "setup_time": "2026-12-28T10:00:00+00:00",
            "zone_low": 98.0, "zone_high": 99.0, "zone_level": 98.5,
            "zone_source": "last_10x1h_support",
            "zone_created_at": "2026-12-28T12:00:00+00:00",
        }
        result = update_active_setups(
            state, detected, "PF_TESTUSD", 98.5, 0.2, now=now
        )
        self.assertEqual((result["zone_low"], result["zone_high"]), (98.0, 99.0))
        self.assertEqual(result["box_created_at"], detected["zone_created_at"])
        detected["zone_low"], detected["zone_high"] = 97.0, 98.0
        again = update_active_setups(
            state, detected, "PF_TESTUSD", 97.5, 0.2, now=now + pd.Timedelta(minutes=1)
        )
        self.assertEqual((again["zone_low"], again["zone_high"]), (98.0, 99.0))


    def test_fixed_box_stays_in_memory_through_logreg_reversal_until_34h_expiry(self):
        from scanner import update_active_setups
        now = pd.Timestamp("2026-01-01T12:00:00Z")
        state = {"active_setups": {"PF_TEST": {
            "side": "BUY", "identity": "BUY:fixed", "setup_time": "2026-01-01T08:00:00Z",
            "box_created_at": "2026-01-01T08:00:00Z",
            "zone_low": 99.0, "zone_high": 101.0,
        }}}
        blocked = update_active_setups(state, None, "PF_TEST", 110.0, -0.1, now=now)
        self.assertIsNone(blocked)
        self.assertIn("PF_TEST", state["active_setups"])
        self.assertEqual(
            (state["active_setups"]["PF_TEST"]["zone_low"],
             state["active_setups"]["PF_TEST"]["zone_high"]),
            (99.0, 101.0),
        )
        self.assertFalse(state["active_setups"]["PF_TEST"]["directional_setup_active"])

        returned = update_active_setups(
            state, None, "PF_TEST", 100.0, 0.1,
            now=now + pd.Timedelta(hours=1),
        )
        self.assertIsNotNone(returned)
        self.assertTrue(returned["directional_setup_active"])
        self.assertTrue(returned["in_zone"])
        self.assertEqual((returned["zone_low"], returned["zone_high"]), (99.0, 101.0))

    def test_active_box_survives_temporary_exit_and_allows_reentry(self):
        from scanner import update_active_setups
        now = pd.Timestamp("2026-01-01T12:00:00Z")
        state = {}
        setup = {
            "side": "BUY", "rsi_value": 55.0, "rsi_signal": 50.0, "rank_score": 1.0,
            "rsi_cross": "rsi-time", "setup_time": "2026-01-01T10:00:00+00:00",
            "zone_created_at": "2026-01-01T10:00:00+00:00",
            "zone_low": 99.0, "zone_high": 101.0, "zone_source": "last_10x1h_support",
        }
        first = update_active_setups(state, setup, "PF_TEST", 100.0, 1.0, now=now)
        self.assertTrue(first["in_zone"])
        outside = update_active_setups(state, None, "PF_TEST", 102.0, 1.0, now=now)
        self.assertFalse(outside["in_zone"])
        returned = update_active_setups(state, None, "PF_TEST", 100.5, 1.0, now=now)
        self.assertTrue(returned["in_zone"])
        self.assertEqual(returned["zone_low"], 99.0)
        self.assertEqual(returned["zone_high"], 101.0)

    def test_live_top10_admission_does_not_require_box_touch(self):
        from scanner import update_active_setups
        now = pd.Timestamp("2026-01-01T12:00:00Z")
        state = {"active_setups": {"PF_TEST": {
            "side": "BUY", "identity": "BUY:old", "rsi_cross": "rsi-time",
            "macd_cross": "macd-time",
            "box_created_at": (now - pd.Timedelta(hours=1)).isoformat(),
            "zone_low": 99.0, "zone_high": 101.0,
        }}}
        outside = update_active_setups(
            state, None, "PF_TEST", 102.0, 0.2,
            rsi_value=60.0, rsi_signal=50.0, macd_value=1.0, macd_signal=0.5,
            require_rsi=True, require_macd=False, now=now,
        )
        self.assertIsNotNone(outside)
        self.assertFalse(outside["in_zone"])
        self.assertTrue(outside["eligible"])
        inside = update_active_setups(
            state, None, "PF_TEST", 100.0, 0.2,
            rsi_value=60.0, rsi_signal=50.0, macd_value=1.0, macd_signal=0.5,
            require_rsi=True, require_macd=False, now=now,
        )
        self.assertIsNotNone(inside)
        self.assertTrue(inside["in_zone"])
    def test_box_is_retained_for_34h_even_after_price_break_or_slope_flip(self):
        from scanner import update_active_setups
        now = pd.Timestamp("2026-01-01T12:00:00Z")
        state = {"active_setups": {"PF_TEST": {
            "side": "BUY", "rsi_value": 55.0, "rsi_signal": 50.0, "identity": "BUY:r",
            "box_created_at": (now - pd.Timedelta(hours=30)).isoformat(),
            "zone_low": 99.0, "zone_high": 101.0, "zone_source": "last_10x1h_support",
        }}}
        broken = update_active_setups(state, None, "PF_TEST", 97.9, -0.1, now=now)
        self.assertIsNone(broken)
        self.assertIn("PF_TEST", state["active_setups"])
        self.assertFalse(state["active_setups"]["PF_TEST"]["directional_setup_active"])

        # The same fixed box must be removed exactly at its 34h lifetime,
        # even while the directional slope remains reversed.
        expired = update_active_setups(
            state, None, "PF_TEST", 97.9, -0.1,
            now=now + pd.Timedelta(hours=4),
        )
        self.assertIsNone(expired)
        self.assertNotIn("PF_TEST", state["active_setups"])

    def test_latest_message_keyboard_contains_all_report_actions_and_chart_shortcuts(self):
        from scanner import report_menu_keyboard
        keyboard = report_menu_keyboard(["PF_TEST"])
        self.assertIn("inline_keyboard", keyboard)
        self.assertNotIn("keyboard", keyboard)
        buttons = [button for row in keyboard["inline_keyboard"] for button in row]
        callbacks = [button["callback_data"] for button in buttons]
        self.assertIn("asset|PF_TEST", callbacks)
        self.assertIn("report|top10", callbacks)
        self.assertIn("report|basket", callbacks)
        self.assertEqual(buttons[0]["text"], "📈 ارز | TEST")
        self.assertIn("report|signals", callbacks)
        self.assertIn("report|clear", callbacks)
        self.assertIsNotNone(report_menu_keyboard())

    def test_hourly_detection_uses_positive_slope_below_midline_for_buy(self):
        from unittest.mock import patch
        from scanner import detect_hourly
        index = pd.date_range("2026-01-01", periods=400, freq="h", tz="UTC")
        d = pd.DataFrame({
            "lr_mid": [100.0] * 400, "lr_slope_pct": [0.2] * 400,
            "rsi": [30.0] * 400, "rsi_sig": [35.0] * 400,
            "macd": [-2.0] * 400, "macd_sig": [-1.5] * 400,
            "macd_hist": [-0.5] * 399 + [-0.4], "macd_hist_slope": [0.0] * 399 + [0.1],
            "close": [99.0] * 400,
        }, index=index)
        d.loc[index[-1], "rsi"] = 40.0
        # No MACD/Signal cross; MACD also remains below Signal. The rising
        # line between the final two histogram tips alone must pass the filter.
        d.loc[index[-1], "macd"] = -2.0
        with patch("scanner.indicators", return_value=d), patch("scanner.build_price_zone", return_value=None):
            result = detect_hourly(pd.DataFrame({"close": [99.0] * 400}))
        self.assertEqual(result["side"], "BUY")
        self.assertGreater(result["rank_score"], 0)

    def test_hourly_detection_uses_negative_slope_and_macd_bearish_alignment_for_sell(self):
        from unittest.mock import patch
        from scanner import detect_hourly
        index = pd.date_range("2026-01-01", periods=400, freq="h", tz="UTC")
        d = pd.DataFrame({
            "lr_mid": [100.0] * 400, "lr_slope_pct": [-0.2] * 400,
            "rsi": [70.0] * 400, "rsi_sig": [65.0] * 400,
            "macd": [2.0] * 400, "macd_sig": [1.5] * 400,
            "macd_hist": [-0.5] * 399 + [-0.6], "macd_hist_slope": [0.0] * 399 + [-0.1],            "close": [101.0] * 400,
        }, index=index)
        d.loc[index[-1], "rsi"] = 60.0
        # No MACD/Signal cross and the lines remain opposite the SELL direction.
        with patch("scanner.indicators", return_value=d), patch("scanner.build_price_zone", return_value=None):
            result = detect_hourly(pd.DataFrame({"close": [101.0] * 400}))
        self.assertEqual(result["side"], "SELL")
        self.assertLess(result["rank_score"], 1.0)

    def test_hourly_detection_accepts_sell_cross_above_rsi50_even_below_logreg_midline(self):
        from unittest.mock import patch
        from scanner import detect_hourly
        index = pd.date_range("2026-01-01", periods=400, freq="h", tz="UTC")
        d = pd.DataFrame({
            "lr_mid": [100.0] * 400, "lr_slope_pct": [-0.2] * 400,
            "rsi": [70.0] * 400, "rsi_sig": [65.0] * 400,
            "macd": [2.0] * 400, "macd_sig": [1.5] * 400,
            "macd_hist": [-0.5] * 399 + [-0.6], "macd_hist_slope": [0.0] * 399 + [-0.1],
            "close": [99.0] * 400,
        }, index=index)
        d.loc[index[-1], "rsi"] = 60.0
        d.loc[index[-1], "macd"] = 1.0
        with patch("scanner.indicators", return_value=d), patch("scanner.build_price_zone", return_value=None):
            result = detect_hourly(pd.DataFrame({"close": [99.0] * 400}))
        self.assertIsNotNone(result)
        self.assertGreater(result["rsi_cross_rsi"], 50)

    def test_buy_rejects_rsi_cross_down_even_when_other_filters_align(self):
        from unittest.mock import patch
        from scanner import detect_hourly
        index = pd.date_range("2026-01-01", periods=400, freq="h", tz="UTC")
        d = pd.DataFrame({
            "lr_mid": [100.0] * 400, "lr_slope_pct": [0.2] * 400,
            "rsi": [40.0] * 400, "rsi_sig": [35.0] * 400,
            "macd": [1.0] * 400, "macd_sig": [0.5] * 400,
            "macd_hist": [-0.5] * 399 + [-0.4], "macd_hist_slope": [0.0] * 399 + [0.1],
            "close": [99.0] * 400,
        }, index=index)
        d.loc[index[-1], "rsi"] = 30.0
        with patch("scanner.indicators", return_value=d), patch("scanner.build_price_zone", return_value=None):
            result = detect_hourly(pd.DataFrame({"close": [99.0] * 400}))
        self.assertIsNone(result)

    def test_buy_rejects_if_rsi_lines_no_longer_bullishly_aligned_after_up_cross(self):
        from unittest.mock import patch
        from scanner import detect_hourly
        index = pd.date_range("2026-01-01", periods=400, freq="h", tz="UTC")
        d = pd.DataFrame({
            "lr_mid": [100.0] * 400, "lr_slope_pct": [0.2] * 400,
            "rsi": [30.0] * 400, "rsi_sig": [35.0] * 400,
            "macd": [1.0] * 400, "macd_sig": [0.5] * 400,
            "macd_hist": [-0.5] * 399 + [-0.4], "macd_hist_slope": [0.0] * 399 + [0.1],
            "close": [99.0] * 400,
        }, index=index)
        d.loc[index[-2], "rsi"] = 40.0  # valid bullish cross
        d.loc[index[-1], "rsi"] = 30.0  # latest ordering has turned bearish
        with patch("scanner.indicators", return_value=d), patch("scanner.build_price_zone", return_value=None):
            result = detect_hourly(pd.DataFrame({"close": [99.0] * 400}))
        self.assertIsNone(result)

    def test_sell_rejects_if_rsi_lines_no_longer_bearishly_aligned_after_down_cross(self):
        from unittest.mock import patch
        from scanner import detect_hourly
        index = pd.date_range("2026-01-01", periods=400, freq="h", tz="UTC")
        d = pd.DataFrame({
            "lr_mid": [100.0] * 400, "lr_slope_pct": [-0.2] * 400,
            "rsi": [70.0] * 400, "rsi_sig": [65.0] * 400,
            "macd": [-1.0] * 400, "macd_sig": [-0.5] * 400,
            "macd_hist": [-0.5] * 399 + [-0.6],
            "close": [101.0] * 400,
        }, index=index)
        d.loc[index[-2], "rsi"] = 60.0  # valid bearish cross
        d.loc[index[-1], "rsi"] = 70.0  # latest ordering has turned bullish
        with patch("scanner.indicators", return_value=d), patch("scanner.build_price_zone", return_value=None):
            result = detect_hourly(pd.DataFrame({"close": [101.0] * 400}))
        self.assertIsNone(result)

    def test_sell_rejects_rsi_cross_up_even_when_other_filters_align(self):
        from unittest.mock import patch
        from scanner import detect_hourly
        index = pd.date_range("2026-01-01", periods=400, freq="h", tz="UTC")
        d = pd.DataFrame({
            "lr_mid": [100.0] * 400, "lr_slope_pct": [-0.2] * 400,
            "rsi": [60.0] * 400, "rsi_sig": [65.0] * 400,
            "macd": [-1.0] * 400, "macd_sig": [-0.5] * 400,
            "macd_hist": [-0.5] * 399 + [-0.6], "macd_hist_slope": [0.0] * 399 + [-0.1],
            "close": [101.0] * 400,
        }, index=index)
        d.loc[index[-1], "rsi"] = 70.0
        with patch("scanner.indicators", return_value=d), patch("scanner.build_price_zone", return_value=None):
            result = detect_hourly(pd.DataFrame({"close": [101.0] * 400}))
        self.assertIsNone(result)

    def test_hourly_detection_accepts_histogram_slope_without_a_recent_macd_cross(self):
        from unittest.mock import patch
        from scanner import detect_hourly
        index = pd.date_range("2026-01-01", periods=400, freq="h", tz="UTC")
        d = pd.DataFrame({
            "lr_mid": [100.0] * 400, "lr_slope_pct": [0.2] * 400,
            "rsi": [30.0] * 399 + [40.0], "rsi_sig": [35.0] * 400,
            "macd": [-1.0] * 400, "macd_sig": [-1.5] * 400,
            "macd_hist": [-0.5] * 399 + [-0.4],
            "macd_hist_slope": [0.0] * 399 + [0.1],
            "close": [99.0] * 400,
        }, index=index)
        with patch("scanner.indicators", return_value=d), patch("scanner.build_price_zone", return_value=None):
            result = detect_hourly(pd.DataFrame({"close": [99.0] * 400}))
        self.assertIsNotNone(result)

    def test_buy_histogram_slope_is_accepted_regardless_of_macd_zero_axis(self):
        from unittest.mock import patch
        from scanner import detect_hourly
        index = pd.date_range("2026-01-01", periods=400, freq="h", tz="UTC")
        d = pd.DataFrame({
            "lr_mid": [100.0] * 400, "lr_slope_pct": [0.2] * 400,
            "rsi": [30.0] * 399 + [40.0], "rsi_sig": [35.0] * 400,
            "macd": [0.1] * 399 + [1.0], "macd_sig": [0.5] * 400,
            "macd_hist": [-0.5] * 399 + [0.5], "macd_hist_slope": [0.0] * 399 + [1.0],
            "close": [99.0] * 400,
        }, index=index)
        with patch("scanner.indicators", return_value=d), patch("scanner.build_price_zone", return_value=None):
            result = detect_hourly(pd.DataFrame({"close": [99.0] * 400}))
        self.assertIsNotNone(result)

    def test_sell_histogram_slope_is_accepted_regardless_of_macd_zero_axis(self):
        from unittest.mock import patch
        from scanner import detect_hourly
        index = pd.date_range("2026-01-01", periods=400, freq="h", tz="UTC")
        d = pd.DataFrame({
            "lr_mid": [100.0] * 400, "lr_slope_pct": [-0.2] * 400,
            "rsi": [70.0] * 399 + [60.0], "rsi_sig": [65.0] * 400,
            "macd": [-1.0] * 399 + [-2.0], "macd_sig": [-1.5] * 400,
            "macd_hist": [-0.5] * 399 + [-1.0], "macd_hist_slope": [0.0] * 399 + [-0.5],
            "close": [101.0] * 400,
        }, index=index)
        with patch("scanner.indicators", return_value=d), patch("scanner.build_price_zone", return_value=None):
            result = detect_hourly(pd.DataFrame({"close": [101.0] * 400}))
        self.assertIsNotNone(result)

    def test_hourly_diagnostic_uses_histogram_slope_without_macd_line_order(self):
        from scanner import hourly_filter_diagnostic
        index = pd.date_range("2026-01-01", periods=400, freq="h", tz="UTC")
        d = pd.DataFrame({
            "lr_slope_pct": [0.2] * 400,
            "rsi": [30.0] * 399 + [40.0],
            "rsi_sig": [35.0] * 400,
            "macd": [-2.0] * 400,
            "macd_sig": [-1.5] * 400,
            "macd_hist": [-0.5] * 399 + [-0.4],
            "close": [99.0] * 400,
            "lr_mid": [100.0] * 400,
        }, index=index)
        result = hourly_filter_diagnostic(d)
        self.assertEqual(result["macd_position"], "aligned")

    def test_hourly_detection_accepts_opposite_macd_line_alignment_when_histogram_slope_agrees(self):
        from unittest.mock import patch
        from scanner import detect_hourly
        index = pd.date_range("2026-01-01", periods=400, freq="h", tz="UTC")
        d = pd.DataFrame({
            "lr_mid": [100.0] * 400, "lr_slope_pct": [0.2] * 400,
            "rsi": [30.0] * 400, "rsi_sig": [35.0] * 400,
            "macd": [-2.0] * 400, "macd_sig": [-1.5] * 400,
            "macd_hist": [-0.5] * 399 + [-0.4], "macd_hist_slope": [0.0] * 399 + [0.1],
            "close": [99.0] * 400,
        }, index=index)
        d.loc[index[-1], "rsi"] = 40.0
        with patch("scanner.indicators", return_value=d), patch("scanner.build_price_zone", return_value=None):
            result = detect_hourly(pd.DataFrame({"close": [99.0] * 400}))
        self.assertIsNotNone(result)

    def test_active_setup_migrates_legacy_macd_cross_without_resetting_smc_zone(self):
        from scanner import update_active_setups
        now = pd.Timestamp("2026-01-01T12:00:00Z")
        state = {"active_setups": {"PF_TEST": {
            "side": "BUY", "rsi_value": 55.0, "rsi_signal": 50.0, "identity": "BUY:rsi-time:macd-time",
            "rsi_cross": "rsi-time",
            "setup_time": "2026-01-01T10:00:00+00:00",
            "zone_low": 99.0, "zone_high": 101.0,
        }}}
        detected = {
            "side": "BUY", "rsi_value": 55.0, "rsi_signal": 50.0, "rsi_cross": "rsi-time",
            "setup_time": "2026-01-01T09:00:00+00:00",
            "macd_value": -1.0, "macd_signal": -1.5,
            "macd_direction": "BUY",
        }
        migrated = update_active_setups(state, detected, "PF_TEST", 100.0, 0.2, now=now)
        self.assertEqual(migrated["identity"], "BUY:rsi-time")
        self.assertEqual(migrated["setup_time"], detected["setup_time"])
        self.assertEqual((migrated["zone_low"], migrated["zone_high"]), (99.0, 101.0))
        self.assertEqual(migrated["macd_value"], -1.0)
        self.assertEqual(migrated["macd_signal"], -1.5)

    def test_asset_detail_uses_the_saved_top10_candidate(self):
        from scanner import format_candidate_detail
        snapshot = {
            "updated_at_tehran": "2026-12-28 12:00:00",
            "count": 1,
            "candidates": [{
                "symbol": "PF_TEST", "side": "BUY", "rsi_value": 55.0, "rsi_signal": 50.0, "rank_score": 0.8,
                "last_price": 100.0, "lr_mid": 101.0,
                "rsi_cross": "rsi-time", "macd_cross": "macd-time",
                "zone_low": 99.0, "zone_high": 101.0,
            }],
        }
        report = format_candidate_detail(snapshot["candidates"][0], snapshot)
        self.assertIn("PF_TEST", report)
        self.assertIn("BUY", report)
        self.assertIn("99 تا 101", report)
        self.assertIn("نزدیکی به کف", report)
        self.assertNotIn("نزدیکی به سقف", report)
        self.assertIn("rsi-time", report)

    def test_saved_signal_keeps_original_tp_sl_and_deduplicates(self):
        from scanner import archive_signal, format_saved_signal
        state = {}
        signal = {
            "symbol": "PF_TEST", "side": "BUY", "rsi_value": 55.0, "rsi_signal": 50.0, "price": 100.0,
            "stop_loss": 95.0, "tp_24h": 112.0,
            "stop_distance_pct": 5.0, "leverage": 6.0,
            "risk_reward": 2.4, "zone_low": 99.0, "zone_high": 101.0,
            "rank_score": 0.8, "trigger_15m": "t15", "trigger_5m": "t5",
        }
        self.assertTrue(archive_signal(state, signal, "unique-key"))
        self.assertFalse(archive_signal(state, signal, "unique-key"))
        saved = state["saved_signals"][0]
        self.assertEqual(saved["stop_loss"], 95.0)
        self.assertEqual(saved["tp_24h"], 112.0)
        report = format_saved_signal(saved, 1)
        self.assertTrue(report.startswith("🟢 PF_TEST"))
        self.assertIn("ورود: 100", report)
        self.assertIn("۶ساعت: —", report)
        self.assertNotIn("SL:", report)
        self.assertNotIn("TP:", report)

    def test_logreg_channel_bounds_match_the_300_candle_chart_channel(self):
        import math
        import pandas as pd
        from charts import log_channel
        from scanner import logreg_channel_bounds
        rows = [
            {"close": 100.0 * math.exp(i * 0.001 + math.sin(i / 9.0) * 0.018)}
            for i in range(300)
        ]
        upper, lower = logreg_channel_bounds(pd.DataFrame(rows))
        expected_upper, _, expected_lower, _, _ = log_channel(rows)
        self.assertEqual(len(upper), 300)
        self.assertEqual(len(lower), 300)
        self.assertAlmostEqual(float(upper[-1]), expected_upper[-1], places=9)
        self.assertAlmostEqual(float(lower[-1]), expected_lower[-1], places=9)

    def test_buy_plan_uses_steepest_24h_lower_to_upper_channel_line(self):
        from scanner import calculate_trade_plan
        candles = [{"low": 95.0, "high": 105.0} for _ in range(10)]
        upper = [105.0] * 26
        lower = [90.0] * 26
        upper[24] = 108.0
        lower[1] = 100.0
        upper[25] = 110.0
        plan = calculate_trade_plan("BUY", 100.0, candles, upper, lower)
        self.assertEqual(plan["stop_loss"], 95.0)
        self.assertAlmostEqual(plan["leverage"], 6.0)
        self.assertAlmostEqual(plan["tp_change_pct"], 20.0)
        self.assertAlmostEqual(plan["tp_24h"], 120.0)

    def test_sell_plan_uses_steepest_24h_upper_to_lower_channel_line(self):
        from scanner import calculate_trade_plan
        candles = [{"low": 95.0, "high": 105.0} for _ in range(10)]
        upper = [110.0] * 26
        lower = [100.0] * 26
        upper[1] = 100.0
        lower[1] = 90.0
        lower[24] = 88.0
        lower[25] = 95.0
        plan = calculate_trade_plan("SELL", 100.0, candles, upper, lower)
        self.assertEqual(plan["stop_loss"], 105.0)
        self.assertAlmostEqual(plan["leverage"], 6.0)
        self.assertAlmostEqual(plan["tp_change_pct"], -20.0)
        self.assertAlmostEqual(plan["tp_24h"], 80.0)

    def test_maximum_price_distance_pair_is_selected_before_percent_is_calculated(self):
        from scanner import calculate_trade_plan
        candles = [{"low": 95.0, "high": 105.0} for _ in range(10)]

        buy_upper = [120.0] * 26
        buy_lower = [100.0] * 26
        buy_upper[1], buy_lower[1] = 220.0, 200.0
        buy_upper[24], buy_lower[24] = 130.0, 110.0
        buy_upper[25], buy_lower[25] = 240.0, 210.0
        buy = calculate_trade_plan("BUY", 100.0, candles, buy_upper, buy_lower)
        # 40 points (200 -> 240) wins over 30 points (100 -> 130),
        # so the selected percentage is 20%, not the larger 30% alternative.
        self.assertAlmostEqual(buy["tp_change_pct"], 20.0)
        self.assertAlmostEqual(buy["tp_24h"], 120.0)

        sell_upper = [200.0] * 26
        sell_lower = [180.0] * 26
        sell_upper[0], sell_lower[0] = 100.0, 90.0
        sell_lower[24] = 70.0
        sell_upper[1], sell_lower[1] = 200.0, 180.0
        sell_lower[25] = 160.0
        sell = calculate_trade_plan("SELL", 100.0, candles, sell_upper, sell_lower)
        # 40 points (200 -> 160) wins over 30 points (100 -> 70).
        self.assertAlmostEqual(sell["tp_change_pct"], -20.0)
        self.assertAlmostEqual(sell["tp_24h"], 80.0)

        missing_entry = calculate_trade_plan("BUY", None, candles, buy_upper, buy_lower)
        self.assertIsNotNone(missing_entry)
        self.assertEqual(missing_entry["stop_status"], "حد ضرر نامعتبر است")
        self.assertEqual(missing_entry["tp_status"], "حد سود نامعتبر است")
        self.assertIsNone(missing_entry["leverage"])

    def test_invalid_setup_fields_are_reported_independently(self):
        from scanner import calculate_trade_plan
        invalid_buy_stop = [{"low": 101.0, "high": 102.0} for _ in range(10)]
        upper = [105.0] * 25
        lower = [90.0] * 25
        upper[24] = 108.0
        buy_plan = calculate_trade_plan("BUY", 100.0, invalid_buy_stop, upper, lower)
        self.assertEqual(buy_plan["stop_status"], "حد ضرر نامعتبر است")
        self.assertIsNone(buy_plan["stop_loss"])
        self.assertEqual(buy_plan["tp_status"], "معتبر")
        self.assertAlmostEqual(buy_plan["tp_change_pct"], 20.0)
        self.assertIsNone(buy_plan["leverage"])

        valid_sell_stop = [{"low": 98.0, "high": 101.0} for _ in range(10)]
        upper = [105.0] + [120.0] * 24
        lower = [100.0] + [110.0] * 24
        sell_plan = calculate_trade_plan("SELL", 100.0, valid_sell_stop, upper, lower)
        self.assertEqual(sell_plan["stop_status"], "معتبر")
        self.assertEqual(sell_plan["tp_status"], "حد سود نامعتبر است")
        self.assertIsNotNone(sell_plan["stop_loss"])
        self.assertIsNotNone(sell_plan["leverage"])
        self.assertIsNone(sell_plan["tp_24h"])
        self.assertIsNone(sell_plan["tp_change_pct"])

    def test_nexus_style_chart_renders_with_smc_and_indicator_panels(self):
        import math
        from datetime import datetime, timezone
        from PIL import Image
        from io import BytesIO
        from charts import render_chart

        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        def bars(interval_ms):
            rows = []
            for i in range(480):
                close = 100.0 + i * 0.015 + math.sin(i / 7.0) * 1.2
                op = close - math.sin(i / 3.0) * 0.25
                rows.append({
                    "time": now_ms - (480 - i) * interval_ms,
                    "open": op, "high": max(op, close) + 0.5,
                    "low": min(op, close) - 0.5, "close": close,
                    "volume": 1000.0 + (i % 13) * 20,
                })
            return rows

        png = render_chart("PF_TESTUSD", bars(3600000), bars(1800000),
                           bars(900000), bars(3600000),
                           zone={"side": "BUY", "rsi_value": 55.0, "rsi_signal": 50.0, "low": 99.0, "high": 101.0,
                                 "source": "nexus_smc_1h_internal", "valid_until": "24h"})
        image = Image.open(BytesIO(png))
        self.assertEqual(image.size, (1200, 1640))
        self.assertEqual(image.format, "PNG")
        from charts import zone_horizontal_bounds
        from datetime import timedelta
        start = datetime(2026, 12, 28, 0, tzinfo=timezone.utc)
        visible = [{"time": int((start + timedelta(hours=i)).timestamp() * 1000)}
                   for i in range(120)]
        bounds = zone_horizontal_bounds(visible, 60, 1162, {"created_at": start.isoformat()})
        # The box's right edge is exactly its 34h expiry, not the chart's 120h edge.
        self.assertEqual(bounds[1], int(60 + 34 / 120 * (1162 - 60)))

    def test_buy_and_sell_boxes_use_extreme_candle_from_last_ten_closed_1h_candles(self):
        from scanner import build_price_zone
        index = pd.date_range("2026-01-01", periods=12, freq="h", tz="UTC")
        frame = pd.DataFrame({
            "open": [10.0] * 12, "high": [11.0] * 12,
            "low": [9.0] * 12, "close": [10.5] * 12,
        }, index=index)
        frame.loc[index[2], ["open", "high", "low", "close"]] = [8.8, 9.5, 8.0, 8.5]
        frame.loc[index[11], ["open", "high", "low", "close"]] = [11.5, 13.0, 11.0, 12.5]
        buy = build_price_zone(frame, "BUY")
        sell = build_price_zone(frame, "SELL")
        self.assertEqual((buy["zone_low"], buy["zone_high"]), (8.0, 8.8))
        self.assertEqual((sell["zone_low"], sell["zone_high"]), (11.5, 13.0))
        self.assertEqual(buy["zone_source"], "last_10x1h_support")
        self.assertEqual(sell["zone_source"], "last_10x1h_resistance")
        invalid_buy = frame.copy()
        invalid_buy.loc[index[2], "open"] = 8.0
        self.assertIsNone(build_price_zone(invalid_buy, "BUY"))
        invalid_sell = frame.copy()
        invalid_sell.loc[index[11], "open"] = 13.0
        self.assertIsNone(build_price_zone(invalid_sell, "SELL"))

    def test_15m_buy_requires_six_bar_valley_and_final_rising_leg(self):
        from unittest.mock import patch
        from scanner import trigger_15m
        index = pd.date_range("2026-01-01", periods=6, freq="15min", tz="UTC")
        frame = pd.DataFrame({"close": [100.0] * 6}, index=index)
        histogram = pd.DataFrame({"macd_hist": [0.8, 0.4, 0.1, 0.3, 0.6, 0.9]}, index=index)
        with patch("scanner.macd_histogram_only", side_effect=lambda closed: histogram.loc[closed.index]):
            result = trigger_15m(frame, "BUY", now=index[-1] + pd.Timedelta(minutes=15))
        self.assertEqual(result, index[-1].isoformat())

    def test_15m_sell_requires_six_bar_peak_and_final_falling_leg(self):
        from unittest.mock import patch
        from scanner import trigger_15m
        index = pd.date_range("2026-01-01", periods=6, freq="15min", tz="UTC")
        frame = pd.DataFrame({"close": [100.0] * 6}, index=index)
        histogram = pd.DataFrame({"macd_hist": [0.1, 0.4, 0.8, 0.6, 0.3, 0.1]}, index=index)
        with patch("scanner.macd_histogram_only", side_effect=lambda closed: histogram.loc[closed.index]):
            result = trigger_15m(frame, "SELL", now=index[-1] + pd.Timedelta(minutes=15))
        self.assertEqual(result, index[-1].isoformat())

    def test_15m_trigger_ignores_zero_line_and_rsi_cross_timestamp(self):
        from unittest.mock import patch
        from scanner import trigger_15m
        index = pd.date_range("2026-01-01", periods=6, freq="15min", tz="UTC")
        frame = pd.DataFrame({"close": [100.0] * 6}, index=index)
        histogram = pd.DataFrame({"macd_hist": [0.3, 0.1, -0.2, -0.1, 0.2, 0.4]}, index=index)
        with patch("scanner.macd_histogram_only", side_effect=lambda closed: histogram.loc[closed.index]):
            result = trigger_15m(frame, "BUY", now=index[-1] + pd.Timedelta(minutes=15),
                                 rsi_cross_time="2026-01-01T00:00:00+00:00")
        self.assertEqual(result, index[-1].isoformat())

    def test_flat_market_rsi_is_neutral(self):
        from scanner import indicators
        index = pd.date_range("2026-01-01", periods=360, freq="h", tz="UTC")
        flat = pd.DataFrame({"close": [100.0] * 360}, index=index)
        result = indicators(flat)
        self.assertAlmostEqual(float(result["rsi"].iloc[-1]), 50.0)
        self.assertAlmostEqual(float(result["rsi_sig"].iloc[-1]), 50.0)

    def test_live_ticker_price_prefers_fresh_last_then_quote_fallback(self):
        from scanner import ticker_market_price
        now = pd.Timestamp("2026-01-01T12:00:00Z")
        fresh = {"last": 101.0, "lastTime": "2026-01-01T11:59:30Z", "bid": 99.0, "ask": 100.0}
        self.assertEqual(ticker_market_price(fresh, now), 101.0)
        stale = {"last": 101.0, "lastTime": "2026-01-01T11:50:00Z", "bid": 99.0, "ask": 101.0}
        self.assertEqual(ticker_market_price(stale, now), 100.0)
        self.assertIsNone(ticker_market_price({"last": 0, "bid": 0, "ask": 0}, now))

    def test_missing_live_price_keeps_box_visible_but_blocks_entry(self):
        from scanner import update_active_setups, entry_zone_allowed
        now = pd.Timestamp("2026-01-01T12:00:00Z")
        state = {"active_setups": {"PF_TEST": {
            "side": "BUY", "rsi_value": 55.0, "rsi_signal": 50.0, "identity": "BUY:r",
            "box_created_at": (now - pd.Timedelta(hours=4)).isoformat(),
            "zone_low": 99.0, "zone_high": 101.0,
        }}}
        setup = update_active_setups(state, None, "PF_TEST", None, 0.1, now=now)
        self.assertTrue(setup["eligible"])
        self.assertIsNone(setup["last_price"])
        self.assertFalse(entry_zone_allowed(setup, 100.0, now))

    def test_ranked_candidates_receive_stable_display_ranks(self):
        from scanner import rank_candidates
        rows = [
            {"symbol": "PF_A", "side": "BUY", "rsi_value": 55.0, "rsi_signal": 50.0, "rank_score": 0.4, "distance_from_24h_extreme_pct": 1.0},
            {"symbol": "PF_B", "side": "SELL", "rsi_value": 45.0, "rsi_signal": 50.0, "rank_score": 0.9, "distance_from_24h_extreme_pct": 0.5},
        ]
        ranked = rank_candidates([{**x, "macd_value": 0.6 if x["side"] == "BUY" else 0.4, "macd_signal": 0.4 if x["side"] == "BUY" else 0.6, "macd_hist_slope": 0.1 if x["side"] == "BUY" else -0.1} for x in rows])
        self.assertEqual([x["rank"] for x in ranked], [1, 2])

    def test_signal_dedup_checks_full_saved_history(self):
        from scanner import signal_already_sent
        key = "PF_TEST:BUY:2026-01-01T10:00:00+00:00"
        state = {"saved_signals": [{"signal_key": key}]}
        self.assertTrue(signal_already_sent(state, "PF_TEST", key))
        self.assertFalse(signal_already_sent(state, "PF_TEST", key + ":new"))


    def test_persisted_state_merge_respects_clear_and_keeps_new_signals(self):
        from scanner import merge_persisted_state
        clear_at = "2026-01-01T11:00:00+00:00"
        local = {
            "saved_signals_cleared_at": "2026-01-01T10:00:00+00:00",
            "saved_signals": [
                {"signal_key": "old", "created_at_utc": "2026-01-01T09:00:00+00:00"},
                {"signal_key": "new", "created_at_utc": "2026-01-01T11:30:00+00:00"},
            ],
            "sent_signal_keys": ["old", "new"],
        }
        remote = {
            "saved_signals_cleared_at": clear_at,
            "saved_signals": [
                {"signal_key": "remote-new", "created_at_utc": "2026-01-01T11:15:00+00:00"}
            ],
            "sent_signal_keys": ["old"],
            "telegram_offset": 50,
        }
        merged = merge_persisted_state(local, remote)
        self.assertEqual(
            {x["signal_key"] for x in merged["saved_signals"]},
            {"new", "remote-new"},
        )
        self.assertEqual(set(merged["sent_signal_keys"]), {"old", "new"})
        self.assertEqual(merged["telegram_offset"], 50)
        self.assertEqual(merged["saved_signals_cleared_at"], clear_at)

    def test_signal_archive_records_immutable_dedup_key(self):
        from scanner import archive_signal, signal_already_sent
        state = {}
        signal = {"symbol": "PF_TEST", "side": "BUY"}
        self.assertTrue(archive_signal(state, signal, "key-1"))
        self.assertIn("key-1", state["sent_signal_keys"])
        self.assertTrue(state["saved_signals"][0].get("created_at_utc"))
        self.assertTrue(signal_already_sent(state, "PF_TEST", "key-1"))


    def test_live_active_setup_requires_rsi_values_and_rejects_reversal(self):
        from scanner import update_active_setups
        now = pd.Timestamp("2026-01-01T12:00:00Z")
        state = {"active_setups": {"PF_TEST": {
            "side": "BUY", "identity": "BUY:old",
            "box_created_at": (now - pd.Timedelta(hours=1)).isoformat(),
            "zone_low": 99.0, "zone_high": 101.0,
        }}}
        missing = update_active_setups(
            state, None, "PF_TEST", 100.0, 0.1, require_rsi=True, now=now
        )
        self.assertIsNone(missing)
        # Unknown RSI is a temporary data gap; keep the active setup for recovery.
        self.assertIn("PF_TEST", state["active_setups"])

        state = {"active_setups": {"PF_TEST": {
            "side": "BUY", "identity": "BUY:old",
            "box_created_at": (now - pd.Timedelta(hours=1)).isoformat(),
            "zone_low": 99.0, "zone_high": 101.0,
        }}}
        reversed_lines = update_active_setups(
            state, None, "PF_TEST", 100.0, 0.1,
            rsi_value=49.0, rsi_signal=50.0, require_rsi=True, now=now
        )
        self.assertIsNone(reversed_lines)
        self.assertNotIn("PF_TEST", state["active_setups"])

    def test_active_setup_removed_each_cycle_when_rsi_lines_reverse_or_touch(self):
        from scanner import update_active_setups
        now = pd.Timestamp("2026-01-01T12:00:00Z")
        for side, rsi, signal in (("BUY", 49.0, 50.0), ("SELL", 51.0, 50.0),
                                  ("BUY", 50.0, 50.0), ("SELL", 50.0, 50.0)):
            state = {"active_setups": {"PF_TEST": {
                "side": side, "identity": f"{side}:old",
                "box_created_at": (now - pd.Timedelta(hours=1)).isoformat(),
                "zone_low": 99.0, "zone_high": 101.0,
            }}}
            result = update_active_setups(
                state, None, "PF_TEST", 100.0, 0.1 if side == "BUY" else -0.1,
                rsi_value=rsi, rsi_signal=signal, now=now,
            )
            self.assertIsNone(result)
            self.assertNotIn("PF_TEST", state["active_setups"])

    def test_rank_candidates_excludes_missing_or_opposite_rsi_order(self):
        rows = [
            {"symbol": "PF_GOOD_BUY", "side": "BUY", "rsi_value": 55, "rsi_signal": 50,
             "rank_score": 1.0, "distance_from_24h_extreme_pct": 0.2},
            {"symbol": "PF_BAD_BUY", "side": "BUY", "rsi_value": 45, "rsi_signal": 50,
             "rank_score": 2.0, "distance_from_24h_extreme_pct": 0.1},
            {"symbol": "PF_MISSING", "side": "SELL",
             "rank_score": 3.0, "distance_from_24h_extreme_pct": 0.1},
            {"symbol": "PF_GOOD_SELL", "side": "SELL", "rsi_value": 45, "rsi_signal": 50,
             "rank_score": 1.0, "distance_from_24h_extreme_pct": 0.3},
        ]
        ranked = rank_candidates([{**x, "macd_value": 0.6 if x["side"] == "BUY" else 0.4, "macd_signal": 0.4 if x["side"] == "BUY" else 0.6, "macd_hist_slope": 0.1 if x["side"] == "BUY" else -0.1} for x in rows])
        self.assertEqual({x["symbol"] for x in ranked}, {"PF_GOOD_BUY", "PF_GOOD_SELL"})

    def test_active_setup_kept_only_while_rsi_ordering_matches_side(self):
        from scanner import update_active_setups
        now = pd.Timestamp("2026-01-01T12:00:00Z")
        for side, rsi, signal in (("BUY", 51.0, 50.0), ("SELL", 49.0, 50.0)):
            state = {"active_setups": {"PF_TEST": {
                "side": side, "identity": f"{side}:old",
                "box_created_at": (now - pd.Timedelta(hours=1)).isoformat(),
                "zone_low": 99.0, "zone_high": 101.0,
            }}}
            result = update_active_setups(
                state, None, "PF_TEST", 100.0, 0.1 if side == "BUY" else -0.1,
                rsi_value=rsi, rsi_signal=signal, now=now,
            )
            self.assertIsNotNone(result)
            self.assertTrue(result["eligible"])


    def test_saved_top10_report_filters_reversed_or_missing_rsi_rows(self):
        import json
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from unittest.mock import patch
        from scanner import load_candidates, format_candidate_report

        snapshot = {
            "updated_at_tehran": "2026-12-28 12:00:00",
            "candidates": [
                {"symbol": "PF_GOOD_BUY", "side": "BUY", "rsi_value": 56, "rsi_signal": 50, "macd_value": 0.8, "macd_signal": 0.4, "macd_hist_slope": 0.1, "macd_cross": "2026-12-28T09:00:00Z", "macd_cross_value": -0.1, "macd_cross_signal": -0.2, "in_zone": False},
                {"symbol": "PF_BAD_BUY", "side": "BUY", "rsi_value": 45, "rsi_signal": 50},
                {"symbol": "PF_BAD_SELL", "side": "SELL", "rsi_value": 55, "rsi_signal": 50},
                {"symbol": "PF_MISSING", "side": "SELL"},
                {"symbol": "PF_GOOD_SELL", "side": "SELL", "rsi_value": 44, "rsi_signal": 50, "macd_value": -0.8, "macd_signal": -0.4, "macd_hist_slope": -0.1, "macd_cross": "2026-12-28T09:00:00Z", "macd_cross_value": 0.1, "macd_cross_signal": 0.2, "in_zone": True},
            ],
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "top10.json"
            path.write_text(json.dumps(snapshot))
            with patch("scanner.CANDIDATES_FILE", path):
                loaded = load_candidates()
        symbols = [x["symbol"] for x in loaded["candidates"]]
        self.assertEqual(symbols, ["PF_GOOD_BUY", "PF_GOOD_SELL"])
        self.assertEqual(loaded["count"], 2)
        report = format_candidate_report(loaded)
        self.assertIn("PF_GOOD_BUY", report)
        self.assertIn("PF_GOOD_SELL", report)
        # The current top-10 report is intentionally compact; oscillator
        # details remain in the per-asset detail/signal reports.
        self.assertNotIn("موقعیت RSI 1h", report)
        self.assertNotIn("RSI بالاتر از Signal (همسو BUY)", report)
        self.assertNotIn("RSI پایین‌تر از Signal (همسو SELL)", report)
        self.assertNotIn("PF_BAD_BUY", report)
        self.assertNotIn("PF_BAD_SELL", report)
        self.assertNotIn("PF_MISSING", report)




class StrictRsiAdmissionTests(unittest.TestCase):
    def test_buy_and_sell_candidates_are_rejected_immediately_when_live_rsi_lines_reverse(self):
        from scanner import update_active_setups
        now = pd.Timestamp("2026-01-01T12:00:00Z")
        for side, rsi, signal in (
            ("BUY", 49.0, 50.0),
            ("SELL", 51.0, 50.0),
            ("BUY", 50.0, 50.0),
            ("SELL", 50.0, 50.0),
        ):
            state = {"active_setups": {"PF_TEST": {
                "side": side, "identity": f"{side}:existing",
                "box_created_at": (now - pd.Timedelta(hours=1)).isoformat(),
                "zone_low": 99.0, "zone_high": 101.0,
            }}}
            result = update_active_setups(
                state, None, "PF_TEST", 100.0, 0.2 if side == "BUY" else -0.2,
                rsi_value=rsi, rsi_signal=signal, require_rsi=True, now=now,
            )
            self.assertIsNone(result, (side, rsi, signal))
            self.assertNotIn("PF_TEST", state["active_setups"])

    def test_candidate_persistence_and_telegram_report_both_reject_reversed_rsi(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from scanner import save_candidates, load_candidates, format_candidate_report
        rows = [
            {"symbol": "PF_GOOD_BUY", "side": "BUY", "rsi_value": 55, "rsi_signal": 50, "macd_value": 0.8, "macd_signal": 0.4, "macd_hist_slope": 0.1, "macd_cross": "2026-12-28T09:00:00Z", "macd_cross_value": -0.1, "macd_cross_signal": -0.2, "in_zone": True},
            {"symbol": "PF_BAD_BUY", "side": "BUY", "rsi_value": 45, "rsi_signal": 50},
            {"symbol": "PF_GOOD_SELL", "side": "SELL", "rsi_value": 45, "rsi_signal": 50, "macd_value": -0.8, "macd_signal": -0.4, "macd_hist_slope": -0.1, "macd_cross": "2026-12-28T09:00:00Z", "macd_cross_value": 0.1, "macd_cross_signal": 0.2, "in_zone": True},
            {"symbol": "PF_BAD_SELL", "side": "SELL", "rsi_value": 55, "rsi_signal": 50},
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "top10.json"
            with patch("scanner.CANDIDATES_FILE", path):
                save_candidates(rows)
                snapshot = load_candidates()
            self.assertEqual(
                [x["symbol"] for x in snapshot["candidates"]],
                ["PF_GOOD_BUY", "PF_GOOD_SELL"],
            )
            report = format_candidate_report(snapshot)
            self.assertIn("PF_GOOD_BUY", report)
            self.assertIn("PF_GOOD_SELL", report)
            self.assertNotIn("PF_BAD_BUY", report)
            self.assertNotIn("PF_BAD_SELL", report)


class OscillatorReportTests(unittest.TestCase):
    def test_indicator_snapshot_reports_rsi_and_macd_relative_to_signal_only(self):
        from scanner import indicator_line_snapshot
        frame = pd.DataFrame([{
            "rsi": 61.25, "rsi_sig": 54.5,
            "macd": -0.125, "macd_sig": -0.25,
        }])
        result = indicator_line_snapshot(frame)
        self.assertEqual(result["rsi_relation"], "RSI بالاتر Signal")
        self.assertEqual(result["macd_relation"], "MACD بالاتر Signal")
        self.assertNotIn("macd_zero_position", result)
        self.assertEqual(result["rsi_value"], 61.25)
        self.assertEqual(result["macd_signal"], -0.25)

    def test_indicator_snapshot_handles_equal_and_missing_lines(self):
        from scanner import indicator_line_snapshot
        equal = indicator_line_snapshot(pd.DataFrame([{
            "rsi": 50, "rsi_sig": 50, "macd": 0, "macd_sig": 0,
        }]))
        self.assertEqual(equal["rsi_relation"], "RSI برابر Signal")
        self.assertNotIn("macd_zero_position", equal)
        missing = indicator_line_snapshot(pd.DataFrame([{"rsi": 50}]))
        self.assertEqual(missing["macd_relation"], "نامشخص")
        self.assertNotIn("macd_zero_position", missing)

    def test_saved_signal_report_uses_direction_before_symbol_and_only_requested_fields(self):
        from scanner import format_saved_signal
        rendered = format_saved_signal({
            "symbol": "PF_TEST", "side": "BUY", "price": 100.0,
            "movement_6h_pct": 3.0, "movement_12h_pct": -1.25,
            "movement_24h_pct": 0.5, "stop_loss_touched_at_tehran": "2026-12-31 12:00:00",
            "technical_ratings_all": {"1h": "BULLISH"},
        })
        self.assertTrue(rendered.startswith("🟢 PF_TEST"))
        self.assertIn("ورود: 100", rendered)
        self.assertIn("۶ساعت: +3.00%", rendered)
        self.assertIn("۱۲ساعت: -1.25%", rendered)
        self.assertIn("۲۴ساعت: +0.50%", rendered)
        self.assertIn("حد ضرر: لمس شد", rendered)
        self.assertIn("۶ساعت: +3.00%", rendered.splitlines()[2])
        self.assertIn("۱۲ساعت: -1.25%", rendered.splitlines()[3])
        self.assertIn("۲۴ساعت: +0.50%", rendered.splitlines()[4])
        self.assertNotIn("🟩 حد سود: لمس نشده", rendered)
        self.assertNotIn("حد سود:", rendered)
        self.assertNotIn("SL:", rendered)
        self.assertNotIn("TP:", rendered)
        self.assertNotIn("Technical Rating", rendered)

    def test_sell_directional_return_is_negative_when_price_rises(self):
        from scanner import update_archived_signal_tracking
        from datetime import datetime, timezone
        state = {"saved_signals": [{
            "symbol": "PF_TEST", "side": "SELL", "price": 100.0,
            "created_at_utc": "2026-12-31T00:00:00+00:00",
            "stop_loss": 110.0, "tp_24h": 80.0,
        }]}
        now = datetime(2026, 12, 31, 6, 0, tzinfo=timezone.utc)
        self.assertTrue(update_archived_signal_tracking(state, {"PF_TEST": 103.0}, now))
        self.assertAlmostEqual(state["saved_signals"][0]["movement_6h_pct"], -3.0)

    def test_archived_tracking_keeps_percentages_running_after_first_touch_and_tracks_both_levels(self):
        from scanner import update_archived_signal_tracking
        from datetime import datetime, timezone
        state = {"saved_signals": [{
            "symbol": "PF_TEST", "side": "BUY", "price": 100.0,
            "created_at_utc": "2026-12-30T00:00:00+00:00",
            "stop_loss": 95.0, "tp_24h": 105.0,
        }]}
        saved = state["saved_signals"][0]
        six_hours = datetime(2026, 12, 30, 6, 5, tzinfo=timezone.utc)
        self.assertTrue(update_archived_signal_tracking(state, {"PF_TEST": 106.0}, six_hours))
        self.assertIn("take_profit_touched_at_tehran", saved)
        self.assertNotIn("stop_loss_touched_at_tehran", saved)
        self.assertAlmostEqual(saved["movement_6h_pct"], 6.0)
        first_tp = saved["take_profit_touched_at_tehran"]

        twelve_hours = datetime(2026, 12, 30, 12, 5, tzinfo=timezone.utc)
        self.assertTrue(update_archived_signal_tracking(state, {"PF_TEST": 103.0}, twelve_hours))
        self.assertAlmostEqual(saved["movement_12h_pct"], 3.0)
        self.assertEqual(saved["take_profit_touched_at_tehran"], first_tp)

        twenty_four_hours = datetime(2026, 12, 31, 0, 5, tzinfo=timezone.utc)
        self.assertTrue(update_archived_signal_tracking(state, {"PF_TEST": 94.0}, twenty_four_hours))
        self.assertAlmostEqual(saved["movement_24h_pct"], -6.0)
        self.assertEqual(saved["take_profit_touched_at_tehran"], first_tp)
        self.assertIn("stop_loss_touched_at_tehran", saved)

    def test_old_signal_uses_saved_checkpoint_prices_not_today_price(self):
        from scanner import update_archived_signal_tracking
        from datetime import datetime, timezone
        state = {"saved_signals": [{
            "symbol": "PF_TEST", "side": "BUY", "price": 100.0,
            "created_at_utc": "2026-12-27T00:00:00+00:00",
            "price_6h": 103.0, "price_12h": 102.0, "price_24h": 104.0,
            "stop_loss": 90.0, "tp_24h": 120.0,
        }]}
        now = datetime(2026, 12, 31, 0, 0, tzinfo=timezone.utc)
        self.assertTrue(update_archived_signal_tracking(state, {"PF_TEST": 150.0}, now))
        saved = state["saved_signals"][0]
        self.assertAlmostEqual(saved["movement_6h_pct"], 3.0)
        self.assertAlmostEqual(saved["movement_12h_pct"], 2.0)
        self.assertAlmostEqual(saved["movement_24h_pct"], 4.0)

    def test_saved_signals_are_grouped_by_tehran_day_and_separated(self):
        from scanner import _saved_signal_day, format_saved_signal
        a = {"symbol": "PF_A", "side": "BUY", "price": 10, "created_at_tehran": "2026-12-31 00:01:00"}
        b = {"symbol": "PF_B", "side": "SELL", "price": 20, "created_at_tehran": "2027-01-01 00:00:00"}
        self.assertEqual(_saved_signal_day(a), "2026-12-31")
        self.assertEqual(_saved_signal_day(b), "2027-01-01")
        self.assertTrue(format_saved_signal(a).startswith("🟢 PF_A"))

if __name__ == "__main__":
    unittest.main()


class OscillatorAlignmentTests(unittest.TestCase):
    def test_rsi_and_macd_both_must_match_direction(self):
        from scanner import oscillator_positions_match_side
        self.assertTrue(oscillator_positions_match_side({
            "side": "BUY", "rsi_value": 61, "rsi_signal": 55, "macd_hist_slope": 0.2,
            "macd_value": 0.8, "macd_signal": 0.4,
        }))
        self.assertTrue(oscillator_positions_match_side({
            "side": "SELL", "rsi_value": 39, "rsi_signal": 44, "macd_hist_slope": -0.2,
            "macd_value": -0.8, "macd_signal": -0.4,
        }))
        self.assertFalse(oscillator_positions_match_side({
            "side": "BUY", "rsi_value": 61, "rsi_signal": 55, "macd_hist_slope": -0.2,
            "macd_value": 0.2, "macd_signal": 0.4,
        }))
        self.assertFalse(oscillator_positions_match_side({
            "side": "SELL", "rsi_value": 39, "rsi_signal": 44, "macd_hist_slope": 0.2,
            "macd_value": -0.2, "macd_signal": -0.4,
        }))

    def test_frozen_discovery_macd_alignment_survives_later_live_line_recross(self):
        from scanner import macd_position_matches_side
        candidate = {
            "side": "BUY",
            "macd_setup_value": 0.8, "macd_setup_signal": 0.4,
            "macd_setup_hist_slope": 0.2,
            # Live values have since crossed down, but the confirmed setup evidence is fixed.
            "macd_value": 0.2, "macd_signal": 0.4, "macd_hist_slope": -0.1,
        }
        self.assertTrue(macd_position_matches_side(candidate))

    def test_rank_and_persistence_reject_candidates_with_macd_in_wrong_direction(self):
        from scanner import rank_candidates, save_candidates, load_candidates
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        rows = [
            {"symbol": "PF_BUY_OK", "side": "BUY", "rsi_value": 60, "rsi_signal": 50,
             "macd_value": 1.0, "macd_signal": 0.5, "macd_hist_slope": 0.1, "rank_score": 1.0,
             "macd_cross": "2026-12-28T09:00:00Z", "macd_cross_value": -0.1, "macd_cross_signal": -0.2, "in_zone": True,
             "distance_from_24h_extreme_pct": 0.5},
            {"symbol": "PF_BUY_BAD_MACD", "side": "BUY", "rsi_value": 60, "rsi_signal": 50,
             "macd_value": 0.4, "macd_signal": 0.5, "macd_hist_slope": -0.1, "rank_score": 1.0,
             "distance_from_24h_extreme_pct": 0.5},
            {"symbol": "PF_SELL_OK", "side": "SELL", "rsi_value": 40, "rsi_signal": 50,
             "macd_value": -1.0, "macd_signal": -0.5, "macd_hist_slope": -0.1, "rank_score": 1.0,
             "macd_cross": "2026-12-28T09:00:00Z", "macd_cross_value": 0.1, "macd_cross_signal": 0.2, "in_zone": True,
             "distance_from_24h_extreme_pct": 0.5},
            {"symbol": "PF_SELL_BAD_MACD", "side": "SELL", "rsi_value": 40, "rsi_signal": 50,
             "macd_value": -0.4, "macd_signal": -0.5, "macd_hist_slope": 0.1, "rank_score": 1.0,
             "distance_from_24h_extreme_pct": 0.5},
        ]
        ranked = rank_candidates(rows)
        self.assertEqual({x["symbol"] for x in ranked}, {"PF_BUY_OK", "PF_SELL_OK"})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "top10.json"
            with patch("scanner.CANDIDATES_FILE", path):
                save_candidates(rows)
                snapshot = load_candidates()
            self.assertEqual({x["symbol"] for x in snapshot["candidates"]},
                             {"PF_BUY_OK", "PF_SELL_OK"})

    def test_missing_nan_or_equal_macd_is_rejected(self):
        from scanner import oscillator_positions_match_side
        base = {"side": "BUY", "rsi_value": 60, "rsi_signal": 50,
                "macd_value": 1.0, "macd_signal": 0.5, "macd_hist_slope": 0.1}
        for patch in (
            {"macd_hist_slope": None}, {"macd_hist_slope": float("nan")},
            {"macd_hist_slope": 0.0}, {"macd_hist_slope": -0.1},
        ):
            self.assertFalse(oscillator_positions_match_side({**base, **patch}))

    def test_legacy_rsi_cross_snapshot_is_recovered_from_exact_closed_candle(self):
        from scanner import cross_snapshot_from_indicators
        index = pd.date_range("2026-01-01", periods=4, freq="h", tz="UTC")
        d = pd.DataFrame({
            "rsi": [30.0, 40.0, 42.0, 43.0],
            "rsi_sig": [35.0, 35.0, 36.0, 37.0],
            "close": [99.0, 98.0, 98.5, 99.0],
            "lr_mid": [100.0, 100.0, 100.0, 100.0],
        }, index=index)
        recovered = cross_snapshot_from_indicators(d, "BUY", index[1].isoformat())
        self.assertEqual(recovered["rsi_cross_price"], 98.0)
        self.assertEqual(recovered["rsi_cross_lr_mid"], 100.0)
        self.assertEqual(recovered["rsi_cross_axis_position"], "زیر RSI 50")
        self.assertEqual(cross_snapshot_from_indicators(d, "SELL", index[1].isoformat()), {})

    def test_same_active_setup_refreshes_rsi_cross_evidence_without_resetting_box(self):
        from scanner import update_active_setups
        now = pd.Timestamp("2026-12-28T12:00:00Z")
        original_box_time = "2026-12-28T10:00:00+00:00"
        state = {"active_setups": {"PF_TEST": {
            "side": "BUY", "rsi_cross": "cross-time", "identity": "BUY:cross-time",
            "setup_time": "cross-time", "box_created_at": original_box_time,
            "zone_low": 99.0, "zone_high": 101.0,
            "rsi_value": 55.0, "rsi_signal": 50.0,
        }}}
        detected = {
            "side": "BUY", "rsi_cross": "cross-time", "setup_time": "cross-time",
            "rsi_cross_price": 99.5, "rsi_cross_lr_mid": 100.5,
            "rsi_cross_rsi": 49.0, "rsi_cross_signal": 49.0,
            "rsi_cross_axis_position": "زیر RSI 50",
            "macd_cross": "2026-12-28T09:00:00+00:00",
            "macd_cross_value": -0.1, "macd_cross_signal": -0.2,
            "macd_cross_zero_position": "زیر صفر",
            "macd_value": 1.0, "macd_signal": 0.5, "macd_direction": "BUY",
        }
        result = update_active_setups(
            state, detected, "PF_TEST", 100.0, 0.2,
            rsi_value=55.0, rsi_signal=50.0,
            macd_value=1.0, macd_signal=0.5, macd_hist_slope=0.1,
            require_rsi=True, require_macd=True, now=now,
        )
        self.assertEqual(result["rsi_cross_price"], 99.5)
        self.assertEqual(result["rsi_cross_lr_mid"], 100.5)
        self.assertEqual(result["rsi_cross_axis_position"], "زیر RSI 50")
        self.assertEqual(result["box_created_at"], original_box_time)
        self.assertEqual((result["zone_low"], result["zone_high"]), (99.0, 101.0))

    def test_active_setup_requires_histogram_and_macd_lines_to_reverse_before_removal(self):
        from scanner import update_active_setups
        now = pd.Timestamp("2026-12-28T10:00:00Z")
        detected = {"side": "BUY", "rsi_cross": "2026-12-28T09:00:00Z",
                    "setup_time": "2026-12-28T09:00:00Z",
                    "zone_low": 99.0, "zone_high": 101.0}
        # Histogram weakening alone, or a flat histogram, preserves the setup.
        for hist_slope, macd_value, macd_signal in (
            (-0.1, 0.8, 0.5), (0.0, 0.8, 0.5),
        ):
            state = {"active_setups": {}}
            result = update_active_setups(
                state, detected, "PF_TEST", 100.0, 0.1,
                rsi_value=60.0, rsi_signal=50.0,
                macd_value=macd_value, macd_signal=macd_signal,
                macd_hist_slope=hist_slope,
                now=now, require_rsi=True, require_macd=True,
            )
            self.assertIsNotNone(result)
            self.assertIn("PF_TEST", state["active_setups"])

        # A real bearish MACD line reversal plus bearish histogram slope removes BUY.
        state = {"active_setups": {}}
        result = update_active_setups(
            state, detected, "PF_TEST", 100.0, 0.1,
            rsi_value=60.0, rsi_signal=50.0,
            macd_value=0.4, macd_signal=0.5, macd_hist_slope=-0.1,
            now=now, require_rsi=True, require_macd=True,
        )
        self.assertIsNone(result)
        self.assertNotIn("PF_TEST", state["active_setups"])

        # SELL behavior is symmetric.
        detected_sell = {**detected, "side": "SELL"}
        state = {"active_setups": {}}
        result = update_active_setups(
            state, detected_sell, "PF_TEST", 100.0, -0.1,
            rsi_value=40.0, rsi_signal=50.0,
            macd_value=-0.4, macd_signal=-0.5, macd_hist_slope=0.1,
            now=now, require_rsi=True, require_macd=True,
        )
        self.assertIsNone(result)
        self.assertNotIn("PF_TEST", state["active_setups"])

        # Missing MACD data remains a temporary gap, not a deletion.
        state = {"active_setups": {}}
        update_active_setups(
            state, detected, "PF_TEST", 100.0, 0.1,
            rsi_value=60.0, rsi_signal=50.0,
            macd_value=0.8, macd_signal=0.5, macd_hist_slope=0.1,
            now=now, require_rsi=True, require_macd=True,
        )
        result = update_active_setups(
            state, None, "PF_TEST", 100.0, 0.1,
            rsi_value=60.0, rsi_signal=50.0,
            macd_value=None, macd_signal=None, macd_hist_slope=None,
            now=now, require_rsi=True, require_macd=True,
        )
        self.assertIsNone(result)
        self.assertIn("PF_TEST", state["active_setups"])

    def test_unknown_rsi_does_not_delete_a_valid_active_setup(self):
        from scanner import update_active_setups
        now = pd.Timestamp("2026-12-28T10:00:00Z")
        state = {"active_setups": {"PF_TEST": {
            "side": "BUY", "identity": "BUY:existing",
            "rsi_cross": "2026-12-28T09:00:00Z",
            "setup_time": "2026-12-28T09:00:00Z",
            "box_created_at": "2026-12-28T09:00:00Z",
            "zone_low": 99.0, "zone_high": 101.0,
        }}}
        result = update_active_setups(
            state, None, "PF_TEST", 100.0, 0.1,
            rsi_value=float("nan"), rsi_signal=50.0,
            macd_value=0.8, macd_signal=0.4,
            now=now, require_rsi=True, require_macd=True,
        )
        self.assertIsNone(result)
        self.assertIn("PF_TEST", state["active_setups"])

    def test_rsi_matches_nexus_smma_seed_and_signal_sma(self):
        from scanner import indicators
        closes = [100.0 + ((i * 7) % 11) * 0.23 - i * 0.015 for i in range(40)]
        frame = pd.DataFrame({"close": closes})
        result = indicators(frame)
        gains, losses = [0.0], [0.0]
        for a, b in zip(frame.close.iloc[:-1], frame.close.iloc[1:]):
            gains.append(max(float(b - a), 0.0))
            losses.append(max(float(a - b), 0.0))
        def smma(values, n=14):
            out = [values[0]]
            for value in values[1:]:
                out.append((out[-1] * (n - 1) + value) / n)
            return out
        ag, al = smma(gains), smma(losses)
        expected = [50.0 if g + loss == 0 else 100.0 if loss == 0
                    else 100.0 - 100.0 / (1.0 + g / loss) for g, loss in zip(ag, al)]
        self.assertAlmostEqual(result.rsi.iloc[-1], expected[-1], places=10)
        self.assertAlmostEqual(result.rsi_sig.iloc[-1], sum(expected[-9:]) / 9, places=10)


class HourlyFilterDiagnosticsTests(unittest.TestCase):
    def _frame(self, slope=0.2):
        index = pd.date_range("2026-01-01", periods=5, freq="h", tz="UTC")
        return pd.DataFrame({
            "lr_mid": [100.0] * 5, "lr_slope_pct": [slope] * 5,
            "close": [99.0 if slope > 0 else 101.0] * 5,
            "rsi": ([30.0, 30.0, 30.0, 30.0, 40.0] if slope > 0
                    else [60.0, 60.0, 60.0, 60.0, 40.0]),
            "rsi_sig": ([35.0] * 5 if slope > 0 else [55.0] * 5),
            "macd": ([-2.0, -2.0, -2.0, -2.0, -1.0] if slope > 0
                     else [2.0, 2.0, 2.0, 2.0, 1.0]),
            "macd_sig": ([-1.5] * 5 if slope > 0 else [1.5] * 5),
            "macd_hist": ([-0.5, -0.5, -0.4, -0.3, -0.2] if slope > 0 else [-0.5, -0.5, -0.6, -0.7, -0.8]),
            "macd_hist_slope": ([0.0, 0.0, 0.1, 0.1, 0.1] if slope > 0 else [0.0, 0.0, -0.1, -0.1, -0.1]),
        }, index=index)

    def test_buy_diagnostic_counts_direction_position_cross_and_macd(self):
        from scanner import hourly_filter_diagnostic
        d = self._frame(0.2)
        result = hourly_filter_diagnostic(d)
        self.assertEqual(result["side"], "BUY")
        self.assertEqual(result["rsi_position"], "aligned")
        self.assertEqual(result["rsi_cross"], "formed")
        self.assertEqual(result["macd_position"], "aligned")

    def test_sell_diagnostic_is_symmetric(self):
        from scanner import hourly_filter_diagnostic
        d = self._frame(-0.2)
        result = hourly_filter_diagnostic(d)
        self.assertEqual(result["side"], "SELL")
        self.assertEqual(result["rsi_position"], "aligned")
        self.assertEqual(result["rsi_cross"], "formed")
        self.assertEqual(result["macd_position"], "aligned")

    def test_latest_missing_rsi_or_macd_is_unknown_not_backfilled_from_previous_candle(self):
        from scanner import hourly_filter_diagnostic
        d = self._frame(0.2)
        d.iloc[-1, d.columns.get_loc("rsi")] = float("nan")
        d.iloc[-1, d.columns.get_loc("macd")] = float("nan")
        d.iloc[-1, d.columns.get_loc("macd_hist")] = float("nan")
        d.iloc[-1, d.columns.get_loc("macd_hist_slope")] = float("nan")
        result = hourly_filter_diagnostic(d)
        self.assertEqual(result["rsi_position"], "unknown")
        self.assertEqual(result["macd_position"], "unknown")

    def test_missing_rsi_in_cross_window_is_reported_unknown(self):
        from scanner import hourly_filter_diagnostic
        d = self._frame(0.2)
        d.iloc[-2, d.columns.get_loc("rsi")] = float("nan")
        result = hourly_filter_diagnostic(d)
        self.assertEqual(result["rsi_cross"], "unknown")

    def test_summary_separates_buy_and_sell_filter_counts(self):
        from scanner import summarize_filter_diagnostics
        rows = {
            "A": {"side": "BUY", "rsi_position": "aligned", "rsi_cross": "formed", "macd_position": "aligned"},
            "B": {"side": "BUY", "rsi_position": "unknown", "rsi_cross": "unknown", "macd_position": "unknown"},
            "C": {"side": "SELL", "rsi_position": "opposed", "rsi_cross": "not_formed", "macd_position": "aligned"},
        }
        summary = summarize_filter_diagnostics(rows)
        self.assertEqual(summary["BUY"]["logreg_direction"], 2)
        self.assertEqual(summary["BUY"]["rsi_position_aligned"], 1)
        self.assertEqual(summary["BUY"]["rsi_position_unknown"], 1)
        self.assertEqual(summary["BUY"]["rsi_passed"], 1)
        self.assertEqual(summary["BUY"]["macd_unknown"], 0)
        self.assertEqual(summary["BUY"]["macd_aligned"], 1)
        self.assertEqual(summary["SELL"]["logreg_direction"], 1)
        self.assertEqual(summary["SELL"]["rsi_cross_not_formed"], 1)
        self.assertEqual(summary["SELL"]["rsi_passed"], 0)
        self.assertEqual(summary["SELL"]["macd_aligned"], 0)


    def test_flat_price_does_not_fabricate_neutral_rsi(self):
        from scanner import indicators
        from scanner import LOOKBACK
        index = pd.date_range("2026-01-01", periods=LOOKBACK + 30, freq="h", tz="UTC")
        frame = pd.DataFrame({
            "close": [100.0] * len(index), "open": [100.0] * len(index),
            "high": [100.0] * len(index), "low": [100.0] * len(index),
            "volume": [1.0] * len(index),
        }, index=index)
        calculated = indicators(frame)
        self.assertEqual(calculated["rsi"].iloc[-1], 50.0)
        self.assertEqual(calculated["rsi_sig"].iloc[-1], 50.0)

    def test_indicator_snapshot_keeps_macd_when_rsi_is_unknown(self):
        from scanner import indicator_line_snapshot
        frame = pd.DataFrame([{
            "rsi": float("nan"), "rsi_sig": float("nan"),
            "macd": 1.2, "macd_sig": 0.8,
        }])
        snapshot = indicator_line_snapshot(frame)
        self.assertIsNone(snapshot["rsi_value"])
        self.assertEqual(snapshot["macd_value"], 1.2)
        self.assertEqual(snapshot["macd_signal"], 0.8)


class NexusFormulaParityTests(unittest.TestCase):
    def test_macd_uses_nexus_sma_seeded_ema_streams(self):
        from scanner import indicators
        close = [100.0 + i * 0.17 + ((i % 7) - 3) * 0.31 for i in range(420)]
        frame = pd.DataFrame({"close": close})
        got = indicators(frame)

        def ema(values, n):
            if len(values) < n:
                return []
            alpha = 2.0 / (n + 1.0)
            out = [sum(values[:n]) / n]
            for value in values[n:]:
                out.append(alpha * value + (1.0 - alpha) * out[-1])
            return out

        fast, slow = ema(close, 12), ema(close, 26)
        line = [a - b for a, b in zip(fast[-len(slow):], slow)]
        signal = ema(line, 9)
        self.assertAlmostEqual(got.macd.iloc[-1], line[-1], places=10)
        self.assertAlmostEqual(got.macd_sig.iloc[-1], signal[-1], places=10)

    def test_local_technical_rating_has_six_timeframes_and_valid_states(self):
        from technical_ratings import TIMEFRAMES, VALID, calculate_local_technical_rating
        self.assertEqual(tuple(TIMEFRAMES), ("5m", "15m", "30m", "1h", "4h", "1d"))
        frame = pd.DataFrame({
            "close": [100.0 + i * 0.1 for i in range(260)],
            "high": [100.5 + i * 0.1 for i in range(260)],
            "low": [99.5 + i * 0.1 for i in range(260)],
            "volume": [1000.0] * 260,
        })
        self.assertIn(calculate_local_technical_rating(frame), VALID)

    def test_technical_rating_is_report_only_and_not_part_of_all_filter_pass(self):
        from scanner import summarize_filter_diagnostics
        diagnostics = {
            "buy_aligned_rating": {
                "side": "BUY", "rsi_position": "aligned", "rsi_cross": "formed",
                "macd_position": "aligned", "technical_rating_position": "aligned",
            },
            "buy_opposed_rating": {
                "side": "BUY", "rsi_position": "aligned", "rsi_cross": "formed",
                "macd_position": "aligned", "technical_rating_position": "opposed",
            },
            "sell_unknown_rating": {
                "side": "SELL", "rsi_position": "aligned", "rsi_cross": "formed",
                "macd_position": "aligned", "technical_rating_position": "unknown",
            },
        }
        result = summarize_filter_diagnostics(diagnostics)
        self.assertEqual(result["BUY"]["technical_rating_aligned"], 1)
        self.assertEqual(result["BUY"]["technical_rating_opposed"], 1)
        self.assertEqual(result["BUY"]["all_oscillator_filters_pass"], 2)
        self.assertEqual(result["SELL"]["technical_rating_unknown"], 1)
        self.assertEqual(result["SELL"]["all_oscillator_filters_pass"], 1)

    def test_technical_rating_direction_is_audited_separately_for_buy_and_sell(self):
        from scanner import hourly_filter_diagnostic
        index = pd.date_range("2026-01-01", periods=5, freq="h", tz="UTC")
        frame = pd.DataFrame({
            "lr_slope_pct": [0.2] * 5, "lr_mid": [100.0] * 5,
            "close": [99.0] * 5, "rsi": [30, 30, 30, 30, 40],
            "rsi_sig": [35] * 5, "macd": [-2, -2, -2, -2, -1],
            "macd_sig": [-1.5] * 5,
        }, index=index)
        aligned = hourly_filter_diagnostic(frame, {"status": "ok", "ratings": {"1h": "BULLISH"}})
        opposed = hourly_filter_diagnostic(frame, {"status": "ok", "ratings": {"1h": "BEARISH"}})
        unknown = hourly_filter_diagnostic(frame, {"status": "unavailable", "ratings": {"1h": None}})
        self.assertEqual(aligned["technical_rating_position"], "aligned")
        self.assertEqual(opposed["technical_rating_position"], "opposed")
        self.assertEqual(unknown["technical_rating_position"], "unknown")



class FourCandleRsiPositionTests(unittest.TestCase):
    def _frame(self, rsi, signal, side="BUY", close=None):
        n = len(rsi)
        index = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
        close = close or ([99.0] * n if side == "BUY" else [101.0] * n)
        return pd.DataFrame({
            "lr_slope_pct": [0.2 if side == "BUY" else -0.2] * n,
            "lr_mid": [100.0] * n, "close": close,
            "rsi": rsi, "rsi_sig": signal,
            "macd": [1.0 if side == "BUY" else -1.0] * n,
            "macd_sig": [0.5 if side == "BUY" else -0.5] * n,
        }, index=index)

    def test_buy_requires_both_positions_in_four_candles_and_rsi_above_on_last(self):
        from scanner import hourly_filter_diagnostic
        d = self._frame([30, 34, 38, 42], [35, 35, 35, 35])
        result = hourly_filter_diagnostic(d)
        self.assertEqual(result["rsi_position"], "aligned")
        self.assertEqual(result["rsi_cross"], "formed")
        self.assertEqual(result["rsi_cross_time"], d.index[2].isoformat())

    def test_sell_requires_both_positions_in_four_candles_and_signal_above_on_last(self):
        from scanner import hourly_filter_diagnostic
        d = self._frame([70, 66, 62, 58], [65, 65, 65, 65], side="SELL")
        result = hourly_filter_diagnostic(d)
        self.assertEqual(result["rsi_position"], "aligned")
        self.assertEqual(result["rsi_cross"], "formed")

    def test_buy_rejected_when_all_four_candles_have_rsi_above_signal(self):
        from scanner import hourly_filter_diagnostic
        d = self._frame([38, 39, 40, 42], [35, 35, 35, 35])
        self.assertEqual(hourly_filter_diagnostic(d)["rsi_cross"], "not_formed")

    def test_buy_rejected_when_last_candle_finishes_with_signal_above_rsi(self):
        from scanner import hourly_filter_diagnostic
        d = self._frame([30, 40, 38, 34], [35, 35, 35, 35])
        result = hourly_filter_diagnostic(d)
        self.assertEqual(result["rsi_position"], "opposed")
        self.assertEqual(result["rsi_cross"], "not_formed")

    def test_sell_rejected_when_last_candle_finishes_with_rsi_above_signal(self):
        from scanner import hourly_filter_diagnostic
        d = self._frame([70, 60, 62, 68], [65, 65, 65, 65], side="SELL")
        result = hourly_filter_diagnostic(d)
        self.assertEqual(result["rsi_position"], "opposed")
        self.assertEqual(result["rsi_cross"], "not_formed")

    def test_transition_candle_must_remain_on_the_correct_logreg_side(self):
        from scanner import hourly_filter_diagnostic
        d = self._frame([30, 30, 40, 42], [35, 35, 35, 35],
                        close=[99, 99, 101, 99])
        self.assertEqual(hourly_filter_diagnostic(d)["rsi_cross"], "formed")


class FilterReportButtonTests(unittest.TestCase):
    def test_report_menu_has_scan_filter_button(self):
        from scanner import report_menu_keyboard
        keyboard = report_menu_keyboard([])["inline_keyboard"]
        callbacks = [button["callback_data"] for row in keyboard for button in row]
        self.assertIn("report|filters", callbacks)

    def test_filter_report_separates_buy_and_sell(self):
        from scanner import format_filter_report
        report = format_filter_report({
            "updated_at_tehran": "2026-12-28 12:00:00",
            "scanned_symbols": 120,
            "filter_diagnostics": {
                "BUY": {"logreg_direction": 60, "rsi_position_aligned": 20,
                        "rsi_position_opposed": 10, "rsi_position_unknown": 2,
                        "rsi_cross_formed": 8, "rsi_cross_not_formed": 22,
                        "rsi_cross_unknown": 2, "macd_aligned": 12,
                        "macd_opposed": 15, "macd_unknown": 5,
                        "technical_rating_aligned": 9, "technical_rating_opposed": 11,
                        "technical_rating_unknown": 2, "all_oscillator_filters_pass": 5},
                "SELL": {"logreg_direction": 60, "rsi_position_aligned": 18,
                         "rsi_position_opposed": 12, "rsi_position_unknown": 1,
                         "rsi_cross_formed": 7, "rsi_cross_not_formed": 24,
                         "rsi_cross_unknown": 1, "macd_aligned": 13,
                         "macd_opposed": 14, "macd_unknown": 4,
                         "technical_rating_aligned": 8, "technical_rating_opposed": 12,
                         "technical_rating_unknown": 1, "all_oscillator_filters_pass": 4},
            },
        })
        self.assertIn("BUY | شیب مثبت", report)
        self.assertIn("SELL | شیب منفی", report)
        self.assertIn("قبول 8 | رد 22 | نامشخص 2", report)
        self.assertIn("قبول 7 | رد 24 | نامشخص 1", report)
        self.assertIn("عبور از تمام فیلترهای 1h: 5", report)
        self.assertIn("عبور از تمام فیلترهای 1h: 4", report)


class TenMinuteTriggerTests(unittest.TestCase):
    def test_aggregate_10m_uses_complete_closed_5m_pairs(self):
        from scanner import aggregate_10m_candles
        index = pd.date_range('2026-01-01T00:00:00Z', periods=6, freq='5min')
        frame = pd.DataFrame({'open':[1,2,3,4,5,6], 'high':[2,3,4,5,6,7], 'low':[0,1,2,3,4,5], 'close':[1.5,2.5,3.5,4.5,5.5,6.5], 'volume':[10,20,30,40,50,60]}, index=index)
        result = aggregate_10m_candles(frame, pd.Timestamp('2026-01-01T00:31:00Z'))
        self.assertEqual(len(result), 3)
        self.assertEqual(result.iloc[0]['open'], 1)
        self.assertEqual(result.iloc[0]['close'], 2.5)
        self.assertEqual(result.iloc[0]['volume'], 30)

    def test_aggregate_10m_drops_incomplete_pair(self):
        from scanner import aggregate_10m_candles
        index = pd.to_datetime(['2026-01-01T00:00:00Z','2026-01-01T00:05:00Z','2026-01-01T00:10:00Z'])
        frame = pd.DataFrame({'open':[1,2,3], 'high':[2,3,4], 'low':[0,1,2], 'close':[1.5,2.5,3.5], 'volume':[10,20,30]}, index=index)
        result = aggregate_10m_candles(frame, pd.Timestamp('2026-01-01T00:21:00Z'))
        self.assertEqual(len(result), 1)
        self.assertEqual(result.index[0], pd.Timestamp('2026-01-01T00:00:00Z'))

    def test_five_minute_trigger_is_available(self):
        from scanner import trigger_5m
        self.assertTrue(callable(trigger_5m))


class SmartEntryTriggerTests(unittest.TestCase):
    def test_two_closed_histogram_tips_define_hourly_macd_direction(self):
        from scanner import histogram_tip_slope, histogram_tip_slope_matches_side
        self.assertAlmostEqual(histogram_tip_slope([0.2, 0.5]), 0.3)
        self.assertTrue(histogram_tip_slope_matches_side([0.2, 0.5], "BUY"))
        self.assertTrue(histogram_tip_slope_matches_side([-0.2, -0.5], "SELL"))
        self.assertFalse(histogram_tip_slope_matches_side([0.5, 0.2], "BUY"))
        self.assertFalse(histogram_tip_slope_matches_side([-0.5, -0.2], "SELL"))
        self.assertFalse(histogram_tip_slope_matches_side([0.2, 0.2], "BUY"))
        self.assertIsNone(histogram_tip_slope([0.2]))

    def test_hourly_box_reentry_rechecks_live_histogram_slope_and_rsi_only(self):
        from scanner import hourly_box_reentry_matches_side
        buy = pd.DataFrame({"macd_hist": [-0.5, -0.3], "rsi": [42.0, 55.0],
                            "rsi_sig": [45.0, 50.0], "macd": [-2.0, -2.0],
                            "macd_sig": [-1.0, -1.0]})
        sell = pd.DataFrame({"macd_hist": [0.5, 0.3], "rsi": [58.0, 45.0],
                             "rsi_sig": [55.0, 50.0], "macd": [2.0, 2.0],
                             "macd_sig": [1.0, 1.0]})
        self.assertTrue(hourly_box_reentry_matches_side({"side": "BUY"}, buy))
        self.assertTrue(hourly_box_reentry_matches_side({"side": "SELL"}, sell))
        buy_bad_rsi = buy.copy()
        buy_bad_rsi.loc[1, ["rsi", "rsi_sig"]] = [49.0, 50.0]
        self.assertFalse(hourly_box_reentry_matches_side({"side": "BUY"}, buy_bad_rsi))
        buy_bad_slope = buy.copy()
        buy_bad_slope.loc[1, "macd_hist"] = -0.6
        self.assertFalse(hourly_box_reentry_matches_side({"side": "BUY"}, buy_bad_slope))
        sell_bad_rsi = sell.copy()
        sell_bad_rsi.loc[1, ["rsi", "rsi_sig"]] = [51.0, 50.0]
        self.assertFalse(hourly_box_reentry_matches_side({"side": "SELL"}, sell_bad_rsi))
        sell_bad_slope = sell.copy()
        sell_bad_slope.loc[1, "macd_hist"] = 0.6
        self.assertFalse(hourly_box_reentry_matches_side({"side": "SELL"}, sell_bad_slope))

    def test_15m_and_5m_trigger_rules_are_macd_histogram_only(self):
        from unittest.mock import patch
        from scanner import trigger_15m, trigger_5m
        idx15 = pd.date_range("2026-01-01T00:00:00Z", periods=6, freq="15min")
        frame15 = pd.DataFrame({"close": [100.0] * 6, "ema20": [float("nan")] * 6,
                                "volume": [0.0] * 6}, index=idx15)
        hist15 = pd.DataFrame({"macd_hist": [0.8, 0.4, 0.1, 0.3, 0.6, 0.9]}, index=idx15)
        with patch("scanner.macd_histogram_only", return_value=hist15):
            self.assertIsNotNone(trigger_15m(frame15, "BUY", now=idx15[-1] + pd.Timedelta(minutes=15)))
        idx5 = pd.date_range("2026-01-01T02:00:00Z", periods=2, freq="5min")
        frame5 = pd.DataFrame({"close": [1.0, 1.0], "volume": [0.0, 0.0],
                               "ema9": [float("nan")] * 2, "ema21": [float("nan")] * 2}, index=idx5)
        hist5 = pd.DataFrame({"macd_hist": [-0.2, 0.3]}, index=idx5)
        with patch("scanner.macd_histogram_only", return_value=hist5):
            self.assertIsNotNone(trigger_5m(frame5, "BUY", now=idx5[-1] + pd.Timedelta(minutes=5)))


class LogRegRsiCrossoverDirectionTests(unittest.TestCase):
    def _frame(self, side):
        index = pd.date_range("2026-12-28T00:00:00Z", periods=4, freq="1h")
        if side == "BUY":
            return pd.DataFrame({
                "rsi": [40.0, 40.0, 47.0, 49.0],
                "rsi_sig": [45.0, 45.0, 43.0, 44.0],
                "close": [103.0, 103.0, 103.0, 103.0],
                "lr_mid": [100.0] * 4,
            }, index=index)
        return pd.DataFrame({
            "rsi": [60.0, 60.0, 53.0, 51.0],
            "rsi_sig": [55.0, 55.0, 57.0, 56.0],
            "close": [97.0, 97.0, 97.0, 97.0],
            "lr_mid": [100.0] * 4,
        }, index=index)

    def test_buy_accepts_cross_below_rsi50_even_when_price_is_above_logreg_midline(self):
        from scanner import find_rsi_transition, rsi_cross_axis_snapshot
        d = self._frame("BUY")
        self.assertGreater(d.close.iloc[2], d.lr_mid.iloc[2])
        self.assertEqual(find_rsi_transition(d, "BUY"), 2)
        snapshot = rsi_cross_axis_snapshot(d, 2)
        self.assertAlmostEqual(snapshot["rsi_cross_fraction"], 5.0 / 9.0)
        self.assertLess(snapshot["rsi_cross_rsi"], 50)
        self.assertAlmostEqual(snapshot["rsi_cross_rsi"], snapshot["rsi_cross_signal"])

    def test_sell_accepts_cross_above_rsi50_even_when_price_is_below_logreg_midline(self):
        from scanner import find_rsi_transition, rsi_cross_axis_snapshot
        d = self._frame("SELL")
        self.assertLess(d.close.iloc[2], d.lr_mid.iloc[2])
        self.assertEqual(find_rsi_transition(d, "SELL"), 2)
        snapshot = rsi_cross_axis_snapshot(d, 2)
        self.assertAlmostEqual(snapshot["rsi_cross_fraction"], 5.0 / 9.0)
        self.assertGreater(snapshot["rsi_cross_rsi"], 50)
        self.assertAlmostEqual(snapshot["rsi_cross_rsi"], snapshot["rsi_cross_signal"])

    def test_buy_cross_at_or_above_rsi50_is_rejected(self):
        from scanner import find_rsi_transition
        d = self._frame("BUY")
        d["rsi"] = [54.0, 54.0, 57.0, 58.0]
        d["rsi_sig"] = [56.0, 56.0, 55.0, 55.0]
        self.assertIsNone(find_rsi_transition(d, "BUY"))

    def test_sell_cross_at_or_below_rsi50_is_rejected(self):
        from scanner import find_rsi_transition
        d = self._frame("SELL")
        d["rsi"] = [46.0, 46.0, 43.0, 42.0]
        d["rsi_sig"] = [44.0, 44.0, 45.0, 45.0]
        self.assertIsNone(find_rsi_transition(d, "SELL"))

    def test_cross_direction_must_match(self):
        from scanner import find_rsi_transition
        self.assertIsNone(find_rsi_transition(self._frame("BUY"), "SELL"))
        self.assertIsNone(find_rsi_transition(self._frame("SELL"), "BUY"))

    def test_signal_gate_uses_rsi50_and_signed_logreg_slope_only(self):
        from scanner import rsi_cross_axis_matches_side
        self.assertTrue(rsi_cross_axis_matches_side({
            "side": "BUY", "rsi_cross_rsi": 43.0, "logreg_slope_pct": 0.2,
            "rsi_cross_price": 101.0, "rsi_cross_lr_mid": 100.0,
        }))
        self.assertTrue(rsi_cross_axis_matches_side({
            "side": "SELL", "rsi_cross_rsi": 57.0, "logreg_slope_pct": -0.2,
            "rsi_cross_price": 99.0, "rsi_cross_lr_mid": 100.0,
        }))
        invalid = (
            {"side": "BUY", "rsi_cross_rsi": 50.0, "logreg_slope_pct": 0.2},
            {"side": "BUY", "rsi_cross_rsi": 55.0, "logreg_slope_pct": 0.2},
            {"side": "SELL", "rsi_cross_rsi": 50.0, "logreg_slope_pct": -0.2},
            {"side": "SELL", "rsi_cross_rsi": 45.0, "logreg_slope_pct": -0.2},
            {"side": "BUY", "rsi_cross_rsi": 43.0, "logreg_slope_pct": -0.2},
            {"side": "SELL", "rsi_cross_rsi": 57.0, "logreg_slope_pct": 0.2},
        )
        for item in invalid:
            with self.subTest(item=item):
                self.assertFalse(rsi_cross_axis_matches_side(item))


class BigBelugaLogRegressionChannelTests(unittest.TestCase):
    def test_nexus_channel_uses_300_candle_log_residual_deviation_and_rsi_overlay(self):
        from charts import log_channel
        import math
        rows = [
            {"close": 100.0 * math.exp(i * 0.001 + math.sin(i / 9.0) * 0.018)}
            for i in range(300)
        ]
        upper, middle, lower, oscillator, signal = log_channel(rows)
        self.assertEqual(len(middle), 300)
        self.assertEqual(len(upper), 300)
        self.assertEqual(len(lower), 300)
        self.assertEqual(len(oscillator), 300)
        self.assertEqual(len(signal), 300)
        self.assertTrue(all(u > m > lo for u, m, lo in zip(upper, middle, lower)))
        self.assertAlmostEqual(
            math.log(upper[-1] / middle[-1]),
            math.log(middle[-1] / lower[-1]),
            places=10,
        )

    def test_channel_requires_full_300_candle_lookback(self):
        from charts import log_channel
        rows = [{"close": 100.0 + i} for i in range(299)]
        self.assertEqual(log_channel(rows), ([], [], [], [], []))

    def test_scanner_logreg_default_is_300_candles(self):
        import scanner
        self.assertEqual(scanner.LOOKBACK, 300)


class CompactTopTenReportTests(unittest.TestCase):
    def test_top10_contains_only_requested_fields_and_independent_rating_dots(self):
        from scanner import format_candidate_report
        report = format_candidate_report({
            "updated_at_tehran": "2026-12-28 17:00:00",
            "candidates": [{
                "symbol": "PF_ETHUSD", "side": "BUY", "average_score": 82.4,
                "hourly_fatigue_score": 24, "rsi_value": 55, "rsi_signal": 50,
                "macd_value": 1.2, "macd_signal": 0.8, "macd_hist_slope": 0.2,
                "technical_ratings_all": {
                    "5m": "BULLISH", "15m": "BEARISH", "30m": "NEUTRAL",
                    "1h": None, "4h": "BULLISH", "1d": "BEARISH",
                },
                "trigger_15m_pass": True, "trigger_5m_pass": False,
            }],
        })
        self.assertIn("🟢 BUY PF_ETHUSD", report)
        self.assertIn("امتیاز میانگین: 82.4/100", report)
        self.assertIn("خستگی 1h: 24/100", report)
        self.assertIn("5m 🟢 | 15m 🔴 | 30m 🟡 | 1h ⚪ | 4h 🟢 | 1d 🔴", report)
        self.assertIn("وضعیت بیت‌کوین | 1h", report)
        self.assertIn("شیب محور میانی LogReg", report)
        self.assertIn("تریگر 15m: ✓ | تریگر 5m: ✗", report)
        self.assertNotIn("موقعیت RSI 1h", report)
        self.assertIn("MACD بیت‌کوین | 1h", report)
        self.assertNotIn("محور میانی LogReg ارز", report)
        self.assertNotIn("باکس", report)

    def test_neutral_or_missing_rating_is_gray(self):
        from scanner import technical_rating_dot
        self.assertEqual(technical_rating_dot("NEUTRAL"), "🟡")
        self.assertEqual(technical_rating_dot(None), "⚪")
        self.assertEqual(technical_rating_dot("BULLISH"), "🟢")
        self.assertEqual(technical_rating_dot("BEARISH"), "🔴")


class AutomaticSignalReportTests(unittest.TestCase):
    def _entry(self, side="BUY"):
        return {
            "side": side, "symbol": "PF_ETHUSD",
            "technical_ratings_all": {
                "5m": "BULLISH", "15m": "BEARISH", "30m": "NEUTRAL",
                "1h": "BULLISH", "4h": "BEARISH", "1d": "BULLISH",
            },
            "price": 100.0, "stop_loss": 98.0, "stop_distance_pct": 2.0,
            "leverage": 15.0, "tp_24h": 105.0, "tp_change_pct": 5.0, "risk_reward": 2.5,
            "logreg_slope_pct": 0.2, "zone_low": 98.0, "zone_high": 99.0,
            "lr_mid": 101.0, "rsi_value": 60.0, "rsi_signal": 55.0,
            "rsi_cross_price": 97.0, "rsi_cross_lr_mid": 99.0,
            "rsi_cross_axis_position": "زیر محور میانی",
            "macd_hist_slope": 0.1, "macd_value": 1.2, "macd_signal": 0.8,
            "hourly_fatigue_score": 20, "hourly_fatigue_status": "clear",
            "hourly_fatigue_evidence_groups": 0,
            "trigger_15m": "2026-12-28T11:45:00+00:00",
            "trigger_5m": "2026-12-28T11:55:00+00:00",
            "rsi_cross": "2026-12-28T09:00:00+00:00",
        }

    def test_trade_setup_is_compact_and_shows_directional_tp_percentage(self):
        from scanner import format_signal_message
        entry = self._entry("BUY")
        entry["tp_change_pct"] = 5.0
        self.assertAlmostEqual(entry["leverage"], 15.0)
        message = format_signal_message(entry, now="2026-12-28T12:00:00Z")
        self.assertIn("📌 ستاپ معاملاتی BUY", message)
        self.assertIn("قیمت ورود: 100", message)
        self.assertIn("حد ضرر: 98", message)
        self.assertIn("فاصله استاپ: 2.00%", message)
        self.assertIn("اهرم محاسباتی: 15.00× (زیان مارجین در استاپ ≈ 30٪)", message)
        self.assertIn("حد سود: 105 (+5.00%)", message)
        self.assertNotIn("شیب علامت‌دار محور میانی LogReg", message)

    def test_invalid_stop_and_leverage_are_reported_without_hiding_signal(self):
        from scanner import format_signal_message
        entry = self._entry("BUY")
        entry.update({
            "stop_loss": None,
            "stop_status": "حد ضرر نامعتبر است",
            "stop_distance_pct": None,
            "leverage": None,
            "leverage_status": "اهرم قابل محاسبه نیست",
        })
        message = format_signal_message(entry, now="2026-12-28T12:00:00Z")
        self.assertTrue(message.startswith("🟢 سیگنال خودکار\n"))
        self.assertIn("حد ضرر: حد ضرر نامعتبر است", message)
        self.assertIn("فاصله استاپ: نامعتبر", message)
        self.assertIn("اهرم محاسباتی: اهرم قابل محاسبه نیست", message)

    def test_sell_setup_shows_negative_tp_percentage(self):
        from scanner import format_signal_message
        entry = self._entry("SELL")
        entry["tp_change_pct"] = -5.0
        entry["tp_24h"] = 95.0
        message = format_signal_message(entry, now="2026-12-28T12:00:00Z")
        self.assertIn("حد سود: 95 (-5.00%)", message)

    def test_signal_starts_with_direction_label_then_six_asset_rating_dots(self):
        from scanner import format_signal_message
        message = format_signal_message(self._entry(), now="2026-12-28T12:00:00Z")
        lines = message.splitlines()
        self.assertEqual(lines[0], "🟢 سیگنال خودکار")
        self.assertEqual(lines[1], "🟢 🔴 🟡 🟢 🔴 🟢 | PF_ETHUSD | تغییر روزانه: ناموجود | ساعتی: ناموجود | ستاپ BUY")
        self.assertLess(message.index("🟢 🔴 🟡 🟢 🔴 🟢"), message.index("PF_ETHUSD"))

    def test_btc_hourly_logreg_slope_adds_double_marker_only_to_aligned_signal(self):
        from scanner import format_signal_message

        buy_up = format_signal_message(self._entry("BUY"), {"btc_lr_slope_pct": 0.12}, now="2026-12-28T12:00:00Z")
        self.assertIn("| 🟢🟢 PF_ETHUSD |", buy_up)
        sell_down = format_signal_message(self._entry("SELL"), {"btc_lr_slope_pct": -0.12}, now="2026-12-28T12:00:00Z")
        self.assertIn("| 🔴🔴 PF_ETHUSD |", sell_down)
        buy_down = format_signal_message(self._entry("BUY"), {"btc_lr_slope_pct": -0.12}, now="2026-12-28T12:00:00Z")
        self.assertIn("| PF_ETHUSD |", buy_down)
        self.assertNotIn("| 🟢🟢 PF_ETHUSD |", buy_down)
        sell_up = format_signal_message(self._entry("SELL"), {"btc_lr_slope_pct": 0.12}, now="2026-12-28T12:00:00Z")
        self.assertIn("| PF_ETHUSD |", sell_up)
        self.assertNotIn("| 🔴🔴 PF_ETHUSD |", sell_up)
        flat = format_signal_message(self._entry("BUY"), {"btc_lr_slope_pct": 0.0}, now="2026-12-28T12:00:00Z")
        self.assertIn("| PF_ETHUSD |", flat)
    def test_sell_signal_uses_red_automatic_label(self):
        from scanner import format_signal_message
        message = format_signal_message(self._entry("SELL"), now="2026-12-28T12:00:00Z")
        self.assertTrue(message.startswith("🔴 سیگنال خودکار\n"))

    def test_elapsed_trigger_and_asset_cross_ages_are_reported(self):
        from scanner import format_signal_message
        message = format_signal_message(self._entry(), now="2026-12-28T12:00:00Z")
        self.assertIn("مدت گذشته از تریگر 15m: 15 دقیقه", message)
        self.assertIn("مدت گذشته از تریگر 5m: 5 دقیقه", message)
        self.assertIn("مدت گذشته از تقاطع RSI یک‌ساعته ارز: 3 ساعت و 0 دقیقه", message)

    def test_btc_context_reports_latest_rsi_side_cross_age_and_six_rating_dots(self):
        from scanner import format_signal_message
        btc = {
            "btc_rsi_direction": "نزولی",
            "btc_rsi_relation": "RSI پایین‌تر از Signal",
            "btc_rsi_value": 44.25,
            "btc_rsi_signal": 51.75,
            "btc_rsi_cross_time": "2026-12-28T10:00:00+00:00",
            "btc_rsi_cross_axis_position": "بالای محور میانی",
            "btc_rsi_cross_price": 101.0,
            "btc_rsi_cross_lr_mid": 100.0,
            "btc_lr_slope_pct": -0.12,
            "btc_lr_slope_direction": "منفی و رو به پایین",
            "btc_technical_ratings_all": {
                "5m": "BEARISH", "15m": "BEARISH", "30m": "NEUTRAL",
                "1h": "BULLISH", "4h": "BEARISH", "1d": "BULLISH",
            },
        }
        message = format_signal_message(self._entry(), btc, now="2026-12-28T12:00:00Z")
        self.assertIn("آخرین تقاطع RSI: 2 ساعت و 0 دقیقه قبل", message)
        self.assertIn("وضعیت فعلی دو خط RSI: RSI 44.25 در برابر Signal 51.75؛ RSI پایین‌تر از Signal", message)
        self.assertIn("Technical Rating بیت‌کوین (5m، 15m، 30m، 1h، 4h، 1d): 🔴 🔴 🟡 🟢 🔴 🟢", message)
        self.assertIn("محل تقاطع: بالای محور میانی", message)
        self.assertIn("شیب محور میانی LogReg: -0.12000% (منفی و رو به پایین)", message)
        self.assertTrue(message.splitlines()[-1].startswith("شش دایره Technical Rating بیت‌کوین"))

    def test_btc_context_includes_latest_close_position_and_hourly_macd(self):
        from scanner import build_btc_signal_context, format_btc_signal_context
        index = pd.date_range("2026-12-28T08:00:00Z", periods=3, freq="1h")
        frame = pd.DataFrame({
            "rsi": [40.0, 60.0, 62.0], "rsi_sig": [50.0, 50.0, 51.0],
            "close": [99.0, 102.0, 103.0], "lr_mid": [100.0, 101.0, 102.0],
            "lr_slope_pct": [0.1, 0.2, 0.3],
            "macd": [-0.8, -0.3, 0.2], "macd_sig": [-0.9, -0.4, 0.1],
            "macd_hist": [0.1, 0.1, 0.1],
        }, index=index)
        context = build_btc_signal_context(frame)
        self.assertEqual(context["btc_last_close_axis_position"], "بالاتر از خط میانی")
        self.assertEqual(context["btc_macd_relation"], "MACD بالاتر از Signal")
        self.assertEqual(context["btc_macd_zero_position"], "مثبت")
        report = format_btc_signal_context(context, now="2026-12-28T12:00:00Z")
        self.assertIn("موقعیت آخرین کندل بسته‌شده 1h", report)
        self.assertIn("MACD بیت‌کوین | 1h", report)
        self.assertIn("MACD بالاتر از Signal", report)
        self.assertIn("هیستوگرام", report)

    def test_latest_rsi_cross_uses_most_recent_closed_candle_transition(self):
        from scanner import latest_rsi_cross_time
        index = pd.date_range("2026-12-28T00:00:00Z", periods=5, freq="1h")
        d = pd.DataFrame({
            "rsi": [40, 60, 65, 45, 40],
            "rsi_sig": [50, 50, 50, 50, 50],
        }, index=index)
        self.assertEqual(latest_rsi_cross_time(d), index[3].isoformat())
        from scanner import latest_rsi_cross_index
        self.assertEqual(latest_rsi_cross_index(d), 3)

    def test_btc_context_extracts_cross_axis_and_logreg_slope(self):
        from scanner import build_btc_signal_context
        index = pd.date_range("2026-12-28T08:00:00Z", periods=3, freq="1h")
        frame = pd.DataFrame({
            "rsi": [40.0, 60.0, 62.0],
            "rsi_sig": [50.0, 50.0, 51.0],
            "close": [99.0, 102.0, 103.0],
            "lr_mid": [100.0, 101.0, 102.0],
            "lr_slope_pct": [0.1, 0.2, 0.3],
        }, index=index)
        context = build_btc_signal_context(frame)
        self.assertEqual(context["btc_rsi_cross_time"], index[1].isoformat())
        self.assertEqual(context["btc_rsi_relation"], "RSI بالاتر از Signal")
        self.assertEqual(context["btc_rsi_value"], 62.0)
        self.assertEqual(context["btc_rsi_signal"], 51.0)
        self.assertEqual(context["btc_rsi_cross_axis_position"], "بالای محور میانی")
        self.assertEqual(context["btc_last_close"], 103.0)
        self.assertEqual(context["btc_last_close_lr_mid"], 102.0)
        self.assertEqual(context["btc_last_close_axis_position"], "بالاتر از خط میانی")
        self.assertEqual(context["btc_macd_value"], None)
        self.assertAlmostEqual(context["btc_lr_slope_pct"], 0.3)

    def test_missing_timestamps_are_reported_as_unknown(self):
        from scanner import elapsed_duration
        self.assertEqual(elapsed_duration(None, now="2026-12-28T12:00:00Z"), "نامشخص")


class StableSignalIdentityTests(unittest.TestCase):
    def test_signal_is_deduplicated_by_original_setup_time_not_scan_candle(self):
        from scanner import signal_already_sent
        state = {
            "saved_signals": [{
                "symbol": "PF_TESTUSD", "side": "BUY",
                "setup_time": "2026-12-28T10:00:00+00:00",
                "hour_candle": "2026-12-28T12:00:00+00:00",
                "signal_key": "PF_TESTUSD:BUY:2026-12-28T12:00:00+00:00",
            }],
        }
        self.assertTrue(signal_already_sent(
            state, "PF_TESTUSD",
            "PF_TESTUSD:BUY:2026-12-28T13:00:00+00:00",
            "BUY", "2026-12-28T10:00:00+00:00",
        ))

    def test_archive_persists_btc_context_and_stable_setup_key(self):
        from scanner import archive_signal
        state = {}
        entry = {
            "symbol": "PF_TESTUSD", "side": "SELL",
            "setup_time": "2026-12-28T10:00:00+00:00",
            "rsi_cross": "2026-12-28T10:00:00+00:00",
        }
        btc = {"btc_rsi_direction": "نزولی", "btc_lr_slope_pct": -0.1}
        self.assertTrue(archive_signal(
            state, entry, "PF_TESTUSD:SELL:2026-12-28T10:00:00+00:00", btc
        ))
        self.assertIn(
            "PF_TESTUSD:SELL:2026-12-28T10:00:00+00:00",
            state["sent_setup_keys"],
        )
        self.assertEqual(state["saved_signals"][0]["btc_context"], btc)


class ReverseRsiInvalidationTests(unittest.TestCase):
    def _frame(self, differences):
        index = pd.date_range("2026-12-30T08:00:00Z", periods=len(differences), freq="1h")
        rsi_values = [50.0 + value for value in differences]
        rsi_values[0] = float("nan")  # Indicator warm-up rows must not hide a later real cross.
        return pd.DataFrame({
            "rsi": rsi_values,
            "rsi_sig": [50.0] * len(differences),
        }, index=index)

    def test_reverse_cross_invalidates_buy_and_sell_setup_and_reserve(self):
        from scanner import invalidate_setup_on_reverse_rsi_cross
        for side, differences in (
            ("BUY", [3.0, 2.0, -1.0, -2.0]),
            ("SELL", [-3.0, -2.0, 1.0, 2.0]),
        ):
            with self.subTest(side=side):
                frame = self._frame(differences)
                symbol = "PF_REVERSE_TEST"
                setup_time = frame.index[0].isoformat()
                setup = {
                    "symbol": symbol, "side": side,
                    "setup_time": setup_time, "rsi_cross": setup_time,
                }
                membership = {
                    "symbol": symbol, "side": side, "setup_time": setup_time,
                    "last_top10_at": frame.index[0].isoformat(),
                }
                state = {
                    "active_setups": {symbol: dict(setup)},
                    "top10_members": [dict(membership)],
                    "top10_reserve": [{**membership, "displaced_at": frame.index[1].isoformat()}],
                }
                self.assertTrue(invalidate_setup_on_reverse_rsi_cross(state, symbol, setup, frame))
                self.assertNotIn(symbol, state["active_setups"])
                self.assertEqual(state["top10_members"], [])
                self.assertEqual(state["top10_reserve"], [])

    def test_line_position_against_setup_without_a_new_cross_does_not_invalidate(self):
        from scanner import invalidate_setup_on_reverse_rsi_cross
        frame = self._frame([-1.0, -2.0, -3.0, -4.0])
        symbol = "PF_NO_REVERSE_CROSS"
        setup_time = frame.index[0].isoformat()
        setup = {
            "symbol": symbol, "side": "BUY",
            "setup_time": setup_time, "rsi_cross": setup_time,
        }
        state = {"active_setups": {symbol: dict(setup)}, "top10_members": [], "top10_reserve": []}
        self.assertFalse(invalidate_setup_on_reverse_rsi_cross(state, symbol, setup, frame))
        self.assertIn(symbol, state["active_setups"])


class TopTenReserveTests(unittest.TestCase):
    def _candidate(self, symbol, rank=1, setup_time="2026-12-28T08:00:00+00:00"):
        return {
            "symbol": symbol, "side": "BUY", "setup_time": setup_time,
            "rank": rank, "average_score": 90.0 - rank,
        }

    def test_only_a_rank_displaced_former_top10_member_enters_reserve(self):
        from scanner import update_top10_reserve
        state = {"top10_members": [{
            "symbol": "PF_OLD", "side": "BUY",
            "setup_time": "2026-12-28T08:00:00+00:00",
            "last_top10_at": "2026-12-28T09:00:00+00:00",
        }]}
        ranked = [self._candidate("PF_NEW", 1), self._candidate("PF_OLD", 11)]
        reserve = update_top10_reserve(
            state, ranked, [ranked[0]], now="2026-12-28T10:00:00Z"
        )
        self.assertEqual([x["symbol"] for x in reserve], ["PF_OLD"])
        self.assertEqual(reserve[0]["last_top10_at"], "2026-12-28T09:00:00+00:00")
        self.assertEqual(reserve[0]["displaced_at"], "2026-12-28T10:00:00+00:00")

    def test_nat_first_entry_uses_valid_snapshot_timestamp_and_preserves_stage_two_state(self):
        from scanner import update_top10_reserve
        previous = self._candidate("PF_OLD", 11)
        previous.update({
            "last_top10_at": pd.NaT,
            "stage2_last_in_zone": False,
            "stage2_return_seen": True,
        })
        latest = self._candidate("PF_OLD", 11)
        latest.update({
            "last_top10_at": "2026-12-30T09:00:00+00:00",
            "stage2_last_in_zone": False,
            "stage2_return_seen": True,
        })
        main = self._candidate("PF_MAIN", 1)
        state = {"top10_members": [previous], "top10_reserve": []}
        reserve = update_top10_reserve(
            state, [main, latest], [main], now="2026-12-30T14:00:00Z"
        )
        self.assertEqual([x["symbol"] for x in reserve], ["PF_OLD"])
        self.assertEqual(reserve[0]["last_top10_at"], "2026-12-30T09:00:00+00:00")
        self.assertFalse(reserve[0]["stage2_last_in_zone"])
        self.assertTrue(reserve[0]["stage2_return_seen"])
        self.assertEqual(reserve[0]["lifecycle_phase"], "stage2_waiting")

    def test_return_to_top10_after_initial_window_does_not_reset_first_entry(self):
        from scanner import update_top10_reserve
        old = self._candidate("PF_OLD", 11)
        old.update({
            "last_top10_at": "2026-12-30T09:00:00+00:00",
            "stage2_last_in_zone": False,
            "stage2_return_seen": False,
        })
        state = {"top10_members": [], "top10_reserve": [old]}
        promoted = self._candidate("PF_OLD", 1)
        reserve = update_top10_reserve(
            state, [promoted], [promoted], now="2026-12-30T14:00:00Z"
        )
        self.assertEqual(reserve, [])
        self.assertEqual(state["top10_members"][0]["last_top10_at"], "2026-12-30T09:00:00+00:00")
        self.assertIsNone(state["top10_members"][0]["reentry_at"])
        self.assertEqual(promoted["lifecycle_phase"], "stage2_waiting")

    def test_hard_invalidated_or_ineligible_setup_is_removed(self):
        from scanner import update_top10_reserve
        old = self._candidate("PF_OLD", 11)
        old.update({"last_top10_at": "2026-12-28T09:00:00+00:00",
                    "displaced_at": "2026-12-28T09:30:00+00:00"})
        state = {"top10_members": [], "top10_reserve": [old]}
        reserve = update_top10_reserve(
            state, [self._candidate("PF_OTHER", 1)],
            [self._candidate("PF_OTHER", 1)], now="2026-12-28T10:00:00Z"
        )
        self.assertEqual(reserve, [])

    def test_return_to_top10_promotes_and_deduplicates_reserve_member(self):
        from scanner import update_top10_reserve
        old = self._candidate("PF_OLD", 11)
        old.update({"last_top10_at": "2026-12-28T09:00:00+00:00",
                    "displaced_at": "2026-12-28T09:30:00+00:00"})
        state = {"top10_members": [], "top10_reserve": [old]}
        promoted = self._candidate("PF_OLD", 1)
        reserve = update_top10_reserve(
            state, [promoted], [promoted], now="2026-12-28T10:00:00Z"
        )
        self.assertEqual(reserve, [])
        self.assertEqual([x["symbol"] for x in state["top10_members"]], ["PF_OLD"])

    def test_reserve_keeps_all_displaced_members_beyond_three_hours_while_eligible(self):
        from scanner import update_top10_reserve
        previous = []
        ranked = [self._candidate("PF_MAIN", 1)]
        for i in range(12):
            symbol = f"PF_OLD{i:02d}"
            first_entry = pd.Timestamp("2026-12-30T09:00:00Z") + pd.Timedelta(minutes=i)
            previous.append({
                "symbol": symbol, "side": "BUY",
                "setup_time": "2026-12-28T08:00:00+00:00",
                "last_top10_at": first_entry.isoformat(),
            })
            ranked.append(self._candidate(symbol, i + 11))
        state = {"top10_members": previous}
        reserve = update_top10_reserve(
            state, ranked, [ranked[0]], now="2026-12-30T11:00:00Z"
        )
        self.assertEqual(len(reserve), 12)
        self.assertEqual(
            {x["symbol"] for x in reserve},
            {f"PF_OLD{i:02d}" for i in range(12)},
        )
        self.assertTrue(all("reserve_expires_at" not in x for x in reserve))

    def test_reserve_does_not_expire_after_three_hours_while_still_eligible(self):
        from scanner import update_top10_reserve
        old = self._candidate("PF_OLD", 11)
        old["last_top10_at"] = "2026-12-30T09:00:00+00:00"
        state = {"top10_members": [old]}
        reserve = update_top10_reserve(
            state, [old, self._candidate("PF_MAIN", 1)],
            [self._candidate("PF_MAIN", 1)], now="2026-12-30T14:00:00Z"
        )
        self.assertEqual([x["symbol"] for x in reserve], ["PF_OLD"])

    def test_reserve_remains_in_next_cycle_after_three_hours_while_conditions_hold(self):
        from scanner import update_top10_reserve
        old = self._candidate("PF_OLD", 11)
        old["last_top10_at"] = "2026-12-30T09:00:00+00:00"
        state = {"top10_members": [], "top10_reserve": [old]}
        reserve = update_top10_reserve(
            state, [old, self._candidate("PF_MAIN", 1)],
            [self._candidate("PF_MAIN", 1)], now="2026-12-30T15:00:00Z"
        )
        self.assertEqual([x["symbol"] for x in reserve], ["PF_OLD"])

    def test_changed_setup_identity_does_not_inherit_old_reserve_slot(self):
        from scanner import update_top10_reserve
        old = self._candidate("PF_OLD", 11, "2026-12-28T07:00:00+00:00")
        old["displaced_at"] = "2026-12-28T09:30:00+00:00"
        state = {"top10_members": [], "top10_reserve": [old]}
        new_setup = self._candidate("PF_OLD", 11, "2026-12-28T10:00:00+00:00")
        reserve = update_top10_reserve(
            state, [new_setup], [self._candidate("PF_MAIN", 1)],
            now="2026-12-28T11:00:00Z"
        )
        self.assertEqual(reserve, [])


class TopTenPersistencePolicyTests(unittest.TestCase):
    def test_rsi_cross_age_is_measured_from_cross_not_box_creation(self):
        from scanner import setup_timestamp_age_hours
        now = pd.Timestamp("2026-12-28T12:00:00Z")
        self.assertAlmostEqual(
            setup_timestamp_age_hours("2026-12-28T09:00:00Z", now=now), 3.0
        )
        self.assertLess(
            setup_timestamp_age_hours("2026-12-28T10:30:00Z", now=now), 3.0
        )

    def test_report_menu_has_top10_button_and_only_supplied_current_symbols(self):
        from scanner import report_menu_keyboard
        keyboard = report_menu_keyboard(["PF_BTCUSD", "PF_ETHUSD"])
        buttons = [
            button for row in keyboard["inline_keyboard"] for button in row
        ]
        callbacks = [button["callback_data"] for button in buttons]
        self.assertIn("report|btc", callbacks)
        btc_button = next(button for button in buttons if button["callback_data"] == "report|btc")
        self.assertEqual(btc_button["text"], "₿ آخرین وضعیت بیت‌کوین")
        self.assertIn("report|top10", callbacks)
        self.assertIn("asset|PF_BTCUSD", callbacks)
        self.assertIn("asset|PF_ETHUSD", callbacks)
        self.assertNotIn("asset|PF_XRPUSD", callbacks)


class HourlyFatigueEligibilityTests(unittest.TestCase):
    def test_only_healthy_fatigue_status_passes_candidate_and_signal_gate(self):
        from scanner import hourly_fatigue_allows_candidate
        self.assertTrue(hourly_fatigue_allows_candidate({"status": "healthy"}))
        for status in ("caution", "blocked", "unknown", "clear", None):
            with self.subTest(status=status):
                self.assertFalse(hourly_fatigue_allows_candidate({"status": status}))
        self.assertFalse(hourly_fatigue_allows_candidate(None))
        self.assertFalse(hourly_fatigue_allows_candidate({}))


class PersistentCrossBoxEligibilityTests(unittest.TestCase):
    def _candidate(self, side):
        buy = side == "BUY"
        return {
            "symbol": "PF_PERSIST",
            "side": side,
            "rsi_cross": "2026-12-28T08:00:00+00:00",
            "rsi_cross_price": 99.0 if buy else 101.0,
            "rsi_cross_lr_mid": 100.0,
            "rsi_cross_rsi": 45.0 if buy else 55.0,
            "rsi_cross_signal": 45.0 if buy else 55.0,
            "logreg_slope_pct": 0.25 if buy else -0.25,
            "macd_hist_slope": 0.12 if buy else -0.12,
            "macd_cross": "2026-12-28T07:00:00+00:00",
            "macd_cross_value": -0.1 if buy else 0.1,
            "macd_cross_signal": -0.2 if buy else 0.2,
            "macd_cross_zero_position": "زیر صفر" if buy else "بالای صفر",
            "zone_low": 98.0 if buy else 100.0,
            "zone_high": 100.0 if buy else 102.0,
            "rank_score": 0.25,
            "distance_from_24h_extreme_pct": 0.5,
            # Latest live oscillator lines may have moved against the original setup.
            "rsi_value": 45.0 if buy else 55.0,
            "rsi_signal": 50.0,
        }

    def test_confirmed_buy_and_sell_setups_survive_later_rsi_line_recross(self):
        from scanner import candidate_report_eligible
        for side in ("BUY", "SELL"):
            with self.subTest(side=side):
                candidate = self._candidate(side)
                # MACD cross and zero-axis position are not required.
                candidate.pop("macd_cross", None)
                candidate.pop("macd_cross_value", None)
                candidate.pop("macd_cross_signal", None)
                candidate.pop("macd_cross_zero_position", None)
                # MACD/Signal line ordering is irrelevant; only the histogram-tip
                # slope recorded from the last two closed 1h bars is checked.
                candidate["macd_setup_value"] = -1.0 if side == "BUY" else 1.0
                candidate["macd_setup_signal"] = 1.0 if side == "BUY" else -1.0
                self.assertTrue(candidate_report_eligible(candidate))

    def test_combined_top10_can_rank_both_directions_after_live_rsi_recross(self):
        from scanner import rank_candidates
        buy = self._candidate("BUY")
        sell = self._candidate("SELL")
        sell["symbol"] = "PF_PERSIST_SELL"
        ranked = rank_candidates([buy, sell], limit=10)
        self.assertEqual({x["side"] for x in ranked}, {"BUY", "SELL"})

    def test_fixed_box_survives_exit_and_reentry_without_new_rsi_or_macd_cross(self):
        from scanner import update_active_setups
        now = pd.Timestamp("2026-12-28T12:00:00Z")
        state = {"active_setups": {
            "PF_PERSIST": {
                **self._candidate("BUY"),
                "identity": "BUY:2026-12-28T08:00:00+00:00",
                "setup_time": "2026-12-28T08:00:00+00:00",
                "box_created_at": "2026-12-28T08:00:00+00:00",
            }
        }}
        outside = update_active_setups(
            state, None, "PF_PERSIST", 101.0, 0.25, now=now
        )
        self.assertIsNotNone(outside)
        self.assertFalse(outside["in_zone"])
        returned = update_active_setups(
            state, None, "PF_PERSIST", 99.0, 0.25, now=now
        )
        self.assertIsNotNone(returned)
        self.assertTrue(returned["in_zone"])
        self.assertEqual(returned["zone_low"], 98.0)
        self.assertEqual(returned["zone_high"], 100.0)

class LogRegSideBoxTests(unittest.TestCase):
    def test_buy_support_and_sell_resistance_are_on_correct_sides_of_midline(self):
        from scanner import build_price_zone
        index = pd.date_range("2026-01-01", periods=12, freq="h", tz="UTC")
        frame = pd.DataFrame({
            "open": [10.0] * 12, "high": [11.0] * 12,
            "low": [9.0] * 12, "close": [10.5] * 12,
        }, index=index)
        frame.loc[index[2], ["open", "high", "low", "close"]] = [8.8, 9.5, 8.0, 8.5]
        frame.loc[index[11], ["open", "high", "low", "close"]] = [11.5, 13.0, 11.0, 12.5]
        buy = build_price_zone(frame, "BUY", lr_mid=10.0)
        sell = build_price_zone(frame, "SELL", lr_mid=10.0)
        self.assertIsNotNone(buy)
        self.assertIsNotNone(sell)
        self.assertLess(buy["zone_high"], 10.0)
        self.assertGreater(sell["zone_low"], 10.0)

    def test_box_is_rejected_when_no_support_or_resistance_exists_on_correct_side(self):
        from scanner import build_price_zone
        index = pd.date_range("2026-01-01", periods=10, freq="h", tz="UTC")
        frame = pd.DataFrame({
            "open": [10.0] * 10, "high": [11.0] * 10,
            "low": [9.0] * 10, "close": [10.5] * 10,
        }, index=index)
        self.assertIsNone(build_price_zone(frame, "BUY", lr_mid=9.0))
        self.assertIsNone(build_price_zone(frame, "SELL", lr_mid=12.0))



class FinderAlignedFiveMinuteTriggerTests(unittest.TestCase):
    def _run(self, side, tips, open_last=False):
        from unittest.mock import patch
        from scanner import trigger_5m
        count = len(tips) + (1 if open_last else 0)
        index = pd.date_range("2026-01-01T00:00:00Z", periods=count, freq="5min")
        frame = pd.DataFrame({"close": [100.0] * count, "volume": [0.0] * count,
                              "ema9": [float("nan")] * count, "ema21": [float("nan")] * count}, index=index)
        hist = list(tips) + ([999.0] if open_last else [])
        calculated = pd.DataFrame({"macd_hist": hist}, index=index)
        now = index[-1] + pd.Timedelta(minutes=2 if open_last else 5)
        with patch("scanner.macd_histogram_only", side_effect=lambda closed: calculated.loc[closed.index]):
            return trigger_5m(frame, side, now=now), index

    def test_buy_uses_only_positive_slope(self):
        result, index = self._run("BUY", [0.2, 0.3])
        self.assertEqual(result, index[-1].isoformat())

    def test_sell_uses_only_negative_slope(self):
        result, index = self._run("SELL", [-0.2, -0.3])
        self.assertEqual(result, index[-1].isoformat())

    def test_opposite_or_flat_slope_is_rejected(self):
        self.assertIsNone(self._run("BUY", [0.3, 0.2])[0])
        self.assertIsNone(self._run("SELL", [-0.3, -0.2])[0])
        self.assertIsNone(self._run("BUY", [0.2, 0.2])[0])

    def test_unclosed_last_candle_is_ignored(self):
        result, index = self._run("BUY", [0.1, 0.2], open_last=True)
        self.assertEqual(result, index[-2].isoformat())

    def test_missing_latest_histogram_tip_is_not_backfilled(self):
        from unittest.mock import patch
        from scanner import trigger_5m
        index = pd.date_range("2026-01-01T00:00:00Z", periods=3, freq="5min")
        frame = pd.DataFrame({"close": [100.0] * 3}, index=index)
        histogram = pd.DataFrame({"macd_hist": [0.1, float("nan"), 0.4]}, index=index)
        with patch("scanner.macd_histogram_only", return_value=histogram):
            result = trigger_5m(frame, "BUY", now=index[-1] + pd.Timedelta(minutes=5))
        self.assertIsNone(result)




class FinderAlignedTriggerSchedulingTests(unittest.IsolatedAsyncioTestCase):
    async def test_five_minute_fetch_waits_for_a_passing_fifteen_minute_trigger(self):
        import asyncio
        from unittest.mock import AsyncMock, patch
        from scanner import refresh_candidate_triggers
        index = pd.date_range("2026-01-01T00:00:00Z", periods=2, freq="15min")
        frame = pd.DataFrame({"close": [1.0, 1.0]}, index=index)
        fetch = AsyncMock(return_value=frame)
        failed = {"data_ok": True, "histogram_pass": False, "trigger": None}
        with patch("scanner.candles", fetch), patch("scanner.trigger_15m_filter_status", return_value=failed), patch("scanner.trigger_5m_filter_status") as five:
            await refresh_candidate_triggers(object(), asyncio.Semaphore(1),
                [{"symbol": "PF_TEST", "side": "BUY"}])
        self.assertEqual([call.args[2] for call in fetch.await_args_list], ["15m"])
        five.assert_not_called()


class TwoHourFiveMinuteTriggerWindowTests(unittest.TestCase):
    def test_window_expires_at_two_hours(self):
        from scanner import trigger_15m_event_active
        confirmed = pd.Timestamp("2026-12-30T10:00:00Z")
        self.assertTrue(trigger_15m_event_active(confirmed.isoformat(), confirmed + pd.Timedelta(hours=1, minutes=59)))
        self.assertFalse(trigger_15m_event_active(confirmed.isoformat(), confirmed + pd.Timedelta(hours=2)))
        self.assertFalse(trigger_15m_event_active(confirmed.isoformat(), confirmed - pd.Timedelta(seconds=1)))


class PersistedFifteenMinuteEventTests(unittest.IsolatedAsyncioTestCase):
    async def test_five_minute_is_checked_even_after_live_15m_trigger_disappears(self):
        import asyncio
        from unittest.mock import AsyncMock, patch
        from scanner import refresh_candidate_triggers

        old = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=3)
        frame = pd.DataFrame({"close": [100.0, 100.0]}, index=pd.date_range(old, periods=2, freq="15min"))
        fetch = AsyncMock(return_value=frame)
        state = {}
        candidate1 = {
            "symbol": "PF_TEST", "side": "BUY",
            "setup_time": "2026-12-30T08:00:00+00:00",
        }
        candidate2 = dict(candidate1)
        diag15 = {"data_ok": True, "histogram_pass": False, "trigger": None}
        diag5 = {"data_ok": True, "histogram_pass": True, "trigger": "5m-pass"}

        with patch("scanner.candles", fetch), patch("scanner.trigger_15m_filter_status", return_value=diag15), patch("scanner.trigger_15m", side_effect=["15m-first-pass", None]), patch("scanner.trigger_5m_filter_status", return_value=diag5), patch("scanner.trigger_5m", return_value="5m-pass"):
            await refresh_candidate_triggers(object(), asyncio.Semaphore(1), [candidate1], state=state)
            first_confirmation = candidate1["trigger_15m_confirmed_at"]
            fetch.reset_mock()
            await refresh_candidate_triggers(object(), asyncio.Semaphore(1), [candidate2], state=state)

        self.assertTrue(first_confirmation)
        self.assertEqual(candidate2["trigger_15m_confirmed_at"], first_confirmation)
        self.assertTrue(candidate2["trigger_15m_pass"])
        self.assertTrue(candidate2["trigger_5m_pass"])
        self.assertIn("5m", [call.args[2] for call in fetch.await_args_list])


class FiveMinuteHistoryMinimumTests(unittest.TestCase):
    def test_macd_warmup_is_indicator_data_not_an_extra_trigger_filter(self):
        from scanner import macd_histogram_only, trigger_5m
        from unittest.mock import patch
        index = pd.date_range("2026-12-30T10:00:00Z", periods=35, freq="5min")
        close = pd.Series([100.0 + i * 0.1 + (0.03 if i % 2 else 0.0) for i in range(35)], index=index)
        frame = pd.DataFrame({"close": close}, index=index)
        histogram = macd_histogram_only(frame)["macd_hist"]
        self.assertEqual(int(histogram.notna().sum()), 2)
        short_index = pd.date_range("2026-12-30T10:00:00Z", periods=2, freq="5min")
        short = pd.DataFrame({"close": [100.0, 101.0]}, index=short_index)
        calculated = pd.DataFrame({"macd_hist": [0.1, 0.2]}, index=short_index)
        with patch("scanner.macd_histogram_only", return_value=calculated):
            self.assertIsNotNone(trigger_5m(short, "BUY", now=short_index[-1] + pd.Timedelta(minutes=5)))




class MacdHistogramTurningPointTriggerTests(unittest.TestCase):
    def _run_trigger(self, side, values):
        from unittest.mock import patch
        from scanner import trigger_15m
        index = pd.date_range("2026-01-01T00:00:00Z", periods=6, freq="15min")
        frame = pd.DataFrame({"close": [100.0] * 6, "ema20": [float("nan")] * 6}, index=index)
        calculated = pd.DataFrame({"macd_hist": values}, index=index)
        with patch("scanner.macd_histogram_only", return_value=calculated):
            return trigger_15m(frame, side, now=index[-1] + pd.Timedelta(minutes=15))

    def test_buy_v(self):
        self.assertIsNotNone(self._run_trigger("BUY", [0.4, 0.1, 0.2, 0.3, 0.4, 0.5]))

    def test_sell_inverted_v(self):
        self.assertIsNotNone(self._run_trigger("SELL", [0.1, 0.4, 0.8, 0.6, 0.3, 0.1]))

    def test_zero_cross_does_not_matter(self):
        self.assertIsNotNone(self._run_trigger("BUY", [0.2, 0.1, -0.2, -0.1, 0.1, 0.2]))
        self.assertIsNotNone(self._run_trigger("SELL", [-0.2, -0.1, 0.2, 0.1, -0.1, -0.2]))

    def test_no_turning_point_is_rejected(self):
        self.assertIsNone(self._run_trigger("BUY", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]))

    def test_final_leg_must_follow_signal_direction(self):
        self.assertIsNone(self._run_trigger("BUY", [0.8, 0.4, 0.1, 0.3, 0.6, 0.5]))
        self.assertIsNone(self._run_trigger("SELL", [0.1, 0.4, 0.8, 0.6, 0.3, 0.4]))




class SignalBasketTests(unittest.TestCase):
    def test_signal_basket_contains_top10_and_reserve_once(self):
        from unittest.mock import patch
        from scanner import build_signal_basket

        main = [
            {"symbol": "PF_MAIN", "eligible": True},
            {"symbol": "PF_SHARED", "eligible": True},
        ]
        reserve = [
            {"symbol": "PF_SHARED", "eligible": True},
            {"symbol": "PF_RESERVE", "eligible": True},
            {"symbol": "BAD_SYMBOL", "eligible": True},
            {"symbol": "PF_REJECTED", "eligible": False},
        ]
        with patch("scanner.candidate_report_eligible", side_effect=lambda item: item.get("eligible", True)):
            basket = build_signal_basket(main, reserve)

        self.assertEqual(
            [item["symbol"] for item in basket],
            ["PF_MAIN", "PF_SHARED", "PF_RESERVE"],
        )

    def test_basket_report_displays_both_groups_and_trigger_status(self):
        from unittest.mock import patch
        from scanner import format_basket_report

        snapshot = {
            "updated_at_tehran": "2026-12-30 12:00:00",
            "candidates": [{
                "symbol": "PF_MAIN", "side": "BUY",
                "trigger_15m_pass": True, "trigger_5m_pass": False,
            }],
            "reserve_candidates": [{
                "symbol": "PF_RESERVE", "side": "SELL",
                "trigger_15m_pass": False, "trigger_5m_pass": False,
            }],
        }
        with patch("scanner.candidate_report_eligible", return_value=True):
            report = format_basket_report(snapshot)

        self.assertIn("ده ارز برتر", report)
        self.assertIn("ارزهای رزرو", report)
        self.assertIn("PF_MAIN", report)
        self.assertIn("PF_RESERVE", report)
        self.assertIn("15m ✓", report)
        self.assertIn("5m ✗", report)
        self.assertIn("\n", report)
        self.assertNotIn("\\n", report)

        many_reserves = [
            {"symbol": f"PF_RESERVE_{i}", "side": "BUY",
             "trigger_15m_pass": False, "trigger_5m_pass": False}
            for i in range(12)
        ]
        large_snapshot = {
            "updated_at_tehran": "2026-12-30 12:00:00",
            "candidates": snapshot["candidates"],
            "reserve_candidates": many_reserves,
        }
        with patch("scanner.candidate_report_eligible", return_value=True):
            large_report = format_basket_report(large_snapshot)
        for i in range(12):
            self.assertIn(f"PF_RESERVE_{i}", large_report)
        self.assertIn("ارزهای رزرو: 12", large_report)


class EveryCycleSignalBasketTriggerTests(unittest.IsolatedAsyncioTestCase):
    async def test_each_cycle_refreshes_top10_and_all_reserve_members_once(self):
        from unittest.mock import AsyncMock, patch
        from scanner import refresh_signal_basket_triggers

        top = [{"symbol": "PF_TOP", "side": "BUY", "eligible": True}]
        reserve = [
            {"symbol": "PF_RESERVE_A", "side": "SELL", "eligible": True},
            {"symbol": "PF_RESERVE_B", "side": "BUY", "eligible": True},
            {"symbol": "PF_TOP", "side": "BUY", "eligible": True},
            {"symbol": "PF_EXPIRED", "side": "SELL", "eligible": False},
        ]
        refreshed = []

        async def record_refresh(session, sem, basket, state=None):
            refreshed.extend(item["symbol"] for item in basket)
            for item in basket:
                item["trigger_15m_pass"] = True
                item["trigger_5m_pass"] = False

        with patch("scanner.candidate_report_eligible", side_effect=lambda item: item.get("eligible", True)):
            with patch("scanner.refresh_candidate_triggers", new=AsyncMock(side_effect=record_refresh)):
                result = await refresh_signal_basket_triggers(object(), object(), top, reserve)

        self.assertIs(result[0], top)
        self.assertIs(result[1], reserve)
        self.assertEqual(refreshed, ["PF_TOP", "PF_RESERVE_A", "PF_RESERVE_B"])
        self.assertTrue(top[0]["trigger_15m_pass"])
        self.assertTrue(reserve[0]["trigger_15m_pass"])
        self.assertTrue(reserve[1]["trigger_15m_pass"])


class SequentialTriggerFilterDiagnosticsTests(unittest.TestCase):
    def test_trigger_filter_counts_only_macd_histogram_stages(self):
        from scanner import summarize_trigger_filter_diagnostics
        basket = [
            {"side": "BUY", "trigger_15m_data_ok": True, "trigger_15m_histogram_pass": True,
             "trigger_15m_pass": True, "trigger_5m_evaluated": True, "trigger_5m_data_ok": True,
             "trigger_5m_histogram_pass": True, "trigger_5m_pass": True},
            {"side": "BUY", "trigger_15m_data_ok": True, "trigger_15m_histogram_pass": True,
             "trigger_15m_pass": True, "trigger_5m_evaluated": True, "trigger_5m_data_ok": False},
            {"side": "BUY", "trigger_15m_data_ok": True, "trigger_15m_histogram_pass": False,
             "trigger_15m_pass": False, "trigger_5m_evaluated": False},
            {"side": "BUY", "trigger_15m_data_ok": False, "trigger_15m_pass": False,
             "trigger_5m_evaluated": False},
            {"side": "SELL", "trigger_15m_data_ok": True, "trigger_15m_histogram_pass": True,
             "trigger_15m_pass": True, "trigger_5m_evaluated": True, "trigger_5m_data_ok": True,
             "trigger_5m_histogram_pass": False, "trigger_5m_pass": False},
        ]
        result = summarize_trigger_filter_diagnostics(basket)
        self.assertEqual(result["BUY"]["basket_input"], 4)
        self.assertEqual(result["BUY"]["15m_histogram_pass"], 2)
        self.assertEqual(result["BUY"]["15m_histogram_fail"], 1)
        self.assertEqual(result["BUY"]["5m_input"], 2)
        self.assertEqual(result["BUY"]["5m_data_pass"], 1)
        self.assertEqual(result["BUY"]["5m_histogram_pass"], 1)
        self.assertEqual(result["BUY"]["5m_final_pass"], 1)
        self.assertEqual(result["SELL"]["5m_histogram_fail"], 1)

    def test_filter_report_has_macd_only_trigger_labels(self):
        from scanner import format_filter_report
        report = format_filter_report({
            "filter_diagnostics": {},
            "trigger_filter_diagnostics": {
                "BUY": {"basket_input": 4, "15m_data_pass": 3, "15m_data_fail": 1,
                        "15m_histogram_pass": 2, "15m_histogram_fail": 1, "15m_final_pass": 2,
                        "5m_input": 2, "5m_not_reached": 2, "5m_data_pass": 2,
                        "5m_data_fail": 0, "5m_histogram_pass": 1, "5m_histogram_fail": 1,
                        "5m_final_pass": 1},
                "SELL": {},
            },
        })
        self.assertIn("۱۵m | عبور هیستوگرام MACD", report)
        self.assertIn("۵m | عبور هیستوگرام MACD", report)
        self.assertNotIn("EMA20", report)
        self.assertNotIn("EMA9/EMA21", report)




class TopTenLifecycleWindowTests(unittest.TestCase):
    def test_initial_window_uses_first_top10_time_not_original_cross_time(self):
        from scanner import candidate_signal_window_active
        candidate = {
            "setup_time": "2026-12-30T08:00:00Z",
            "last_top10_at": "2026-12-30T10:00:00Z",
            "lifecycle_phase": "initial",
        }
        self.assertTrue(candidate_signal_window_active(candidate, "2026-12-30T12:59:00Z"))
        self.assertFalse(candidate_signal_window_active(candidate, "2026-12-30T13:00:00Z"))

    def test_stage_two_gets_a_fresh_three_hour_window_without_resetting_first_entry(self):
        from scanner import candidate_signal_window_active
        candidate = {
            "last_top10_at": "2026-12-30T09:00:00Z",
            "reentry_at": "2026-12-30T14:00:00Z",
            "lifecycle_phase": "stage2",
        }
        self.assertTrue(candidate_signal_window_active(candidate, "2026-12-30T16:59:00Z"))
        self.assertFalse(candidate_signal_window_active(candidate, "2026-12-30T17:00:00Z"))
        self.assertEqual(candidate["last_top10_at"], "2026-12-30T09:00:00Z")

    def test_dormant_stage_two_watcher_is_not_sent_to_trigger_or_signal_basket(self):
        from scanner import build_signal_basket
        candidate = {
            "symbol": "PF_WAIT", "side": "BUY", "setup_time": "2026-12-30T08:00:00Z",
            "rsi_cross_rsi": 40.0, "logreg_slope_pct": 1.0,
            "zone_low": 9.0, "zone_high": 11.0,
            "macd_setup_hist_slope": 0.1,
            "lifecycle_phase": "stage2_waiting", "signal_window_active": False,
        }
        self.assertEqual(build_signal_basket([candidate], []), [])


class ExpiredFifteenMinuteEventTests(unittest.IsolatedAsyncioTestCase):
    async def test_expired_15m_event_is_not_rearmed_by_a_persistent_pattern(self):
        import asyncio
        from unittest.mock import AsyncMock, patch
        from scanner import refresh_candidate_triggers

        confirmed = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=2, minutes=1)
        state = {"trigger_15m_events": {
            "PF_TEST:BUY:setup-expired": confirmed.isoformat()
        }}
        candidate = {
            "symbol": "PF_TEST", "side": "BUY", "setup_time": "setup-expired"
        }
        frame = pd.DataFrame(
            {"close": [100.0, 100.0]},
            index=pd.date_range(pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=1),
                                periods=2, freq="15min"),
        )
        fetch = AsyncMock(return_value=frame)
        diag15 = {"data_ok": True, "histogram_pass": True, "trigger": "still-visible"}
        with patch("scanner.candles", fetch), patch(
            "scanner.trigger_15m_filter_status", return_value=diag15
        ), patch("scanner.trigger_15m", return_value="still-visible"), patch(
            "scanner.trigger_5m_filter_status"
        ) as five, patch("scanner.trigger_5m") as five_trigger:
            await refresh_candidate_triggers(
                object(), asyncio.Semaphore(1), [candidate], state=state
            )

        self.assertEqual(
            state["trigger_15m_events"]["PF_TEST:BUY:setup-expired"],
            confirmed.isoformat(),
        )
        self.assertFalse(candidate["trigger_15m_pass"])
        self.assertFalse(candidate["trigger_5m_pass"])
        self.assertEqual([call.args[2] for call in fetch.await_args_list], ["15m"])
        five.assert_not_called()
        five_trigger.assert_not_called()

class MarketChangeAndLogRegDirectionTests(unittest.TestCase):
    def test_daily_and_hourly_changes_use_closed_hourly_candles(self):
        from scanner import _market_change_fields, _market_change_text
        frame = pd.DataFrame({"close": [100.0] * 23 + [109.0, 110.0]})
        changes = _market_change_fields(frame)
        self.assertAlmostEqual(changes["change_24h_pct"], 10.0)
        self.assertAlmostEqual(changes["change_1h_pct"], (110.0 / 109.0 - 1.0) * 100.0)
        rendered = _market_change_text(changes)
        self.assertIn("+10.00%", rendered)
        self.assertIn("+0.92%", rendered)

    def test_buy_requires_positive_slope_and_rsi_cross_below_50(self):
        from scanner import rsi_cross_axis_matches_side
        self.assertTrue(rsi_cross_axis_matches_side({
            "side": "BUY", "rsi_cross_rsi": 49.0, "logreg_slope_pct": 0.5
        }))
        self.assertFalse(rsi_cross_axis_matches_side({
            "side": "BUY", "rsi_cross_rsi": 51.0, "logreg_slope_pct": 0.5
        }))
        self.assertFalse(rsi_cross_axis_matches_side({
            "side": "BUY", "rsi_cross_rsi": 49.0, "logreg_slope_pct": -0.5
        }))
        self.assertFalse(rsi_cross_axis_matches_side({
            "side": "BUY", "rsi_cross_rsi": 50.0, "logreg_slope_pct": 0.5
        }))

    def test_sell_requires_negative_slope_and_rsi_cross_above_50(self):
        from scanner import rsi_cross_axis_matches_side
        self.assertTrue(rsi_cross_axis_matches_side({
            "side": "SELL", "rsi_cross_rsi": 51.0, "logreg_slope_pct": -0.5
        }))
        self.assertFalse(rsi_cross_axis_matches_side({
            "side": "SELL", "rsi_cross_rsi": 49.0, "logreg_slope_pct": -0.5
        }))
        self.assertFalse(rsi_cross_axis_matches_side({
            "side": "SELL", "rsi_cross_rsi": 51.0, "logreg_slope_pct": 0.5
        }))
        self.assertFalse(rsi_cross_axis_matches_side({
            "side": "SELL", "rsi_cross_rsi": 50.0, "logreg_slope_pct": -0.5
        }))

class ArchivedSignalPresentationTests(unittest.IsolatedAsyncioTestCase):
    def test_archived_signal_text_omits_technical_rating(self):
        from scanner import format_saved_signal
        rendered = format_saved_signal({
            "symbol": "PF_TEST", "side": "BUY", "price": 100.0,
            "stop_loss": 95.0, "tp_24h": 110.0,
            "technical_ratings_all": {"1h": "BULLISH"},
        })
        self.assertNotIn("Technical Rating", rendered)

    def test_archive_shows_only_profit_touch_not_stop_loss(self):
        from scanner import format_saved_signal
        stop_only = format_saved_signal({
            "symbol": "PF_STOP", "side": "SELL", "price": 200.0,
            "stop_loss_touched_at_tehran": "2026-12-31 01:00:00",
        })
        self.assertIn("🟥 حد ضرر: لمس شد (2026-12-31 01:00:00)", stop_only)
        self.assertNotIn("حد سود:", stop_only)
        profit = format_saved_signal({
            "symbol": "PF_TP", "side": "BUY", "price": 100.0,
            "take_profit_touched_at_tehran": "2027-01-03 01:00:00",
        })
        self.assertIn("🟩 حد سود: لمس شد (2027-01-03 01:00:00)", profit)
        self.assertNotIn("حد ضرر:", profit)
        pending = format_saved_signal({
            "symbol": "PF_PENDING", "side": "BUY", "price": 100.0,
        })
        self.assertIn("🟥 حد ضرر: لمس نشده", pending)
        self.assertIn("🟩 حد سود: لمس نشده", pending)
        both = format_saved_signal({
            "symbol": "PF_BOTH", "side": "BUY", "price": 100.0,
            "stop_loss_touched_at_tehran": "2026-12-31 01:00:00",
            "take_profit_touched_at_tehran": "2026-12-31 02:00:00",
        })
        self.assertIn("🟥 حد ضرر: لمس شد", both)
        self.assertNotIn("حد سود:", both)

    def test_archived_signal_directional_returns_and_late_profit_touch(self):
        from datetime import datetime, timezone
        from scanner import update_archived_signal_tracking
        state = {"saved_signals": [
            {"symbol": "PF_BUY", "side": "BUY", "price": 100.0,
             "tp_24h": 110.0, "created_at_utc": "2026-12-28T00:00:00+00:00",
             "movement_6h_pct": 2.5, "movement_12h_pct": -1.0,
             "movement_24h_pct": 3.0},
            {"symbol": "PF_SELL", "side": "SELL", "price": 200.0,
             "tp_24h": 180.0, "created_at_utc": "2026-12-28T00:00:00+00:00"},
        ]}
        changed = update_archived_signal_tracking(
            state, {"PF_BUY": 111.0, "PF_SELL": 179.0},
            now=datetime(2026, 12, 31, 0, 0, tzinfo=timezone.utc),
        )
        self.assertTrue(changed)
        self.assertIsNotNone(state["saved_signals"][0].get("take_profit_touched_at_tehran"))
        self.assertIsNotNone(state["saved_signals"][1].get("take_profit_touched_at_tehran"))
        self.assertNotIn("stop_loss_touched_at_tehran", state["saved_signals"][0])

    async def test_archived_signal_keyboard_has_no_per_coin_buttons(self):
        from unittest.mock import AsyncMock, patch
        from scanner import send_saved_signals
        with patch("scanner.load_candidates", return_value={
            "candidates": [{"symbol": "PF_ACTIVE"}]
        }), patch("scanner.telegram", new_callable=AsyncMock, return_value=True) as send:
            await send_saved_signals(object(), {"saved_signals": [
                {
                    "symbol": "PF_ARCHIVE", "side": "BUY", "price": 100.0,
                    "created_at_tehran": "2026-12-30 23:59:00",
                    "stop_loss": 95.0, "tp_24h": 110.0,
                },
                {
                    "symbol": "PF_ARCHIVE2", "side": "SELL", "price": 200.0,
                    "created_at_tehran": "2026-12-31 00:00:00",
                    "stop_loss": 210.0, "tp_24h": 180.0,
                },
            ]})
        report_text = send.await_args.args[1]
        self.assertIn("📅 2026-12-30 | شروع روز: ۰۰:۰۰ تهران", report_text)
        self.assertIn("📅 2026-12-31 | شروع روز: ۰۰:۰۰ تهران", report_text)
        self.assertIn("────────────────", report_text)
        self.assertLess(report_text.index("PF_ARCHIVE"), report_text.index("PF_ARCHIVE2"))
        keyboard = send.await_args.args[2]
        callbacks = [
            button.get("callback_data", "")
            for row in keyboard["inline_keyboard"] for button in row
        ]
        self.assertFalse(any(callback.startswith("asset|") for callback in callbacks))



class OrAxisConfirmationTests(unittest.TestCase):
    def test_coin_buy_cross_uses_latest_closed_candle_when_cross_rsi_is_not_below_50(self):
        from scanner import find_rsi_transition, cross_snapshot_from_indicators
        index = pd.date_range("2027-01-01T00:00:00Z", periods=4, freq="1h")
        d = pd.DataFrame({
            "rsi": [54.0, 54.0, 57.0, 58.0],
            "rsi_sig": [56.0, 56.0, 55.0, 55.0],
            "close": [101.0, 101.0, 101.0, 99.0],
            "lr_mid": [100.0] * 4,
        }, index=index)
        self.assertEqual(find_rsi_transition(d, "BUY"), 2)
        self.assertTrue(cross_snapshot_from_indicators(d, "BUY", index[2].isoformat()))

    def test_coin_sell_cross_uses_latest_closed_candle_when_cross_rsi_is_not_above_50(self):
        from scanner import find_rsi_transition, cross_snapshot_from_indicators
        index = pd.date_range("2027-01-01T00:00:00Z", periods=4, freq="1h")
        d = pd.DataFrame({
            "rsi": [46.0, 46.0, 43.0, 42.0],
            "rsi_sig": [44.0, 44.0, 45.0, 45.0],
            "close": [99.0, 99.0, 99.0, 101.0],
            "lr_mid": [100.0] * 4,
        }, index=index)
        self.assertEqual(find_rsi_transition(d, "SELL"), 2)
        self.assertTrue(cross_snapshot_from_indicators(d, "SELL", index[2].isoformat()))

    def test_signal_gate_uses_latest_candle_as_or_fallback_and_keeps_slope_gate(self):
        from scanner import rsi_cross_axis_matches_side
        self.assertTrue(rsi_cross_axis_matches_side({
            "side": "BUY", "rsi_cross_rsi": 55.0, "logreg_slope_pct": 0.2,
            "price": 99.0, "lr_mid": 100.0,
        }))
        self.assertTrue(rsi_cross_axis_matches_side({
            "side": "SELL", "rsi_cross_rsi": 45.0, "logreg_slope_pct": -0.2,
            "price": 101.0, "lr_mid": 100.0,
        }))
        self.assertFalse(rsi_cross_axis_matches_side({
            "side": "BUY", "rsi_cross_rsi": 55.0, "logreg_slope_pct": 0.2,
            "price": 101.0, "lr_mid": 100.0,
        }))


class SignalArchiveDisplayTests(unittest.TestCase):
    def test_btc_alignment_marker_uses_signal_direction_and_btc_logreg_slope(self):
        from scanner import btc_alignment_marker
        self.assertEqual(btc_alignment_marker("BUY", {"btc_lr_slope_pct": 0.2}), "🟢🟢 ")
        self.assertEqual(btc_alignment_marker("SELL", {"btc_lr_slope_pct": -0.2}), "🔴🔴 ")
        self.assertEqual(btc_alignment_marker("BUY", {"btc_lr_slope_pct": -0.2}), "")
        self.assertEqual(btc_alignment_marker("SELL", {"btc_lr_slope_pct": 0.2}), "")
        self.assertEqual(btc_alignment_marker("BUY", {"btc_lr_slope_pct": 0.0}), "")

    def test_saved_signal_uses_historical_btc_slope_and_shows_saved_score_and_fatigue(self):
        from scanner import format_saved_signal
        saved = {
            "symbol": "PF_TEST", "side": "BUY", "price": 100.0,
            "average_score": 81.25, "hourly_fatigue_score": 22.0,
            "hourly_fatigue_status": "healthy",
            "btc_context": {"btc_lr_slope_pct": 0.3},
        }
        rendered = format_saved_signal(saved)
        self.assertIn("🟢🟢 PF_TEST", rendered)
        self.assertIn("امتیاز: 81.2/100", rendered)
        self.assertIn("خستگی 1h: 22.0/100 (healthy)", rendered)

    def test_saved_signal_does_not_use_opposite_or_current_btc_slope(self):
        from scanner import format_saved_signal
        saved = {
            "symbol": "PF_TEST", "side": "BUY", "price": 100.0,
            "btc_context": {"btc_lr_slope_pct": -0.3},
            "btc_lr_slope_pct_at_signal": -0.3,
        }
        rendered = format_saved_signal(saved, btc_fallback={"btc_lr_slope_pct": 0.3})
        self.assertNotIn("🟢🟢 PF_TEST", rendered)
        self.assertNotIn("🔴🔴 PF_TEST", rendered)


class Directional48hPriorityTests(unittest.TestCase):
    def test_rolling_24h_extremes_are_measured_across_the_previous_48_hours(self):
        from scanner import _market_change_fields, _priority_48h_move_for_side, _priority_48h_side
        frame = pd.DataFrame({"close": [100.0] * 24 + [112.0] * 24 + [100.0] * 24})
        changes = _market_change_fields(frame)
        self.assertAlmostEqual(changes["max_24h_change_48h_pct"], 12.0)
        self.assertAlmostEqual(changes["min_24h_change_48h_pct"], (100.0 / 112.0 - 1.0) * 100.0)
        self.assertAlmostEqual(_priority_48h_move_for_side("BUY", changes), 12.0)
        self.assertAlmostEqual(
            _priority_48h_move_for_side("SELL", changes),
            (100.0 / 112.0 - 1.0) * 100.0,
        )
        self.assertEqual(_priority_48h_side(changes)[0], "BUY")

    def test_exactly_ten_percent_does_not_receive_special_priority(self):
        from scanner import _priority_48h_move_for_side
        changes = {
            "max_24h_change_48h_pct": 10.0,
            "min_24h_change_48h_pct": -10.0,
        }
        self.assertIsNone(_priority_48h_move_for_side("BUY", changes))
        self.assertIsNone(_priority_48h_move_for_side("SELL", changes))

    def test_only_matching_directional_move_waives_logreg_slope_alignment(self):
        from scanner import rsi_cross_axis_matches_side
        buy = {
            "side": "BUY", "rsi_cross_rsi": 49.0, "logreg_slope_pct": -0.5,
            "price": 101.0, "lr_mid": 100.0,
        }
        self.assertFalse(rsi_cross_axis_matches_side(buy))
        self.assertTrue(rsi_cross_axis_matches_side({
            **buy, "priority_48h_change_pct": 12.0, "priority_48h_move": True,
        }))
        sell = {
            "side": "SELL", "rsi_cross_rsi": 51.0, "logreg_slope_pct": 0.5,
            "price": 99.0, "lr_mid": 100.0,
            "priority_48h_change_pct": -13.0, "priority_48h_move": True,
        }
        self.assertTrue(rsi_cross_axis_matches_side(sell))
        self.assertFalse(rsi_cross_axis_matches_side({
            **buy, "priority_48h_change_pct": -12.0, "priority_48h_move": True,
        }))

    def test_priority_candidates_rank_before_previous_score_and_by_move_size(self):
        from unittest.mock import patch
        from scanner import rank_candidates
        candidates = [
            {"symbol": "PF_NORMAL", "side": "BUY", "distance_from_24h_extreme_pct": 1.0,
             "rank_score": 5.0},
            {"symbol": "PF_PRIORITY_12", "side": "BUY", "distance_from_24h_extreme_pct": 4.0,
             "rank_score": 1.0, "priority_48h_move": True, "priority_48h_change_pct": 12.0},
            {"symbol": "PF_PRIORITY_14", "side": "SELL", "distance_from_24h_extreme_pct": 8.0,
             "rank_score": 0.0, "priority_48h_move": True, "priority_48h_change_pct": -14.0},
        ]
        with patch("scanner.candidate_report_eligible", return_value=True):
            ranked = rank_candidates(candidates, limit=10)
        self.assertEqual(
            [item["symbol"] for item in ranked],
            ["PF_PRIORITY_14", "PF_PRIORITY_12", "PF_NORMAL"],
        )

    def test_both_qualifying_directions_are_checked_before_logreg_direction(self):
        from unittest.mock import patch
        from scanner import detect_hourly
        frame = pd.DataFrame({"close": [100.0] * 400})
        calculated = pd.DataFrame({"close": [100.0] * 4})
        expected = {"side": "BUY", "priority_48h_move": True}
        with patch(
            "scanner._detect_priority_hourly_candidate",
            side_effect=[None, expected],
        ) as detect:
            result = detect_hourly(
                frame, calculated,
                priority_moves=[("SELL", -13.0), ("BUY", 12.0)],
            )
        self.assertIs(result, expected)
        self.assertEqual(detect.call_count, 2)
        self.assertEqual(detect.call_args_list[0].args, (frame, calculated, "SELL", -13.0))
        self.assertEqual(detect.call_args_list[1].args, (frame, calculated, "BUY", 12.0))


class PriorityMoverLogRegBypassTests(unittest.TestCase):
    def test_qualifying_buy_mover_can_be_discovered_with_negative_logreg_slope(self):
        from unittest.mock import patch
        from scanner import _detect_priority_hourly_candidate
        index = pd.date_range("2027-01-01T00:00:00Z", periods=4, freq="1h")
        calculated = pd.DataFrame({
            "lr_slope_pct": [-0.2] * 4,
            "rsi": [55.0, 54.0, 45.0, 46.0],
            "rsi_sig": [56.0, 55.0, 46.0, 45.0],
            "macd_hist_slope": [0.1] * 4,
            "macd": [-1.0, -0.9, -0.8, -0.7],
            "macd_sig": [-1.1, -1.0, -0.9, -0.8],
            "macd_hist": [0.1, 0.1, 0.1, 0.1],
            "lr_mid": [100.0] * 4,
            "close": [99.0] * 4,
        }, index=index)
        zone = {
            "zone_low": 95.0, "zone_high": 99.0, "zone_level": 97.0,
            "zone_source": "test_support",
            "zone_created_at": "2027-01-01T03:00:00+00:00",
        }
        cross = {
            "rsi_cross_price": 99.0, "rsi_cross_lr_mid": 100.0,
            "rsi_cross_rsi": 45.0, "rsi_cross_signal": 45.0,
            "rsi_cross_axis_position": "زیر RSI 50",
        }
        with patch("scanner.rsi_position_matches_side", return_value=True), patch(
            "scanner.histogram_tip_slope_matches_side", return_value=True
        ), patch("scanner.find_rsi_transition", return_value=2), patch(
            "scanner.rsi_cross_axis_snapshot", return_value=cross
        ), patch("scanner.build_price_zone", return_value=zone):
            candidate = _detect_priority_hourly_candidate(
                pd.DataFrame({"close": [99.0] * 4}), calculated, "BUY", 12.5
            )
        self.assertIsNotNone(candidate)
        self.assertEqual(candidate["side"], "BUY")
        self.assertLess(candidate["logreg_slope_pct"], 0)
        self.assertTrue(candidate["priority_48h_move"])
        self.assertAlmostEqual(candidate["priority_48h_change_pct"], 12.5)

class Priority48hCrossoverLocationExceptionTests(unittest.TestCase):
    def test_priority_directional_crosses_skip_only_rsi_and_logreg_axis_location(self):
        from scanner import find_rsi_transition, rsi_cross_axis_matches_side

        index = pd.date_range("2027-01-01T00:00:00Z", periods=4, freq="1h")
        buy = pd.DataFrame({
            "rsi": [54.0, 54.0, 57.0, 58.0],
            "rsi_sig": [56.0, 56.0, 55.0, 55.0],
            "close": [101.0, 101.0, 101.0, 101.0],
            "lr_mid": [100.0, 100.0, 100.0, 100.0],
        }, index=index)
        sell = pd.DataFrame({
            "rsi": [46.0, 46.0, 43.0, 42.0],
            "rsi_sig": [44.0, 44.0, 45.0, 45.0],
            "close": [99.0, 99.0, 99.0, 99.0],
            "lr_mid": [100.0, 100.0, 100.0, 100.0],
        }, index=index)

        # The ordinary rule still rejects these crosses because neither
        # the crossover RSI nor the latest close/LogReg midline confirms.
        self.assertIsNone(find_rsi_transition(buy, "BUY"))
        self.assertIsNone(find_rsi_transition(sell, "SELL"))

        # A qualifying directional 48h mover accepts the same true cross.
        self.assertEqual(find_rsi_transition(buy, "BUY", allow_unconfirmed=True), 2)
        self.assertEqual(find_rsi_transition(sell, "SELL", allow_unconfirmed=True), 2)

        buy_candidate = {
            "side": "BUY", "priority_48h_change_pct": 10.01,
            "rsi_cross_rsi": 57.0, "logreg_slope_pct": 0.2,
            "price": 101.0, "lr_mid": 100.0,
        }
        sell_candidate = {
            "side": "SELL", "priority_48h_change_pct": -10.01,
            "rsi_cross_rsi": 43.0, "logreg_slope_pct": -0.2,
            "price": 99.0, "lr_mid": 100.0,
        }
        self.assertTrue(rsi_cross_axis_matches_side(buy_candidate))
        self.assertTrue(rsi_cross_axis_matches_side(sell_candidate))

    def test_priority_exception_is_strictly_greater_than_ten_percent(self):
        from scanner import is_priority_48h_candidate
        self.assertFalse(is_priority_48h_candidate({
            "side": "BUY", "priority_48h_change_pct": 10.0,
        }))
        self.assertTrue(is_priority_48h_candidate({
            "side": "BUY", "priority_48h_change_pct": 10.01,
        }))
        self.assertFalse(is_priority_48h_candidate({
            "side": "SELL", "priority_48h_change_pct": -10.0,
        }))
        self.assertTrue(is_priority_48h_candidate({
            "side": "SELL", "priority_48h_change_pct": -10.01,
        }))
