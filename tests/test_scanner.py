import unittest
import pandas as pd

from scanner import crossed_up, crossed_down, rank_candidates


class CrossTests(unittest.TestCase):
    def test_up(self):
        self.assertTrue(crossed_up(pd.Series([20, 31]), pd.Series([25, 25]), 1))

    def test_down(self):
        self.assertTrue(crossed_down(pd.Series([31, 20]), pd.Series([25, 25]), 1))

    def test_no_false_up(self):
        self.assertFalse(crossed_up(pd.Series([30, 31]), pd.Series([25, 25]), 1))

    def test_rank_by_directional_logreg_slope_and_limit_ten(self):
        rows = [
            {"symbol": f"PF_{i}", "side": "BUY", "rank_score": float(i)}
            for i in range(15)
        ]
        ranked = rank_candidates(rows, 10)
        self.assertEqual(len(ranked), 10)
        self.assertEqual(ranked[0]["rank_score"], 14.0)
        self.assertEqual(ranked[-1]["rank_score"], 5.0)

    def test_rank_ignores_nonpositive_scores(self):
        rows = [
            {"symbol": "PF_A", "side": "BUY", "rank_score": 0.0},
            {"symbol": "PF_B", "side": "SELL", "rank_score": 0.7},
        ]
        self.assertEqual([x["symbol"] for x in rank_candidates(rows)], ["PF_B"])

    def test_buy_plan_uses_lowest_of_last_ten_and_30pct_margin_loss(self):
        from scanner import calculate_trade_plan
        candles = [{"low": 95.0, "high": 105.0} for _ in range(10)]
        plan = calculate_trade_plan("BUY", 100.0, candles, 100.0, 0.01)
        self.assertEqual(plan["stop_loss"], 95.0)
        self.assertAlmostEqual(plan["leverage"], 6.0)
        self.assertAlmostEqual(plan["stop_distance_pct"], 5.0)
        self.assertGreater(plan["tp_24h"], 100.0)

    def test_sell_plan_uses_highest_of_last_ten(self):
        from scanner import calculate_trade_plan
        candles = [{"low": 95.0, "high": 105.0} for _ in range(10)]
        plan = calculate_trade_plan("SELL", 100.0, candles, 100.0, -0.01)
        self.assertEqual(plan["stop_loss"], 105.0)
        self.assertAlmostEqual(plan["leverage"], 6.0)
        self.assertLess(plan["tp_24h"], 100.0)

    def test_trade_plan_rejects_stop_on_wrong_side_or_bad_target(self):
        from scanner import calculate_trade_plan
        candles = [{"low": 101.0, "high": 102.0} for _ in range(10)]
        self.assertIsNone(calculate_trade_plan("BUY", 100.0, candles, 100.0, 0.01))
        candles = [{"low": 98.0, "high": 99.0} for _ in range(10)]
        self.assertIsNone(calculate_trade_plan("SELL", 100.0, candles, 100.0, -0.01))


if __name__ == "__main__":
    unittest.main()
