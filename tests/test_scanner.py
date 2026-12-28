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


if __name__ == "__main__":
    unittest.main()
