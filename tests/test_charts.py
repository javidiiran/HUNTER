import io
import math
import unittest
from unittest.mock import patch

from PIL import Image

import charts
from charts import render_chart


def candles(count, seconds, base=100.0, phase=0.0):
    rows = []
    for i in range(count):
        close = base * math.exp(0.00025 * i + 0.018 * math.sin(i / 8.0 + phase))
        open_price = base * math.exp(0.00025 * max(i - 1, 0) + 0.018 * math.sin(max(i - 1, 0) / 8.0 + phase))
        rows.append({
            "time": (1_800_000_000 + i * seconds) * 1000,
            "open": open_price,
            "high": max(open_price, close) * 1.004,
            "low": min(open_price, close) * 0.996,
            "close": close,
        })
    return rows


class ChartLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.coin_h1 = candles(480, 3600, 25.0, 0.2)
        cls.coin_m30 = candles(480, 1800, 25.0, 0.2)
        cls.coin_m15 = candles(480, 900, 25.0, 0.2)
        cls.btc_h1 = candles(480, 3600, 95000.0, 0.8)
        cls.btc_m30 = candles(480, 1800, 95000.0, 0.8)
        cls.btc_m15 = candles(480, 900, 95000.0, 0.8)

    def test_altcoin_image_uses_btc_price_chart_and_preserves_dual_wavetrend(self):
        with (
            patch.object(charts, "draw_secondary_price_chart", wraps=charts.draw_secondary_price_chart) as btc_chart,
            patch.object(charts, "wt_pair", wraps=charts.wt_pair) as wt_pair,
            patch.object(charts, "impulse_pair", side_effect=AssertionError("Altcoin image must not draw Impulse MACD")),
            patch.object(charts, "macd_histogram", side_effect=AssertionError("Altcoin image must not draw MACD histogram")),
        ):
            png = render_chart(
                "PF_TESTUSD", self.coin_h1, self.coin_m30, self.coin_m15,
                self.btc_h1, btc_m30=self.btc_m30, btc_m15=self.btc_m15,
            )

        btc_chart.assert_called_once()
        args = btc_chart.call_args.args
        self.assertEqual(args[1], "PF_XBTUSD")
        self.assertEqual(args[2], self.btc_h1)
        self.assertEqual(args[3], self.btc_m30)
        self.assertEqual(args[4], self.btc_m15)
        self.assertEqual(args[5:], (650, 1160))
        self.assertEqual(wt_pair.call_count, 2)

        image = Image.open(io.BytesIO(png))
        self.assertEqual(image.size, (1200, 1640))
        self.assertEqual(image.format, "PNG")

    def test_standalone_btc_image_keeps_original_macd_and_dual_wavetrend(self):
        with (
            patch.object(charts, "draw_secondary_price_chart", side_effect=AssertionError("Standalone BTC image must not add a second BTC chart")),
            patch.object(charts, "impulse_pair", wraps=charts.impulse_pair) as impulse,
            patch.object(charts, "macd_histogram", wraps=charts.macd_histogram) as histogram,
            patch.object(charts, "wt_pair", wraps=charts.wt_pair) as wt_pair,
        ):
            png = render_chart(
                "PF_XBTUSD", self.btc_h1, self.btc_m30, self.btc_m15,
                self.btc_h1,
            )

        impulse.assert_called_once()
        histogram.assert_called_once()
        self.assertEqual(wt_pair.call_count, 2)

        image = Image.open(io.BytesIO(png))
        self.assertEqual(image.size, (1200, 1500))
        self.assertEqual(image.format, "PNG")


if __name__ == "__main__":
    unittest.main()
