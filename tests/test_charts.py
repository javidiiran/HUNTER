import io
import math
import unittest

from PIL import Image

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

    def test_altcoin_image_includes_secondary_btc_chart_layout(self):
        png = render_chart(
            "PF_TESTUSD", self.coin_h1, self.coin_m30, self.coin_m15,
            self.btc_h1, btc_m30=self.btc_m30, btc_m15=self.btc_m15,
        )
        image = Image.open(io.BytesIO(png))
        self.assertEqual(image.size, (1200, 1640))
        self.assertEqual(image.format, "PNG")

    def test_standalone_btc_image_keeps_original_layout_dimensions(self):
        png = render_chart(
            "PF_XBTUSD", self.btc_h1, self.btc_m30, self.btc_m15,
            self.btc_h1,
        )
        image = Image.open(io.BytesIO(png))
        self.assertEqual(image.size, (1200, 1500))
        self.assertEqual(image.format, "PNG")


if __name__ == "__main__":
    unittest.main()
