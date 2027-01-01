import unittest
from unittest.mock import AsyncMock, patch

import scanner

from telegram_listener import split_telegram_text
from scanner import report_menu_keyboard


class TelegramTextSplitTests(unittest.TestCase):
    def test_report_menu_has_xaut_status_button_next_to_btc(self):
        rows = report_menu_keyboard([])["inline_keyboard"]
        self.assertIn(
            ["report|btc", "report|xaut"],
            [[button["callback_data"] for button in row] for row in rows],
        )
        buttons = [button for row in rows for button in row]
        self.assertIn("🟡 آخرین وضعیت طلا XAUT", [button["text"] for button in buttons])

    def test_long_report_is_split_under_telegram_limit_without_losing_text(self):
        text = "\n".join(f"candidate-{i}: " + ("detail " * 90) for i in range(10))
        chunks = split_telegram_text(text)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 3800 for chunk in chunks))
        self.assertEqual("".join(chunks), text)

    def test_single_long_line_is_hard_split(self):
        text = "x" * 9000
        chunks = split_telegram_text(text)
        self.assertEqual([3800, 3800, 1400], [len(chunk) for chunk in chunks])
        self.assertEqual("".join(chunks), text)

    def test_short_report_remains_one_chunk(self):
        text = "short Telegram report"
        self.assertEqual([text], split_telegram_text(text))



class XautStatusTests(unittest.IsolatedAsyncioTestCase):
    async def test_xaut_button_report_sends_fresh_status_then_xaut_chart(self):
        delivery_order = []

        async def send_report(*args, **kwargs):
            delivery_order.append("report")
            return True

        async def send_image(*args, **kwargs):
            delivery_order.append("chart")

        with (
            patch.object(scanner, "candles", new_callable=AsyncMock) as candles_mock,
            patch.object(scanner, "closed_candles", return_value=None),
            patch.object(scanner, "fetch_local_technical_ratings", new_callable=AsyncMock, return_value={}),
            patch.object(scanner, "build_xaut_signal_context", return_value={"xaut_technical_ratings_all": {}}),
            patch.object(scanner, "format_xaut_signal_context", return_value="XAUT context"),
            patch.object(scanner, "telegram", new_callable=AsyncMock, side_effect=send_report),
            patch.object(scanner, "send_chart", new_callable=AsyncMock, side_effect=send_image) as chart_mock,
            patch.object(scanner, "load_candidates", return_value={"candidates": []}),
        ):
            result = await scanner.send_xaut_status(object(), {"active_setups": {}})

        candles_mock.assert_awaited_once()
        self.assertEqual(candles_mock.await_args.args[1:4], ("PF_XAUTUSD", "1h", scanner.LOOKBACK + 35))
        chart_mock.assert_awaited_once()
        self.assertEqual(chart_mock.await_args.args[1], "PF_XAUTUSD")
        self.assertEqual(delivery_order, ["report", "chart"])
        self.assertIn("xaut_technical_ratings_all", result)


if __name__ == "__main__":
    unittest.main()
