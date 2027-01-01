import unittest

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


if __name__ == "__main__":
    unittest.main()
