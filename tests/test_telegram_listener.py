import unittest

from telegram_listener import split_telegram_text


class TelegramTextSplitTests(unittest.TestCase):
    def test_long_report_is_split_under_telegram_limit_without_losing_text(self):
        text = "\\n".join(f"candidate-{i}: " + ("detail " * 90) for i in range(10))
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
