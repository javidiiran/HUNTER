import asyncio
import unittest

import pandas as pd

from technical_ratings import (
    TIMEFRAMES,
    _votes,
    calculate_local_technical_rating,
    fetch_local_technical_ratings,
)


def rising_frame(size=260):
    close = [100.0 + i * 0.25 + (i % 7) * 0.03 for i in range(size)]
    return pd.DataFrame({
        "close": close,
        "high": [x + 0.5 for x in close],
        "low": [x - 0.5 for x in close],
        "volume": [1000.0 + (i % 11) * 10 for i in range(size)],
    })


class LocalTechnicalRatingTests(unittest.TestCase):
    def test_exactly_26_votes(self):
        frame = rising_frame()
        votes = _votes(
            frame.close.tolist(), frame.high.tolist(),
            frame.low.tolist(), frame.volume.tolist()
        )
        self.assertEqual(len(votes), 26)
        self.assertTrue(all(v in (-1, 0, 1) for v in votes))

    def test_rating_is_a_valid_direction(self):
        self.assertIn(
            calculate_local_technical_rating(rising_frame()),
            {"BULLISH", "BEARISH", "NEUTRAL"},
        )

    def test_insufficient_history_is_unavailable(self):
        self.assertIsNone(calculate_local_technical_rating(rising_frame(100)))


class LocalFetchTests(unittest.IsolatedAsyncioTestCase):
    async def test_returns_all_six_timeframes_without_external_source(self):
        calls = []

        async def fake_candles(session, symbol, interval, limit):
            calls.append((symbol, interval, limit))
            return rising_frame()

        def identity_closed(frame, seconds):
            return frame

        result = await fetch_local_technical_ratings(
            None, ["PF_TESTUSD"], fake_candles, identity_closed,
            asyncio.Semaphore(3),
        )
        self.assertEqual(set(result["PF_TESTUSD"]["ratings"]), set(TIMEFRAMES))
        self.assertEqual(len(calls), 6)
        self.assertTrue(all(
            value in {"BULLISH", "BEARISH", "NEUTRAL"}
            for value in result["PF_TESTUSD"]["ratings"].values()
        ))
        self.assertEqual(result["PF_TESTUSD"]["status"], "ok")
        self.assertEqual(result["PF_TESTUSD"]["source"], "Kraken OHLCV local 26-vote")


if __name__ == "__main__":
    unittest.main()
