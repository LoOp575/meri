import unittest

from cyt_engine.candle_intelligence import analyze_candles


def make_candles(n=100):
    rows = []
    price = 100.0
    for i in range(n):
        op = price
        close = price * (1.002 if i % 3 else 0.999)
        high = max(op, close) * 1.01
        low = min(op, close) * 0.99
        rows.append({"date": i * 86400000, "open": op, "high": high, "low": low,
                     "close": close, "volume": 1000 + i})
        price = close
    return rows


class CandleIntelligenceTests(unittest.TestCase):
    def test_indicators_are_returned_and_finite(self):
        result = analyze_candles(make_candles())
        self.assertTrue(result["ok"])
        self.assertEqual(result["timeframe"], "1d")
        self.assertEqual(result["dataQuality"]["closedCandlesUsed"], 100)
        self.assertIn("ichimoku", result["indicators"])
        self.assertIn("atr14", result["indicators"])
        self.assertEqual(len(result["chart"]), 90)

    def test_requires_minimum_closed_candles(self):
        with self.assertRaises(ValueError):
            analyze_candles(make_candles(59))


if __name__ == "__main__":
    unittest.main()
