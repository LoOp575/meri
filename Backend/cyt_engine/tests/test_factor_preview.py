import unittest

from cyt_engine.factor_preview import build_factor_preview


def candle(i, close, volume=1000.0, buy=550.0):
    return {
        "date": i * 86_400_000,
        "open": close * 0.99,
        "high": close * 1.01,
        "low": close * 0.98,
        "close": close,
        "volume": volume,
        "quoteVolume": volume * close,
        "trades": 100,
        "takerBuyBase": buy,
        "takerBuyQuote": buy * close,
    }


class FactorPreviewTests(unittest.TestCase):
    def setUp(self):
        self.closed = [candle(i, 100 + i * 0.1, 1000 + i * 2) for i in range(100)]
        self.live = candle(100, 112.0, 1500.0, 900.0)

    def test_weight_increases_with_candle_progress(self):
        early = build_factor_preview(self.closed, self.live, 0.0)
        middle = build_factor_preview(self.closed, self.live, 0.5)
        late = build_factor_preview(self.closed, self.live, 0.75)
        self.assertAlmostEqual(early["currentWeight"], 0.10)
        self.assertAlmostEqual(middle["currentWeight"], 0.55)
        self.assertAlmostEqual(late["currentWeight"], 0.859375)
        self.assertLess(early["currentWeight"], middle["currentWeight"])
        self.assertLess(middle["currentWeight"], late["currentWeight"])

    def test_closed_candle_preview_equals_raw_cyt_factors(self):
        result = build_factor_preview(self.closed, self.live, 1.0)
        self.assertEqual(result["factors"], result["rawCurrentFactors"])
        self.assertEqual(result["mode"], "CONFIRMED")
        self.assertEqual(set(result["factors"]), {"Q_DR", "S_DR", "P_acc", "S_FILE", "P_BAD"})

    def test_progress_is_clamped(self):
        early = build_factor_preview(self.closed, self.live, -1.0)
        closed = build_factor_preview(self.closed, self.live, 2.0)
        self.assertEqual(early["elapsedFraction"], 0.0)
        self.assertEqual(closed["elapsedFraction"], 1.0)


if __name__ == "__main__":
    unittest.main()
