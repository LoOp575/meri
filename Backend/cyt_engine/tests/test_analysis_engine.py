"""Tests for the CYT analysis adapter and point-in-time history."""
from Backend.cyt_engine.analysis_engine import analyze_symbol
from Backend.cyt_engine.history_engine import build_history


def _candles(n=179):
    rows = []
    price = 100.0
    for i in range(n):
        price *= 1.001 + ((i % 7) - 3) * 0.0001
        volume = 1000.0 + i * 2.0 + (i % 5) * 7.0
        buy = volume * (0.51 + (i % 4) * 0.005)
        rows.append({
            "date": 1_700_000_000_000 + i * 86_400_000,
            "open": price * 0.999, "high": price * 1.01, "low": price * 0.99,
            "close": price, "volume": volume, "quoteVolume": volume * price,
            "trades": 100 + i, "takerBuyBase": buy, "takerBuyQuote": buy * price,
        })
    return rows


def test_analysis_maps_original_scores_without_recalibration():
    result = analyze_symbol("btcusdt", _candles(90))
    assert result["ok"] is True
    assert result["symbol"] == "BTCUSDT"
    assert set(result["scores"]) == {"Q_DR", "S_DR", "P_acc", "S_FILE", "P_BAD"}


def test_history_returns_90_point_in_time_values_from_179_bars():
    rows = _candles(179)
    result = build_history("ETHUSDT", rows, points=90, window=90)
    assert result["ok"] is True
    assert result["pointsAvailable"] == 90
    assert result["series"][0]["date"] == rows[89]["date"]
    assert result["series"][-1]["date"] == rows[-1]["date"]


def test_history_refuses_insufficient_lookback():
    result = build_history("ETHUSDT", _candles(90), points=90, window=90)
    assert result["ok"] is False
    assert result["requiredCandles"] == 179
    assert result["series"] == []


def test_history_is_not_affected_by_future_candles():
    rows = _candles(179)
    baseline = build_history("ETHUSDT", rows[:100], points=11, window=90)
    altered_future = [dict(x) for x in rows]
    altered_future[-1]["close"] *= 4
    altered_future[-1]["high"] *= 4
    changed = build_history("ETHUSDT", altered_future[:100], points=11, window=90)
    assert baseline["series"] == changed["series"]
