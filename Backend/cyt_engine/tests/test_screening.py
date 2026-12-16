"""Regression tests for the isolated original CYT screening engine."""

from Backend.cyt_engine.screening import (
    MIN_HISTORY, P_ACC_WEIGHTS, compute_features, pos_sat, sat, score100, sigmoid,
)


def _candles(n=90):
    rows = []
    price = 100.0
    for i in range(n):
        price *= 1.001 + ((i % 7) - 3) * 0.0001
        volume = 1000.0 + i * 2.0 + (i % 5) * 7.0
        buy = volume * (0.51 + (i % 4) * 0.005)
        rows.append({
            "date": f"day-{i}",
            "open": price * 0.999,
            "high": price * 1.01,
            "low": price * 0.99,
            "close": price,
            "volume": volume,
            "quoteVolume": volume * price,
            "trades": 100 + i,
            "takerBuyBase": buy,
            "takerBuyQuote": buy * price,
        })
    return rows


def test_math_helpers_are_bounded():
    assert sat(0.0) == 0.0
    assert 0.0 < sat(1.5) < 1.0
    assert -1.0 < sat(-1.5) < 0.0
    assert pos_sat(-0.5) == 0.0
    assert 0.0 < pos_sat(0.5) < 1.0
    assert 0.0 <= score100(1.0, 0.45) < 100.0
    assert 0.0 < sigmoid(-100.0) < 0.5 < sigmoid(100.0) < 1.0


def test_original_probability_weights_are_preserved():
    assert P_ACC_WEIGHTS == {
        "intercept": -0.75,
        "g_pos": 1.70,
        "a_pos": 1.30,
        "d_pos": 1.50,
        "gap_pos": 1.20,
        "c_cash": 1.20,
        "s_flow": 0.90,
    }


def test_insufficient_history_is_reported():
    result = compute_features(_candles(MIN_HISTORY - 1))
    assert result["ok"] is False
    assert result["verdict"] == "INSUFFICIENT_DATA"


def test_original_engine_returns_full_feature_schema():
    result = compute_features(_candles(90))
    assert result["ok"] is True
    assert set(result["scores"]) == {
        "demandQuality", "signal", "instability", "pAcceleration", "pAdverse"
    }
    assert {"gOrganic", "acceleration", "cashConversion", "flowStability", "vwap20"} <= set(result["features"])
    assert "spikeDriven" in result["diagnostics"]
    assert result["verdict"] in {"LONG", "WATCH", "NEUTRAL", "NO_SIGNAL", "AVOID"}


def test_engine_is_deterministic_for_same_closed_candles():
    candles = _candles(90)
    assert compute_features(candles) == compute_features(candles)
