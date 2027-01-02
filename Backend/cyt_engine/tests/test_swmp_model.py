"""Tests for the coin-specific, uncapped SWMP pump estimator."""
from Backend.swmp_model import calculate_maximum_pump

DAY = 86_400_000


def _row(ts, *, base=1000.0, buy=600.0, close=1.0, high=None, open_close=None):
    high = high if high is not None else close * 1.02
    return [
        ts, str(close), str(high), str(close * 0.99), str(close),
        str(base), ts + DAY - 1, str(base * close), "100",
        str(buy), str(buy * close),
    ]


def test_estimate_is_coin_specific_and_has_no_fixed_pump_cap():
    now = 100 * DAY
    futures = []
    spot = []
    for i in range(20):
        ts = i * DAY
        futures.append(_row(ts, base=1000, buy=600, close=1.0))
        spot.append(_row(ts, base=1000, buy=600, close=1.0))
    # Current open candles: very strong positive net buy relative to supply.
    futures.append(_row(20 * DAY, base=10000, buy=10000, close=1.0, high=1.01))
    spot.append(_row(20 * DAY, base=10000, buy=10000, close=1.0, high=1.01))

    result = calculate_maximum_pump(
        price=1.0,
        circulating_now=100_000,
        circulating_90d_ago=100_000,
        spot_klines=spot,
        futures_klines=futures,
        now_ms=20 * DAY,
    )

    assert result["status"] == "CALIBRATED"
    assert result["estimatedPumpPct"] > 100.0
    assert result["estimatedMaxPrice"] > 2.0
    assert result["capApplied"] is False
    assert result["calibrationSamples"] >= 10


def test_missing_supply_or_live_candle_returns_insufficient():
    now = 100 * DAY
    rows = [_row(i * DAY) for i in range(20)]
    result = calculate_maximum_pump(
        price=1.0,
        circulating_now=None,
        circulating_90d_ago=100_000,
        spot_klines=rows,
        futures_klines=rows,
        now_ms=now,
    )
    assert result["status"] == "DATA_INSUFFICIENT"
    assert "supply" in result["reason"].lower()
