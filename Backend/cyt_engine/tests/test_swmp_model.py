"""Tests for per-coin SWMP pump-capacity estimation."""
from Backend.swmp_model import calculate_maximum_pump

DAY = 86_400_000
HOUR = 3_600_000


def _row(ts, *, interval=DAY, base=1000.0, buy=600.0, close=1.0):
    quote = base * close
    buy_quote = buy * close
    return [
        ts, str(close), str(close * 1.01), str(close * 0.99), str(close),
        str(base), ts + interval - 1, str(quote), "100",
        str(buy), str(buy_quote),
    ]


def _history(count=31):
    return [
        _row(i * DAY, close=100.0 * (1.003 ** i), base=1000, buy=600)
        for i in range(count)
    ]


def _current_24h(now, *, buy=900.0):
    start = now - 24 * HOUR - 1
    return [
        _row(start + i * HOUR, interval=HOUR, base=1000, buy=buy, close=100.0)
        for i in range(24)
    ]


def test_pump_capacity_calculates_without_circulating_supply():
    now = 40 * DAY
    spot = _current_24h(now)
    futures = _current_24h(now, buy=990.0)
    result = calculate_maximum_pump(
        price=100.0,
        circulating_now=None,
        spot_klines=spot,
        futures_klines=futures,
        now_ms=now,
        spot_history_klines=_history(),
        spot_ask_depth_5pct=250_000.0,
    )

    assert result["status"] == "CALCULATED"
    assert result["estimatedPumpPct"] > 0
    assert result["estimatedMaxPrice"] > 100.0
    assert result["supplyWeightApplied"] is False
    assert result["circulatingSupplyUsed"] is None
    assert result["capApplied"] is False
    assert result["calibrationSamples"] >= 8
    assert result["derivativesMultiplier"] > 1.0
    assert result["supplyMultiplier"] == 1.0
    # Futures affect the pressure multiplier, but remain a separate derivatives series.
    assert result["futuresNetBuyBase"] > result["spotNetBuyBase"]


def test_supply_is_optional_weight_not_a_hard_gate():
    now = 40 * DAY
    args = dict(
        price=10.0,
        spot_klines=_current_24h(now),
        futures_klines=[],
        now_ms=now,
        spot_history_klines=_history(),
        spot_ask_depth_5pct=100_000.0,
    )
    without_supply = calculate_maximum_pump(circulating_now=None, **args)
    with_supply = calculate_maximum_pump(circulating_now=1_000_000, **args)

    assert without_supply["status"] == "CALCULATED"
    assert with_supply["status"] == "CALCULATED"
    assert with_supply["supplyWeightApplied"] is True
    assert with_supply["spotDemandPctOfSupply"] is not None
    assert with_supply["supplyMultiplier"] > 1.0
    assert with_supply["estimatedPumpPct"] > without_supply["estimatedPumpPct"]
    assert without_supply["derivativesMultiplier"] == 1.0


def test_negative_spot_net_buy_does_not_create_positive_pump_pressure():
    now = 40 * DAY
    result = calculate_maximum_pump(
        price=100.0,
        circulating_now=None,
        spot_klines=_current_24h(now, buy=400.0),
        futures_klines=_current_24h(now, buy=990.0),
        now_ms=now,
        spot_history_klines=_history(),
        spot_ask_depth_5pct=250_000.0,
    )
    assert result["status"] == "CALCULATED"
    assert result["spotNetBuyQuote"] < 0
    assert result["estimatedPumpPct"] == 0.0
    assert result["estimatedMaxPrice"] == 100.0


def test_insufficient_coin_history_does_not_invent_pump_estimate():
    now = 40 * DAY
    result = calculate_maximum_pump(
        price=100.0,
        circulating_now=None,
        spot_klines=_current_24h(now),
        futures_klines=[],
        now_ms=now,
        spot_history_klines=_history(7),
        spot_ask_depth_5pct=250_000.0,
    )
    assert result["status"] == "CALIBRATION_INSUFFICIENT"
    assert result.get("estimatedPumpPct") is None


def test_missing_spot_or_depth_is_not_replaced_by_futures():
    now = 40 * DAY
    result = calculate_maximum_pump(
        price=100.0,
        circulating_now=None,
        spot_klines=[],
        futures_klines=_current_24h(now, buy=990.0),
        now_ms=now,
        spot_history_klines=_history(),
        spot_ask_depth_5pct=250_000.0,
    )
    assert result["status"] == "DATA_INSUFFICIENT"
    assert "Spot" in result["reason"]
