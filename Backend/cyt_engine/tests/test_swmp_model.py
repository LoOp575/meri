"""Tests for the supply-weighted SWMP pressure formula."""
from Backend.swmp_model import calculate_maximum_pump

DAY = 86_400_000


def _row(ts, *, base=1000.0, buy=600.0, close=1.0):
    return [
        ts, str(close), str(close * 1.01), str(close * 0.99), str(close),
        str(base), ts + DAY - 1, str(base * close), "100",
        str(buy), str(buy * close),
    ]


def test_spot_supply_pressure_has_no_fixed_pump_cap():
    now = 20 * DAY + 1000
    spot = [_row(i * DAY) for i in range(20)]
    futures = [_row(i * DAY, base=5000, buy=4500) for i in range(20)]
    spot.append(_row(20 * DAY, base=1000, buy=900))
    futures.append(_row(20 * DAY, base=10000, buy=10000))

    result = calculate_maximum_pump(
        price=1.0,
        circulating_now=1000,
        spot_klines=spot,
        futures_klines=futures,
        now_ms=now,
    )

    # Spot net buy = 800 units; demand = 80%; turnover = 100%;
    # SWMP = 80% * (1 + 100%) = 160%.
    assert result["status"] == "CALCULATED"
    assert result["estimatedPumpPct"] == 160.0
    assert result["estimatedMaxPrice"] == 2.6
    assert result["capApplied"] is False
    # Futures are displayed independently, not blended into spot demand.
    assert result["futuresNetBuyBase"] == 8000.0
    assert result["spotNetBuyBase"] == 800.0


def test_missing_supply_returns_insufficient():
    now = 20 * DAY + 1000
    rows = [_row(i * DAY) for i in range(20)]
    rows.append(_row(20 * DAY))
    result = calculate_maximum_pump(
        price=1.0,
        circulating_now=None,
        spot_klines=rows,
        futures_klines=rows,
        now_ms=now,
    )
    assert result["status"] == "DATA_INSUFFICIENT"
    assert "circulating supply" in result["reason"].lower()


def test_futures_only_does_not_claim_spot_accumulation():
    now = 20 * DAY + 1000
    futures = [_row(i * DAY) for i in range(20)]
    futures.append(_row(20 * DAY, base=10000, buy=9000))
    result = calculate_maximum_pump(
        price=1.0,
        circulating_now=1000,
        spot_klines=[],
        futures_klines=futures,
        now_ms=now,
    )
    assert result["status"] == "DATA_INSUFFICIENT"
    assert "spot" in result["reason"].lower()



def test_latest_closed_daily_candle_is_not_rejected_after_36_hours():
    now = 25 * DAY
    # Previous UTC daily candle opened 40 hours ago but closed before now.
    spot = [_row(now - 40 * 60 * 60 * 1000, base=1000, buy=900)]
    result = calculate_maximum_pump(
        price=1.0,
        circulating_now=1000,
        spot_klines=spot,
        futures_klines=[],
        now_ms=now,
    )
    assert result["status"] == "CALCULATED"
    assert result["spotNetBuyBase"] == 800.0
