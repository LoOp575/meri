from Backend.cyt_engine.live_pressure import build_live_pressure


def _rows(now):
    rows = []
    for i in range(10):
        open_time = now - (10 - i) * 86_400_000
        close = 100.0 - i
        rows.append([open_time, str(close), str(close + 1), str(close - 1),
                     str(close), "1000", open_time + 86_399_999,
                     "100000", "100", "500", "50000", True])
    # Current open candle: price recovering with dominant taker buys.
    # REST field 11 is a nonzero trade count, not a candle-closed flag.
    open_time = now - 3_600_000
    rows.append([open_time, "91", "96", "90", "95", "1200",
                 open_time + 86_399_999, "110000", "120", "720", "66000", 250])
    return rows


def test_live_pressure_detects_bullish_pressure_before_close():
    now = 1_800_000_000_000
    result = build_live_pressure("BTCUSDT", _rows(now), 95.5, now)
    assert result["dataMode"] == "LIVE_PREVIEW"
    assert result["trendState"] == "BEARISH"
    assert result["reversalState"] in {"REVERSAL_DEVELOPING", "EARLY_BULLISH_PRESSURE"}
    assert result["buyPressureRatio"] == 0.6


def test_closed_candle_is_marked_confirmed():
    now = 1_800_000_000_000
    rows = _rows(now)
    rows[-1][6] = now - 1
    result = build_live_pressure("BTCUSDT", rows, 95.0, now)
    assert result["dataMode"] == "CONFIRMED"
    assert result["reversalState"] == "CONFIRMED_CANDLE_CLOSED"


def test_live_pressure_rejects_insufficient_history():
    try:
        build_live_pressure("BTCUSDT", [], 100, 1_800_000_000_000)
    except ValueError as exc:
        assert "Minimal 8 candle" in str(exc)
    else:
        raise AssertionError("Expected insufficient-history error")
