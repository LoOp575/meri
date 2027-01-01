"""Unit tests for Binance universe filtering and closed-candle normalization."""
from Backend.cyt_engine.data_pipeline import CYTDataPipeline, normalize_closed_klines
from Backend.cyt_engine.universe import active_usdt_perpetuals


def _row(open_time: int, close_time: int):
    return [open_time, "100", "105", "95", "102", "1000", close_time,
            "102000", 500, "600", "61200", "0"]


def test_universe_contains_only_active_usdt_perpetuals():
    info = {"symbols": [
        {"symbol": "BTCUSDT", "status": "TRADING", "contractType": "PERPETUAL", "quoteAsset": "USDT", "marginAsset": "USDT"},
        {"symbol": "ETHUSDT", "status": "TRADING", "contractType": "CURRENT_QUARTER", "quoteAsset": "USDT", "marginAsset": "USDT"},
        {"symbol": "BTCUSD_PERP", "status": "TRADING", "contractType": "PERPETUAL", "quoteAsset": "USD", "marginAsset": "BTC"},
        {"symbol": "OLDUSDT", "status": "PENDING_TRADING", "contractType": "PERPETUAL", "quoteAsset": "USDT", "marginAsset": "USDT"},
    ]}
    assert active_usdt_perpetuals(info) == ["BTCUSDT"]


def test_open_daily_candle_is_removed_and_closed_candles_normalized():
    rows = [_row(1, 99), _row(2, 1000)]
    candles = normalize_closed_klines(rows, now_ms=1000)
    assert len(candles) == 1
    assert candles[0]["date"] == 1
    assert candles[0]["takerBuyBase"] == 600.0
    assert candles[0]["trades"] == 500


def test_pipeline_requires_at_least_90_closed_daily_candles():
    try:
        CYTDataPipeline(candle_limit=89, min_candles=90)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected minimum candle validation.")
