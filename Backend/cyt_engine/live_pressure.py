"""Review-only live pressure and reversal state from the currently forming 1D candle.

This module does not modify or replace any CYT or technical-indicator formula.
"""
from __future__ import annotations

import math
import time
from typing import Any


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _number(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def build_live_pressure(
    symbol: str,
    raw_klines: list,
    last_price: float,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Build a provisional live state from Binance USD-M 1d klines.

    The final closed candle is never rewritten. The newest open kline is treated
    as provisional; Binance's kline 'x' flag determines whether it has closed.
    """
    now = int(now_ms if now_ms is not None else time.time() * 1000)
    parsed = []
    for row in raw_klines:
        if not isinstance(row, (list, tuple)) or len(row) < 11:
            continue
        try:
            parsed.append({
                "openTime": int(row[0]), "closeTime": int(row[6]),
                "open": _number(row[1]), "high": _number(row[2]),
                "low": _number(row[3]), "close": _number(row[4]),
                "volume": _number(row[5]), "quoteVolume": _number(row[7]),
                "trades": int(row[8]),
                "takerBuyBase": _number(row[9]),
                "takerBuyQuote": _number(row[10]),
                # REST klines field 11 is trade count, not the WebSocket `x` flag.
                # The REST closeTime is in the future while the candle is still forming.
                "isClosed": int(row[6]) < now,
            })
        except (TypeError, ValueError, OverflowError):
            continue
    if len(parsed) < 8:
        raise ValueError("Minimal 8 candle 1D diperlukan untuk membaca trend historis.")
    parsed.sort(key=lambda item: item["openTime"])
    current = parsed[-1]
    closed = [item for item in parsed if item["isClosed"]]
    if not closed:
        raise ValueError("Belum ada candle tertutup sebagai acuan trend.")
    current_price = _number(last_price, current["close"])
    if current_price <= 0 or current["open"] <= 0:
        raise ValueError("Harga live tidak valid.")

    baseline = closed[-7:]
    trend_return = (baseline[-1]["close"] / baseline[0]["close"] - 1.0) if len(baseline) >= 2 and baseline[0]["close"] > 0 else 0.0
    trend_state = "BEARISH" if trend_return < -0.003 else ("BULLISH" if trend_return > 0.003 else "SIDEWAYS")

    buy_ratio = current["takerBuyBase"] / current["volume"] if current["volume"] > 0 else 0.5
    buy_ratio = _clamp(buy_ratio, 0.0, 1.0)
    price_change = current_price / current["open"] - 1.0
    elapsed = _clamp((now - current["openTime"]) / 86_400_000.0, 0.0, 1.0)
    avg_volume = sum(x["volume"] for x in closed[-20:]) / max(1, len(closed[-20:]))
    expected_volume = max(avg_volume * max(elapsed, 1 / 24), 1e-12)
    volume_pace = current["volume"] / expected_volume if current["volume"] > 0 else 0.0

    # Bounded components: price impulse and taker-buy share carry most of the weight.
    price_component = _clamp(50.0 + price_change * 5000.0, 0.0, 100.0)
    buy_component = buy_ratio * 100.0
    volume_component = _clamp(50.0 + (math.log(max(volume_pace, 1e-6), 2) * 15.0), 0.0, 100.0)
    pressure = _clamp(price_component * 0.45 + buy_component * 0.40 + volume_component * 0.15, 0.0, 100.0)

    if trend_state == "BEARISH" and price_change > 0 and buy_ratio >= 0.55 and pressure >= 65:
        reversal_state = "REVERSAL_DEVELOPING"
        interpretation = "Tekanan beli live mulai melawan trend bearish; belum terkonfirmasi."
    elif trend_state == "BEARISH" and price_change > 0 and buy_ratio >= 0.52 and pressure >= 55:
        reversal_state = "EARLY_BULLISH_PRESSURE"
        interpretation = "Ada tekanan bullish awal, tetapi bukti belum cukup kuat."
    elif trend_state == "BEARISH":
        reversal_state = "BEARISH_CONTINUATION"
        interpretation = "Trend historis bearish dan tekanan live belum menunjukkan pembalikan kuat."
    elif pressure >= 65 and price_change > 0:
        reversal_state = "BULLISH_PRESSURE"
        interpretation = "Tekanan beli live dominan pada candle yang masih berjalan."
    elif pressure <= 40 and price_change < 0:
        reversal_state = "BEARISH_PRESSURE"
        interpretation = "Tekanan jual live dominan pada candle yang masih berjalan."
    else:
        reversal_state = "MIXED_PRESSURE"
        interpretation = "Tekanan live belum menunjukkan dominasi yang jelas."

    return {
        "ok": True, "symbol": symbol.upper(), "interval": "1d",
        "asOf": now, "candleOpenTime": current["openTime"],
        "candleCloseTime": current["closeTime"],
        "candleClosed": current["isClosed"],
        "lastPrice": current_price, "open": current["open"],
        "high": max(current["high"], current_price),
        "low": min(current["low"], current_price),
        "priceChangeFromOpen": price_change,
        "volume": current["volume"], "takerBuyBase": current["takerBuyBase"],
        "buyPressureRatio": buy_ratio, "volumePace": volume_pace,
        "elapsedFraction": elapsed, "trendState": trend_state,
        "trendReturn7d": trend_return, "livePressure": pressure,
        "reversalState": "CONFIRMED_CANDLE_CLOSED" if current["isClosed"] else reversal_state,
        "interpretation": ("Candle sudah ditutup; nilai live dikunci sebagai confirmed." if current["isClosed"] else interpretation),
        "dataMode": "CONFIRMED" if current["isClosed"] else "LIVE_PREVIEW",
        "currentCandle": {
            "date": current["openTime"],
            "open": current["open"],
            "high": max(current["high"], current_price),
            "low": min(current["low"], current_price),
            "close": current_price,
            "volume": current["volume"],
            "quoteVolume": current["quoteVolume"],
            "trades": current["trades"],
            "takerBuyBase": current["takerBuyBase"],
            "takerBuyQuote": current["takerBuyQuote"],
        },
    }
