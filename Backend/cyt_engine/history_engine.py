"""Point-in-time CYT history built only from candles available at each date."""
from __future__ import annotations

from typing import Any, Iterable

from .analysis_engine import validate_candles
from .screening import MIN_HISTORY, compute_features

# Three complete 30-day blocks are needed for the original model's full acceleration context.
FULL_WINDOW_CANDLES = 90


def build_history(
    symbol: str,
    candles: Iterable[dict[str, Any]],
    points: int = 90,
    window: int = FULL_WINDOW_CANDLES,
) -> dict[str, Any]:
    """Return the latest rolling points. Each point sees only its own trailing window.

    For 90 points with a 90-candle model window, 179 closed candles are needed.
    No future candle is passed to an earlier calculation.
    """
    if points < 1:
        raise ValueError("points must be at least 1.")
    if window < MIN_HISTORY:
        raise ValueError(f"window must be at least {MIN_HISTORY} candles.")
    rows = validate_candles(candles)
    required = window + points - 1
    if len(rows) < required:
        return {
            "ok": False,
            "symbol": symbol.upper(),
            "pointsRequested": points,
            "pointsAvailable": max(0, len(rows) - window + 1),
            "requiredCandles": required,
            "availableCandles": len(rows),
            "reason": f"Need {required} closed candles for {points} points with a {window}-candle window.",
            "series": [],
        }

    start = len(rows) - required
    series = []
    for end in range(start + window, len(rows) + 1):
        segment = rows[end - window:end]
        result = compute_features(segment)
        if not result.get("ok"):
            continue
        f = result["features"]
        s = result["scores"]
        series.append({
            "date": segment[-1].get("date"),
            "close": result["price"],
            "volume": segment[-1]["volume"],
            "quoteVolume": segment[-1]["quoteVolume"],
            "buyPressureRatio": (segment[-1]["takerBuyBase"] / segment[-1]["volume"]) if segment[-1]["volume"] > 0 else None,
            "vwap20": f["vwap20"],
            "closeVsVwap20": f["closeVsVwap20"],
            "Q_DR": s["demandQuality"],
            "S_DR": s["signal"],
            "P_acc": s["pAcceleration"],
            "S_FILE": s["instability"],
            "P_BAD": s["pAdverse"],
            "gOrganic": f["gOrganic"],
            "acceleration": f["acceleration"],
            "cashConversion": f["cashConversion"],
            "flowStability": f["flowStability"],
            "verdict": result["verdict"],
        })

    return {
        "ok": len(series) == points,
        "symbol": symbol.upper(),
        "pointsRequested": points,
        "pointsAvailable": len(series),
        "windowCandles": window,
        "requiredCandles": required,
        "availableCandles": len(rows),
        "series": series,
    }
