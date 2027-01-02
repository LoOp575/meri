"""Review-only provisional CYT factor preview; original scoring formulas remain untouched."""
from __future__ import annotations

from typing import Any

from .screening import MIN_HISTORY, compute_features


def _factor_values(result: dict[str, Any]) -> dict[str, float]:
    scores = result["scores"]
    return {
        "Q_DR": float(scores["demandQuality"]),
        "S_DR": float(scores["signal"]),
        "P_acc": float(scores["pAcceleration"]) * 100.0,
        "S_FILE": float(scores["instability"]),
        "P_BAD": float(scores["pAdverse"]) * 100.0,
    }


def build_factor_preview(
    closed_candles: list[dict[str, Any]],
    live_candle: dict[str, Any],
    elapsed_fraction: float,
) -> dict[str, Any]:
    """Blend the last closed CYT factors with a provisional current-candle recomputation.

    The raw model is called unchanged on two 90-candle windows. Only the displayed
    in-progress point is blended. At candle close the weight is exactly 1.0.
    """
    if len(closed_candles) < MIN_HISTORY:
        raise ValueError(f"Need at least {MIN_HISTORY} closed candles.")
    closed_window = closed_candles[-90:]
    live_window = closed_candles[-89:] + [dict(live_candle)]
    closed_result = compute_features(closed_window)
    live_result = compute_features(live_window)
    if not closed_result.get("ok") or not live_result.get("ok"):
        raise ValueError("CYT factor preview could not be computed.")

    p = max(0.0, min(1.0, float(elapsed_fraction)))
    smooth = 3.0 * p * p - 2.0 * p * p * p
    weight = 0.10 + 0.90 * smooth
    previous = _factor_values(closed_result)
    current = _factor_values(live_result)
    blended = {
        key: (1.0 - weight) * previous[key] + weight * current[key]
        for key in previous
    }
    # Exact equality at close avoids floating-point residue in the final point.
    if p >= 1.0:
        blended = current.copy()
    return {
        "ok": True,
        "elapsedFraction": p,
        "currentWeight": weight,
        "previousWeight": 1.0 - weight,
        "factors": blended,
        "rawCurrentFactors": current,
        "candleOpenTime": live_candle.get("date"),
        "mode": "CONFIRMED" if p >= 1.0 else "LIVE_PREVIEW",
    }
