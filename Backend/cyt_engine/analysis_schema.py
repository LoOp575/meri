"""Stable response schema for CYT analysis; values are sourced from original formula output."""
from __future__ import annotations

from typing import Any


def analysis_payload(symbol: str, result: dict[str, Any], candle_count: int) -> dict[str, Any]:
    if not result.get("ok"):
        return {
            "ok": False,
            "symbol": symbol.upper(),
            "verdict": result.get("verdict", "INSUFFICIENT_DATA"),
            "reason": result.get("reason"),
            "bars": candle_count,
            "minBars": result.get("minBars"),
        }

    scores = result["scores"]
    features = result["features"]
    return {
        "ok": True,
        "symbol": symbol.upper(),
        "verdict": result["verdict"],
        "bars": candle_count,
        "price": result["price"],
        "scores": {
            "Q_DR": scores["demandQuality"],
            "S_DR": scores["signal"],
            "P_acc": scores["pAcceleration"],
            "S_FILE": scores["instability"],
            "P_BAD": scores["pAdverse"],
        },
        "features": features,
        "risk": result["risk"],
        "filters": result["filters"],
        "reasons": result["reasons"],
        "exitTriggers": result["exitTriggers"],
        "diagnostics": result["diagnostics"],
    }
