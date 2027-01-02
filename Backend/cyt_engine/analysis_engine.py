"""Single-symbol CYT analysis adapter around the untouched original formula."""
from __future__ import annotations

import math
from typing import Any, Iterable

from .analysis_schema import analysis_payload
from .screening import MIN_HISTORY, compute_features

REQUIRED_CANDLE_FIELDS = (
    "open", "high", "low", "close", "volume", "quoteVolume",
    "trades", "takerBuyBase", "takerBuyQuote",
)


def validate_candles(candles: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate normalized daily candle dictionaries and require ascending dates."""
    rows = list(candles)
    cleaned = []
    previous_date = None
    for row in rows:
        if not isinstance(row, dict) or any(key not in row for key in REQUIRED_CANDLE_FIELDS):
            raise ValueError("Each candle must contain all normalized CYT fields.")
        item = dict(row)
        try:
            for key in REQUIRED_CANDLE_FIELDS:
                item[key] = float(item[key])
            if not all(math.isfinite(item[key]) for key in REQUIRED_CANDLE_FIELDS):
                raise ValueError("Non-finite candle values.")
            if (
                item["close"] <= 0
                or item["high"] < item["low"]
                or item["high"] < item["close"]
                or item["low"] > item["close"]
                or item["volume"] < 0
                or item["quoteVolume"] < 0
                or item["takerBuyBase"] < 0
                or item["takerBuyQuote"] < 0
                or item["takerBuyBase"] > item["volume"] * (1.0 + 1e-6)
            ):
                raise ValueError("Invalid OHLCV candle values.")
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid candle: {exc}") from exc
        date = item.get("date")
        if date is not None:
            try:
                item["date"] = int(date)
            except (TypeError, ValueError) as exc:
                raise ValueError("Candle date must be an integer timestamp.") from exc
            if previous_date is not None and item["date"] <= previous_date:
                raise ValueError("Candles must have unique, ascending dates.")
            previous_date = item["date"]
        cleaned.append(item)
    return cleaned


def analyze_symbol(symbol: str, candles: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Run the original CYT scoring formula once for a symbol's closed daily candles."""
    normalized = validate_candles(candles)
    if len(normalized) < MIN_HISTORY:
        return analysis_payload(
            symbol,
            {"ok": False, "verdict": "INSUFFICIENT_DATA",
             "reason": f"Need at least {MIN_HISTORY} daily candles, got {len(normalized)}.",
             "minBars": MIN_HISTORY},
            len(normalized),
        )
    result = compute_features(normalized)
    return analysis_payload(symbol, result, len(normalized))
