"""Discover every currently tradable USDT-margined perpetual contract."""
from __future__ import annotations

from typing import Any


def active_usdt_perpetuals(exchange_info: dict[str, Any]) -> list[str]:
    """Return sorted symbols; no manual whitelist or volume cutoff is applied."""
    symbols: set[str] = set()
    for item in exchange_info.get("symbols", []):
        if not isinstance(item, dict):
            continue
        if (
            item.get("status") == "TRADING"
            and item.get("contractType") == "PERPETUAL"
            and item.get("quoteAsset") == "USDT"
            and item.get("marginAsset") == "USDT"
        ):
            symbol = str(item.get("symbol", "")).upper()
            if symbol.endswith("USDT"):
                symbols.add(symbol)
    return sorted(symbols)
