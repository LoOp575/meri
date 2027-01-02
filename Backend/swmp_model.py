"""Supply-weighted SWMP 24-hour pressure snapshot; circulating supply is current-only."""
from __future__ import annotations

import math
from typing import Any, Sequence

WINDOW_MS = 25 * 60 * 60 * 1000


def _f(value: Any) -> float:
    try:
        out = float(value)
        return out if math.isfinite(out) else 0.0
    except (TypeError, ValueError):
        return 0.0


def _parts(row: Sequence[Any] | None) -> dict[str, float]:
    if row is None or len(row) < 11:
        return {"volumeBase": 0.0, "volumeQuote": 0.0, "buyBase": 0.0,
                "buyQuote": 0.0, "sellBase": 0.0, "sellQuote": 0.0,
                "netBuyBase": 0.0, "netBuyQuote": 0.0}
    base = max(0.0, _f(row[5]))
    quote = max(0.0, _f(row[7]))
    buy_base = min(base, max(0.0, _f(row[9])))
    buy_quote = min(quote, max(0.0, _f(row[10])))
    sell_base = max(0.0, base - buy_base)
    sell_quote = max(0.0, quote - buy_quote)
    return {"volumeBase": base, "volumeQuote": quote, "buyBase": buy_base,
            "buyQuote": buy_quote, "sellBase": sell_base, "sellQuote": sell_quote,
            "netBuyBase": buy_base - sell_base, "netBuyQuote": buy_quote - sell_quote}


def _window_parts(rows: Sequence[Sequence[Any]] | None, now_ms: int) -> dict[str, float]:
    """Aggregate closed candles covering the most recent 24h (hourly data)."""
    selected = []
    for row in rows or []:
        if len(row) < 11:
            continue
        close_time = int(_f(row[6]))
        if now_ms - WINDOW_MS <= close_time < now_ms:
            selected.append(row)
    totals = _parts(None)
    for row in selected:
        part = _parts(row)
        for key in totals:
            totals[key] += part[key]
    return totals


def calculate_maximum_pump(*, price: float, circulating_now: float | None,
    spot_klines: Sequence[Sequence[Any]] | None,
    futures_klines: Sequence[Sequence[Any]] | None, now_ms: int) -> dict[str, Any]:
    spot = _window_parts(spot_klines, now_ms)
    futures = _window_parts(futures_klines, now_ms)
    supply = _f(circulating_now)
    result = {
        "spot": spot, "futures": futures,
        "futuresNetBuyQuote": futures["netBuyQuote"],
        "futuresNetBuyBase": futures["netBuyBase"],
        "futuresNetPressurePctOfSupply": futures["netBuyBase"] / supply * 100 if supply > 0 else None,
        "spotNetBuyQuote": spot["netBuyQuote"],
        "spotNetBuyBase": spot["netBuyBase"],
        "spotTurnoverPctOfSupply": spot["volumeBase"] / supply * 100 if supply > 0 else None,
        "spotDemandPctOfSupply": spot["netBuyBase"] / supply * 100 if supply > 0 else None,
        "capApplied": False,
        "futuresTreatment": "Separate derivative pressure; not counted as spot token accumulation.",
    }
    if spot["volumeBase"] <= 0:
        return {**result, "status": "DATA_INSUFFICIENT",
                "reason": "Pasangan Spot tidak tersedia atau data candle Spot 24 jam tidak ditemukan."}
    if price <= 0 or supply <= 0:
        return {**result, "status": "DATA_INSUFFICIENT",
                "reason": "Harga atau circulating supply saat ini tidak tersedia/valid."}
    demand = max(0.0, spot["netBuyBase"]) / supply
    turnover = spot["volumeBase"] / supply
    ratio = demand * (1.0 + turnover)
    return {**result, "status": "CALCULATED", "estimatedPumpPct": ratio * 100,
            "estimatedMaxPrice": price * (1.0 + ratio), "currentPrice": price,
            "circulatingSupply": supply, "marketCap": price * supply,
            "formula": "100 * max(spot_net_buy_base_24h / circulating_supply, 0) * (1 + spot_volume_base_24h / circulating_supply)",
            "horizon": "Rolling 24H closed-candle flow pressure snapshot",
            "warning": "Model tekanan permintaan berbobot supply, bukan jaminan harga. Dampak aktual juga bergantung pada likuiditas dan order book."}
