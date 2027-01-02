"""Supply-weighted SWMP model.

Core estimate is driven by spot-market net taker buying relative to circulating
supply, adjusted by spot turnover. Futures flow is reported separately and is
never counted as spot token accumulation. There is no fixed pump-percentage cap.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

DAY_MS = 86_400_000


def _f(value: Any) -> float:
    try:
        out = float(value)
        return out if math.isfinite(out) else 0.0
    except (TypeError, ValueError):
        return 0.0


def _parts(row: Sequence[Any] | None) -> dict[str, float]:
    """Binance kline: base vol [5], quote vol [7], taker buy base [9], quote [10]."""
    if row is None or len(row) < 11:
        return {"volumeBase": 0.0, "volumeQuote": 0.0,
                "buyBase": 0.0, "buyQuote": 0.0,
                "sellBase": 0.0, "sellQuote": 0.0,
                "netBuyBase": 0.0, "netBuyQuote": 0.0}
    base, quote = max(0.0, _f(row[5])), max(0.0, _f(row[7]))
    buy_base, buy_quote = max(0.0, _f(row[9])), max(0.0, _f(row[10]))
    sell_base, sell_quote = max(0.0, base - buy_base), max(0.0, quote - buy_quote)
    return {
        "volumeBase": base, "volumeQuote": quote,
        "buyBase": buy_base, "buyQuote": buy_quote,
        "sellBase": sell_base, "sellQuote": sell_quote,
        "netBuyBase": buy_base - sell_base,
        "netBuyQuote": buy_quote - sell_quote,
    }


def _latest_live(rows: Sequence[Sequence[Any]] | None, now_ms: int):
    for row in reversed(list(rows or [])):
        if len(row) > 6 and int(_f(row[6])) >= now_ms:
            return row
    return None


def calculate_maximum_pump(
    *,
    price: float,
    circulating_now: float | None,
    circulating_90d_ago: float | None,
    spot_klines: Sequence[Sequence[Any]] | None,
    futures_klines: Sequence[Sequence[Any]] | None,
    now_ms: int,
) -> dict[str, Any]:
    """Calculate a supply-weighted pressure estimate from the current daily flow.

    D = positive spot net-buy base / circulating supply
    T = spot total base volume / circulating supply
    SWMP% = D * (1 + T) * 100

    Futures net flow remains an independent derivative-pressure observation.
    It is not blended into spot demand because futures contracts do not directly
    represent spot token accumulation. Historical supply is required to validate
    the 90-day supply context, not to invent a future-price response coefficient.
    """
    supply = _f(circulating_now)
    old_supply = _f(circulating_90d_ago)
    if price <= 0 or supply <= 0 or old_supply <= 0:
        return {
            "status": "DATA_INSUFFICIENT",
            "reason": "Circulating supply sekarang dan 90 hari lalu wajib tersedia otomatis dari CoinGlass.",
            "capApplied": False,
        }

    spot = _parts(_latest_live(spot_klines, now_ms))
    futures = _parts(_latest_live(futures_klines, now_ms))
    if spot["volumeBase"] <= 0 and futures["volumeBase"] <= 0:
        return {
            "status": "DATA_INSUFFICIENT",
            "reason": "Candle perdagangan live Spot dan Futures belum tersedia.",
            "capApplied": False,
        }
    if spot["volumeBase"] <= 0:
        return {
            "status": "DATA_INSUFFICIENT",
            "reason": "Data candle Spot live tidak tersedia; futures tidak boleh dianggap akumulasi token Spot.",
            "spot": spot, "futures": futures, "capApplied": False,
        }

    market_cap = price * supply
    demand_ratio = max(0.0, spot["netBuyBase"]) / supply
    turnover_ratio = spot["volumeBase"] / supply
    pump_ratio = demand_ratio * (1.0 + turnover_ratio)
    estimated_price = price * (1.0 + pump_ratio)

    futures_net_ratio = futures["netBuyBase"] / supply if supply else 0.0
    supply_growth_90d = supply / old_supply - 1.0
    return {
        "status": "CALCULATED",
        "estimatedPumpPct": pump_ratio * 100.0,
        "estimatedMaxPrice": estimated_price,
        "currentPrice": price,
        "circulatingSupply": supply,
        "marketCap": market_cap,
        "spotDemandPctOfSupply": demand_ratio * 100.0,
        "spotTurnoverPctOfSupply": turnover_ratio * 100.0,
        "spotNetBuyQuote": spot["netBuyQuote"],
        "spotNetBuyBase": spot["netBuyBase"],
        "futuresNetBuyQuote": futures["netBuyQuote"],
        "futuresNetBuyBase": futures["netBuyBase"],
        "futuresNetPressurePctOfSupply": futures_net_ratio * 100.0,
        "spot": spot,
        "futures": futures,
        "supplyGrowth90dPct": supply_growth_90d * 100.0,
        "formula": "100 * max(spot_net_buy_base / circulating_supply, 0) * (1 + spot_volume_base / circulating_supply)",
        "futuresTreatment": "Separate derivative pressure; not counted as spot token accumulation.",
        "capApplied": False,
        "horizon": "Current 24H flow pressure snapshot",
        "warning": "Supply-weighted pressure estimate, not a guaranteed future price. It assumes observed spot net buying and turnover persist; order-book depth and liquidity can materially change realized price impact.",
    }
