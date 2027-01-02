"""Normalized SWMP coin data intake layer.

This module only organizes upstream observations. It does not calculate signals,
pump estimates, or alter the CYT scanner.
"""
from __future__ import annotations

from typing import Any


def _number(value: Any) -> float | None:
    try:
        result = float(value)
        return result if result == result and abs(result) != float("inf") else None
    except (TypeError, ValueError):
        return None


def build_coin_data(
    *, symbol: str, contract: dict[str, Any] | None,
    spot_ticker: dict[str, Any] | None, futures_ticker: dict[str, Any] | None,
    oi_rows: list[dict[str, Any]] | None, spot_available: bool,
    spot_depth: dict[str, Any] | None, futures_depth: dict[str, Any] | None,
    fetched_at: int, warnings: list[str] | None = None,
    spot_daily: list[Any] | None = None, futures_daily: list[Any] | None = None,
    spot_hourly: list[Any] | None = None, futures_hourly: list[Any] | None = None,
    funding_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Return a stable, source-aware container; unavailable values stay null."""
    contract = contract or {}
    spot_ticker = spot_ticker or {}
    futures_ticker = futures_ticker or {}
    oi_rows = oi_rows or []
    latest_oi = max(oi_rows, key=lambda row: int(row.get("timestamp") or 0), default={})
    circulating = _number(latest_oi.get("CMCCirculatingSupply"))
    supply_timestamp = latest_oi.get("timestamp") if circulating is not None else None

    return {
        "schemaVersion": "1.0",
        "symbol": symbol,
        "coin": {
            "symbol": symbol,
            "baseAsset": contract.get("baseAsset"),
            "quoteAsset": contract.get("quoteAsset"),
            "contractType": contract.get("contractType"),
            "tradingStatus": contract.get("status"),
            "spotAvailable": bool(spot_available),
            "futuresAvailable": bool(contract),
            "listingMetadata": {
                "onboardDate": contract.get("onboardDate"),
                "deliveryDate": contract.get("deliveryDate"),
                "underlyingType": contract.get("underlyingType"),
            },
        },
        "supply": {
            "circulating": circulating,
            "total": None,
            "max": None,
            "source": "Binance USD-M openInterestHist.CMCCirculatingSupply (CMC-provided)" if circulating is not None else None,
            "sourceTimestamp": supply_timestamp,
            "status": "AVAILABLE" if circulating is not None and circulating > 0 else "NOT_REPORTED",
            "note": "Do not substitute total/max supply or infer missing supply.",
        },
        "spot": {
            "available": bool(spot_available),
            "lastPrice": _number(spot_ticker.get("lastPrice")),
            "priceChange": _number(spot_ticker.get("priceChange")),
            "priceChangePercent": _number(spot_ticker.get("priceChangePercent")),
            "baseVolume": _number(spot_ticker.get("volume")),
            "quoteVolume": _number(spot_ticker.get("quoteVolume")),
            "weightedAveragePrice": _number(spot_ticker.get("weightedAvgPrice")),
            "tradeCount": _number(spot_ticker.get("count")),
            "takerBuyBase": _number(spot_ticker.get("takerBuyBaseVolume")),
            "takerBuyQuote": _number(spot_ticker.get("takerBuyQuoteVolume")),
            "bestBid": _number((spot_depth or {}).get("bids", [[None]])[0][0]) if (spot_depth or {}).get("bids") else None,
            "bestAsk": _number((spot_depth or {}).get("asks", [[None]])[0][0]) if (spot_depth or {}).get("asks") else None,
            "depth": spot_depth or {},
            "source": "Binance Spot REST",
        },
        "futures": {
            "available": bool(contract),
            "lastPrice": _number(futures_ticker.get("lastPrice")),
            "priceChange": _number(futures_ticker.get("priceChange")),
            "priceChangePercent": _number(futures_ticker.get("priceChangePercent")),
            "baseVolume": _number(futures_ticker.get("volume")),
            "quoteVolume": _number(futures_ticker.get("quoteVolume")),
            "weightedAveragePrice": _number(futures_ticker.get("weightedAvgPrice")),
            "tradeCount": _number(futures_ticker.get("count")),
            "takerBuyBase": _number(futures_ticker.get("takerBuyBaseVolume")),
            "takerBuyQuote": _number(futures_ticker.get("takerBuyQuoteVolume")),
            "bestBid": _number((futures_depth or {}).get("bids", [[None]])[0][0]) if (futures_depth or {}).get("bids") else None,
            "bestAsk": _number((futures_depth or {}).get("asks", [[None]])[0][0]) if (futures_depth or {}).get("asks") else None,
            "depth": futures_depth or {},
            "openInterestHistory": oi_rows,
            "source": "Binance USD-M Futures REST",
        },
        "history": {
            "spotDailyCandles": spot_daily or [],
            "futuresDailyCandles": futures_daily or [],
            "spotHourlyCandles": spot_hourly or [],
            "futuresHourlyCandles": futures_hourly or [],
            "openInterest": oi_rows,
            "funding": funding_rows or [],
            "samples": {
                "spotDaily": len(spot_daily or []),
                "futuresDaily": len(futures_daily or []),
                "spotHourly": len(spot_hourly or []),
                "futuresHourly": len(futures_hourly or []),
                "openInterest": len(oi_rows),
                "funding": len(funding_rows or []),
            },
        },
        "metadata": {
            "primaryProvider": "Binance",
            "fetchedAt": fetched_at,
            "warnings": warnings or [],
            "missingFields": [
                name for name, value in (
                    ("supply.circulating", circulating),
                    ("supply.total", None),
                    ("supply.max", None),
                ) if value is None
            ],
            "coverageNote": "Endpoint coverage varies by symbol and market listing.",
        },
    }
}
