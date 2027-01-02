"""Standalone SWMP research engine. It never imports or modifies CYT formulas."""
from __future__ import annotations

import math
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx
from flask import Blueprint, jsonify, request, send_from_directory

swmp_bp = Blueprint("swmp", __name__)
SYMBOL_RE = re.compile(r"^[A-Z0-9]{3,30}$")
BASE = "https://fapi.binance.com"
COINGLASS_BASE = "https://open-api-v4.coinglass.com"
COINGLASS_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
COINGLASS_CACHE_TTL = 6 * 60 * 60


def _coinglass_supply(futures_symbol: str) -> dict[str, Any]:
    """Return latest and ~90-day-old daily circulating supply snapshots."""
    api_key = os.getenv("COINGLASS_API_KEY", "").strip()
    if not api_key:
        return {"current": None, "old": None, "current_ts": None, "old_ts": None,
                "source": "CoinGlass", "status": "MISSING_API_KEY",
                "warning": "COINGLASS_API_KEY belum tersedia di environment."}

    asset = futures_symbol[:-4] if futures_symbol.endswith("USDT") else futures_symbol
    cached = COINGLASS_CACHE.get(asset)
    if cached and time.time() - cached[0] < COINGLASS_CACHE_TTL:
        return cached[1]

    try:
        response = httpx.get(
            f"{COINGLASS_BASE}/api/coin/market-data-history",
            params={"symbol": asset},
            headers={"CG-API-KEY": api_key, "accept": "application/json"},
            timeout=18.0,
        )
        response.raise_for_status()
        payload = response.json()
        if str(payload.get("code")) != "0":
            raise ValueError(str(payload.get("msg") or "CoinGlass returned a non-zero business code"))

        rows = payload.get("data") or []
        rows = sorted(
            (row for row in rows if isinstance(row, dict) and row.get("timestamp") is not None),
            key=lambda row: int(row.get("timestamp", 0)),
        )
        if not rows:
            result = {"current": None, "old": None, "current_ts": None, "old_ts": None,
                      "source": "CoinGlass", "status": "NO_HISTORY",
                      "warning": f"CoinGlass tidak memiliki histori supply untuk aset {asset}."}
        else:
            latest = rows[-1]
            target_ts = int(latest["timestamp"]) - 90 * 24 * 60 * 60 * 1000
            old = next((row for row in reversed(rows) if int(row["timestamp"]) <= target_ts), None)
            current_supply = _safe_float(latest.get("circulating_supply"), 0.0)
            old_supply = _safe_float(old.get("circulating_supply"), 0.0) if old else 0.0
            result = {
                "current": current_supply or None,
                "old": old_supply or None,
                "current_ts": int(latest["timestamp"]),
                "old_ts": int(old["timestamp"]) if old else None,
                "source": "CoinGlass",
                "status": "AVAILABLE" if current_supply > 0 and old_supply > 0 else (
                    "HISTORY_UNDER_90D" if current_supply > 0 else "NO_SUPPLY_VALUE"
                ),
                "warning": None if current_supply > 0 and old_supply > 0 else (
                    "Histori aset belum mencapai 90 hari; supply 90D lalu tidak tersedia."
                    if current_supply > 0 else "CoinGlass tidak mengembalikan nilai circulating supply yang valid."
                ),
            }
        COINGLASS_CACHE[asset] = (time.time(), result)
        return result
    except Exception as exc:
        return {"current": None, "old": None, "current_ts": None, "old_ts": None,
                "source": "CoinGlass", "status": "API_ERROR",
                "warning": f"CoinGlass supply tidak tersedia: {type(exc).__name__}"}


def _get(client: httpx.Client, path: str, params: dict[str, Any] | None = None):
    response = client.get(f"{BASE}{path}", params=params)
    response.raise_for_status()
    return response.json()


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _growth(now: float, before: float) -> float | None:
    return now / before - 1.0 if before > 0 else None


def _sum(rows: list[dict], key: str) -> float:
    return sum(_safe_float(row.get(key)) for row in rows)


def _depth_value(levels: list[list[str]], mid: float, band: float, asks: bool) -> float:
    total = 0.0
    for price_s, qty_s in levels:
        price, qty = _safe_float(price_s), _safe_float(qty_s)
        if price <= 0 or qty <= 0:
            continue
        within = price <= mid * (1 + band) if asks else price >= mid * (1 - band)
        if within:
            total += price * qty
    return total


def analyze(symbol: str, supply_now: float | None = None, supply_90d: float | None = None) -> dict[str, Any]:
    with httpx.Client(timeout=12.0, headers={"accept": "application/json", "user-agent": "MERI-SWMP/1.0"}) as client:
        info = _get(client, "/fapi/v1/exchangeInfo")
        contract = next((s for s in info.get("symbols", []) if s.get("symbol") == symbol), None)
        if not contract or contract.get("contractType") != "PERPETUAL" or contract.get("quoteAsset") != "USDT":
            raise ValueError("Simbol bukan kontrak USDT-M perpetual aktif di Binance.")

        raw = _get(client, "/fapi/v1/klines", {"symbol": symbol, "interval": "1d", "limit": 100})
        now_ms = int(time.time() * 1000)
        candles = [k for k in raw if int(k[6]) < now_ms]
        if len(candles) < 61:
            raise ValueError(f"Histori candle tertutup tidak cukup: {len(candles)} tersedia, minimal 61.")
        candles = candles[-90:]
        current = candles[-1]
        previous = candles[-31:-1] if len(candles) >= 61 else candles[:-30]
        older = candles[-61:-31] if len(candles) >= 61 else []
        close = _safe_float(current[4])
        quote_30 = sum(_safe_float(k[7]) for k in candles[-30:])
        quote_prev = sum(_safe_float(k[7]) for k in candles[-60:-30])
        base_30 = sum(_safe_float(k[5]) for k in candles[-30:])
        base_prev = sum(_safe_float(k[5]) for k in candles[-60:-30])
        buy_quote_30 = sum(_safe_float(k[10]) for k in candles[-30:])
        buy_base_30 = sum(_safe_float(k[9]) for k in candles[-30:])
        sell_quote_30 = max(0.0, quote_30 - buy_quote_30)
        sell_base_30 = max(0.0, base_30 - buy_base_30)
        net_quote = buy_quote_30 - sell_quote_30
        net_base = buy_base_30 - sell_base_30
        nbf = net_quote / quote_30 if quote_30 > 0 else 0.0
        price_return_30 = close / _safe_float(candles[-31][4], close) - 1 if _safe_float(candles[-31][4]) > 0 else 0.0

        oi_rows = _get(client, "/futures/data/openInterestHist", {"symbol": symbol, "period": "1d", "limit": 30})
        oi_rows = sorted(oi_rows, key=lambda x: int(x.get("timestamp", 0)))
        oi_first = _safe_float(oi_rows[0].get("sumOpenInterestValue")) if oi_rows else 0.0
        oi_last = _safe_float(oi_rows[-1].get("sumOpenInterestValue")) if oi_rows else 0.0
        oi_growth = _growth(oi_last, oi_first)
        funding_rows = _get(client, "/fapi/v1/fundingRate", {"symbol": symbol, "limit": 1000})
        funding_rows = funding_rows[-90:]
        funding_avg = sum(_safe_float(x.get("fundingRate")) for x in funding_rows) / len(funding_rows) if funding_rows else None
        funding_last = _safe_float(funding_rows[-1].get("fundingRate")) if funding_rows else None

        ticker = _get(client, "/fapi/v1/ticker/24hr", {"symbol": symbol})
        mid = _safe_float(ticker.get("lastPrice"), close)
        depth = _get(client, "/fapi/v1/depth", {"symbol": symbol, "limit": 1000})
        asks, bids = depth.get("asks", []), depth.get("bids", [])
        depth_stats = {}
        for band in (0.01, 0.02, 0.05):
            depth_stats[str(int(band * 100)) + "pct"] = {
                "askUsdt": _depth_value(asks, mid, band, True),
                "bidUsdt": _depth_value(bids, mid, band, False),
            }

    cg_supply = _coinglass_supply(symbol)
    # Manual query parameters remain as a fallback only when CoinGlass has no usable value.
    if cg_supply.get("current"):
        supply_now = cg_supply["current"]
    if cg_supply.get("old"):
        supply_90d = cg_supply["old"]
    supply_source = "CoinGlass" if cg_supply.get("current") else (
        "Manual fallback" if supply_now and supply_90d else "CoinGlass unavailable"
    )
    supply_growth = _growth(supply_now, supply_90d) if supply_now and supply_90d else None
    market_cap = mid * supply_now if supply_now else None
    swv = base_30 / supply_now * 100 if supply_now else None
    supply_net_pressure = net_base / supply_now * 100 if supply_now else None
    sanp = net_quote / market_cap * 100 if market_cap and market_cap > 0 else None
    target_rows = []
    for target in (0.19, 0.30, 0.50):
        target_rows.append({
            "targetPct": target * 100,
            "targetPrice": mid * (1 + target),
            "marketCapIncreaseUsdt": market_cap * target if market_cap else None,
            "targetMarketCapUsdt": market_cap * (1 + target) if market_cap else None,
            "note": "Market-cap delta, bukan modal masuk yang dibutuhkan."
        })

    return {
        "ok": True, "symbol": symbol, "source": "Binance USD-M Futures",
        "asOf": int(time.time() * 1000), "price": mid, "closedCandles": len(candles),
        "periodDays": 30, "supply": {
            "circulatingNow": supply_now, "circulating90dAgo": supply_90d,
            "growth90d": supply_growth, "source": supply_source,
            "status": "AVAILABLE" if supply_now and supply_90d else cg_supply.get("status", "INSUFFICIENT"),
            "currentAsOf": cg_supply.get("current_ts"),
            "historicalAsOf": cg_supply.get("old_ts"),
            "warning": None if supply_now and supply_90d else cg_supply.get("warning") or "Circulating supply tidak tersedia. Metrik berbobot supply dinonaktifkan."
        },
        "volume": {
            "base30d": base_30, "basePrev30d": base_prev, "baseGrowth": _growth(base_30, base_prev),
            "quote30dUsdt": quote_30, "quotePrev30dUsdt": quote_prev,
            "quoteGrowth": _growth(quote_30, quote_prev), "priceReturn30d": price_return_30,
            "takerBuyBase": buy_base_30, "takerSellBase": sell_base_30,
            "takerBuyQuoteUsdt": buy_quote_30, "takerSellQuoteUsdt": sell_quote_30,
            "netBuyBase": net_base, "netBuyUsdt": net_quote, "netBuyRatio": nbf,
            "swvPct": swv, "netPressureSupplyPct": supply_net_pressure,
            "supplyAdjustedNetPressurePct": sanp
        },
        "derivatives": {
            "oiValueFirstUsdt": oi_first or None, "oiValueLastUsdt": oi_last or None,
            "oiChange": oi_growth, "oiSamples": len(oi_rows),
            "fundingLatest": funding_last, "fundingMean": funding_avg,
            "fundingSamples": len(funding_rows)
        },
        "liquidity": {
            "depth": depth_stats,
            "bestBid": _safe_float(bids[0][0]) if bids else None,
            "bestAsk": _safe_float(asks[0][0]) if asks else None,
            "warning": "Snapshot order book dapat berubah cepat; kedalaman hanya sampai rentang yang tersedia."
        },
        "scenarios": target_rows,
        "model": {
            "status": "RESEARCH_ONLY",
            "upsideProbability": None,
            "sustainabilityProbability": None,
            "reason": "Belum ada dataset hasil historis berlabel untuk kalibrasi probabilitas. Model tidak mengarang persentase peluang.",
            "interpretation": "Net taker flow, suplai, OI, funding, dan kedalaman ditampilkan sebagai bukti terpisah. Market-cap increase bukan kebutuhan dana aktual."
        }
    }


@swmp_bp.get("/swmp")
def swmp_page():
    ui = Path(__file__).resolve().parent / "swmp_ui"
    return send_from_directory(ui, "index.html")


@swmp_bp.get("/api/swmp/analyze")
def swmp_analyze():
    symbol = (request.args.get("symbol") or "").strip().upper()
    if not SYMBOL_RE.fullmatch(symbol):
        return jsonify({"ok": False, "error": "Masukkan simbol futures, contoh GUSDT."}), 400
    supply_now = _safe_float(request.args.get("supply_now"), 0.0)
    supply_90d = _safe_float(request.args.get("supply_90d"), 0.0)
    try:
        result = analyze(symbol, supply_now or None, supply_90d or None)
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except httpx.HTTPStatusError as exc:
        return jsonify({"ok": False, "error": f"Binance API {exc.response.status_code}: data tidak tersedia atau rate limit."}), 502
    except Exception as exc:
        return jsonify({"ok": False, "error": f"SWMP data unavailable: {exc}"}), 502
