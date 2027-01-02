"""Standalone SWMP research engine. It never imports or modifies CYT formulas.

SWMP adalah modul analisis MANUAL satu koin — tidak menjalankan scanner otomatis.
Scanner otomatis tetap berada di CYT Review (/api/cyt/ui).
"""
from __future__ import annotations

import math
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
from flask import Blueprint, jsonify, request, send_from_directory

try:  # package import
    from .swmp_model import calculate_maximum_pump
    from . import binance_client
    from .swmp_data_center import build_coin_data
except ImportError:  # top-level entrypoint (Backend/ sebagai cwd, Vercel)
    import binance_client
    from swmp_data_center import build_coin_data
    from swmp_model import calculate_maximum_pump

swmp_bp = Blueprint("swmp", __name__)
SYMBOL_RE = re.compile(r"^[A-Z0-9]{3,30}$")
BASE = "https://fapi.binance.com"
DEFAULT_TIMEOUT = 8.0
MAX_RETRIES = 2
EXCHANGE_TTL = 300.0


class _ExchangeCache:
    """Cache exchangeInfo lokal (Vercel ephemeral) agar hemat weight & latency."""

    def __init__(self, ttl: float = EXCHANGE_TTL) -> None:
        self.ttl = ttl
        self._ts = 0.0
        self._info: dict[str, Any] | None = None
        self._lock = threading.Lock()

    def get(self) -> dict[str, Any] | None:
        with self._lock:
            if self._info is not None and time.monotonic() - self._ts < self.ttl:
                return self._info
            return None

    def set(self, info: dict[str, Any]) -> None:
        with self._lock:
            self._info = info
            self._ts = time.monotonic()

    def clear(self) -> None:
        with self._lock:
            self._info = None
            self._ts = 0.0


_EXCHANGE_CACHE = _ExchangeCache()


class SWMPUpstreamError(RuntimeError):
    """Gagal mengambil data dari Binance, lengkap dengan nama endpoint."""

    def __init__(self, endpoint: str, message: str) -> None:
        super().__init__(message)
        self.endpoint = endpoint
        self.message = message


def _get(
    client: httpx.Client,
    path: str,
    params: dict[str, Any] | None = None,
    *,
    retries: int = MAX_RETRIES,
) -> Any:
    """GET dengan retry/backoff untuk rate-limit, 5xx, timeout, dan network error."""
    last_error: Exception | None = None
    retry_after = 1.0
    for attempt in range(retries + 1):
        try:
            response = client.get(f"{BASE}{path}", params=params)
            if response.status_code in (418, 429):
                try:
                    retry_after = float(response.headers.get("Retry-After", "1"))
                except (ValueError, TypeError):
                    retry_after = 1.0
                raise SWMPUpstreamError(path, f"Binance rate limit (HTTP {response.status_code})")
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            detail = ""
            try:
                payload = exc.response.json()
                if isinstance(payload, dict) and payload.get("msg"):
                    detail = f" — {payload['msg']}"
            except ValueError:
                pass
            if status >= 500 and attempt < retries:
                last_error = SWMPUpstreamError(path, f"HTTP {status}")
                time.sleep(min(0.3 * (2 ** attempt) + random.random() * 0.1, 2.0))
                continue
            raise SWMPUpstreamError(path, f"Binance HTTP {status}{detail}") from exc
        except (httpx.TimeoutException, httpx.NetworkError, SWMPUpstreamError) as exc:
            last_error = exc
            if attempt >= retries:
                break
            if isinstance(exc, SWMPUpstreamError) and "rate limit" in str(exc):
                time.sleep(min(max(retry_after, 1.0), 6.0))
            else:
                time.sleep(min(0.3 * (2 ** attempt) + random.random() * 0.1, 2.0))
    raise SWMPUpstreamError(path, f"upstream gagal: {last_error}") from last_error


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _growth(now: float, before: float) -> float | None:
    return now / before - 1.0 if before > 0 else None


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


def _contract(client: httpx.Client, symbol: str) -> dict[str, Any]:
    info = _EXCHANGE_CACHE.get()
    if info is None:
        raw = _get(client, "/fapi/v1/exchangeInfo")
        if not isinstance(raw, dict) or not isinstance(raw.get("symbols"), list):
            raise SWMPUpstreamError("/fapi/v1/exchangeInfo", "respons exchangeInfo tidak valid.")
        info = raw
        _EXCHANGE_CACHE.set(info)
    contract = next((s for s in info["symbols"] if s.get("symbol") == symbol), None)
    if (
        not contract
        or contract.get("status") != "TRADING"
        or contract.get("contractType") != "PERPETUAL"
        or contract.get("quoteAsset") != "USDT"
    ):
        raise ValueError("Simbol bukan kontrak USDT-M perpetual aktif di Binance.")
    return contract


def analyze(
    symbol: str,
    supply_now: float | None,
    supply_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    warnings: list[str] = []
    with httpx.Client(timeout=DEFAULT_TIMEOUT, headers=binance_client.request_headers()) as client:
        contract_info = _contract(client, symbol)

        # Endpoint independen diambil paralel agar tidak melewati batas waktu serverless.
        def optional(path: str, params: dict[str, Any] | None = None) -> Any:
            try:
                return _get(client, path, params)
            except SWMPUpstreamError as exc:
                warnings.append(f"{path}: {exc.message}")
                return None

        def spot_klines() -> list:
            try:
                info_response = client.get("https://api.binance.com/api/v3/exchangeInfo", params={"symbol": symbol})
                info_response.raise_for_status()
                info = info_response.json()
                spot_symbols = info.get("symbols", []) if isinstance(info, dict) else []
                listed = any(x.get("symbol") == symbol and x.get("status") == "TRADING" and x.get("isSpotTradingAllowed", True) for x in spot_symbols)
                if not listed:
                    warnings.append(f"SPOT_NOT_LISTED: {symbol} tidak tersedia sebagai pasangan Spot aktif Binance.")
                    return []
                response = client.get("https://api.binance.com/api/v3/klines",
                    params={"symbol": symbol, "interval": "1h", "limit": 25})
                response.raise_for_status()
                payload = response.json()
                if not isinstance(payload, list):
                    raise ValueError("Respons Binance Spot klines bukan array.")
                return payload
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 400:
                    warnings.append(f"SPOT_NOT_LISTED: {symbol} tidak dikenali sebagai pasangan Spot Binance atau tidak aktif.")
                else:
                    warnings.append(f"Binance Spot HTTP {exc.response.status_code}: {exc}")
                return []
            except Exception as exc:
                warnings.append(f"Binance Spot data: {exc}")
                return []

        with ThreadPoolExecutor(max_workers=8) as pool:
            f_raw = pool.submit(_get, client, "/fapi/v1/klines", {"symbol": symbol, "interval": "1d", "limit": 100})
            f_futures_hourly = pool.submit(_get, client, "/fapi/v1/klines", {"symbol": symbol, "interval": "1h", "limit": 25})
            f_spot = pool.submit(spot_klines)
            f_spot_history = pool.submit(client.get, "https://api.binance.com/api/v3/klines", params={"symbol": symbol, "interval": "1d", "limit": 32})
            f_oi = pool.submit(optional, "/futures/data/openInterestHist", {"symbol": symbol, "period": "1d", "limit": 30})
            f_funding = pool.submit(optional, "/fapi/v1/fundingRate", {"symbol": symbol, "limit": 1000})
            f_ticker = pool.submit(_get, client, "/fapi/v1/ticker/24hr", {"symbol": symbol})
            f_depth = pool.submit(_get, client, "/fapi/v1/depth", {"symbol": symbol, "limit": 1000})
            f_spot_depth = pool.submit(client.get, "https://api.binance.com/api/v3/depth", params={"symbol": symbol, "limit": 1000})
            f_spot_ticker = pool.submit(client.get, "https://api.binance.com/api/v3/ticker/24hr", params={"symbol": symbol})
            raw = f_raw.result()
            futures_hourly_raw = f_futures_hourly.result()
            spot_raw = f_spot.result()
            try:
                spot_history_response = f_spot_history.result()
                spot_history_response.raise_for_status()
                spot_history_raw = spot_history_response.json()
                if not isinstance(spot_history_raw, list):
                    spot_history_raw = []
            except Exception as exc:
                warnings.append(f"Binance Spot historical klines unavailable: {exc}")
                spot_history_raw = []
            oi_rows = f_oi.result() or []
            funding_rows = f_funding.result() or []
            ticker = f_ticker.result()
            depth = f_depth.result()
            try:
                spot_depth_response = f_spot_depth.result()
                spot_depth_response.raise_for_status()
                spot_depth = spot_depth_response.json()
            except Exception as exc:
                warnings.append(f"Binance Spot depth unavailable: {exc}")
                spot_depth = {"asks": [], "bids": []}
            try:
                spot_ticker_response = f_spot_ticker.result()
                spot_ticker_response.raise_for_status()
                spot_ticker = spot_ticker_response.json()
            except Exception as exc:
                warnings.append(f"Binance Spot ticker unavailable: {exc}")
                spot_ticker = {}

        now_ms = int(time.time() * 1000)
        candles = [k for k in raw if int(k[6]) < now_ms]
        if len(candles) < 61:
            raise ValueError(f"Histori candle tertutup tidak cukup: {len(candles)} tersedia, minimal 61.")
        candles = candles[-90:]
        current = candles[-1]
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

        spot_closed = [k for k in spot_raw if isinstance(k, list) and len(k) > 10 and int(k[6]) < now_ms]
        spot_history_closed = [k for k in spot_history_raw if isinstance(k, list) and len(k) > 10 and int(k[6]) < now_ms]
        spot_history_30d = spot_history_closed[-30:]
        spot_price_return_30d = (
            _safe_float(spot_history_30d[-1][4]) / _safe_float(spot_history_30d[0][4]) - 1
            if len(spot_history_30d) >= 30 and _safe_float(spot_history_30d[0][4]) > 0 else None
        )
        spot_quote_volume_30d = sum(_safe_float(k[7]) for k in spot_history_30d)
        spot_net_buy_base_30d = sum(2 * _safe_float(k[9]) - _safe_float(k[5]) for k in spot_history_30d)
        spot_30 = spot_closed[-24:]
        futures_hourly_closed = [k for k in futures_hourly_raw if isinstance(k, list) and len(k) > 10 and int(k[6]) < now_ms]
        futures_24h = futures_hourly_closed[-24:]
        spot_quote_30 = sum(_safe_float(k[7]) for k in spot_30)
        spot_base_30 = sum(_safe_float(k[5]) for k in spot_30)
        spot_buy_quote_30 = sum(_safe_float(k[10]) for k in spot_30)
        spot_buy_base_30 = sum(_safe_float(k[9]) for k in spot_30)
        spot_sell_quote_30 = max(0.0, spot_quote_30 - spot_buy_quote_30)
        spot_sell_base_30 = max(0.0, spot_base_30 - spot_buy_base_30)
        spot_net_quote_30 = spot_buy_quote_30 - spot_sell_quote_30
        spot_net_base_30 = spot_buy_base_30 - spot_sell_base_30

        oi_rows = sorted(oi_rows, key=lambda x: int(x.get("timestamp", 0))) if isinstance(oi_rows, list) else []
        oi_first = _safe_float(oi_rows[0].get("sumOpenInterestValue")) if oi_rows else 0.0
        oi_last = _safe_float(oi_rows[-1].get("sumOpenInterestValue")) if oi_rows else 0.0
        oi_growth = _growth(oi_last, oi_first)
        if isinstance(funding_rows, list) and funding_rows:
            funding_rows = sorted(funding_rows, key=lambda x: int(x.get("fundingTime", 0)))[-90:]
        else:
            funding_rows = []
        funding_avg = sum(_safe_float(x.get("fundingRate")) for x in funding_rows) / len(funding_rows) if funding_rows else None
        funding_last = _safe_float(funding_rows[-1].get("fundingRate")) if funding_rows else None

        mid = _safe_float(ticker.get("lastPrice"), close)
        asks, bids = depth.get("asks", []), depth.get("bids", [])
        spot_asks, spot_bids = spot_depth.get("asks", []), spot_depth.get("bids", [])
        spot_mid = _safe_float(spot_ticker.get("lastPrice"), mid if "mid" in locals() else close)
        spot_depth_stats = {}
        for band in (0.01, 0.02, 0.05):
            spot_depth_stats[str(int(band * 100)) + "pct"] = {
                "askUsdt": _depth_value(spot_asks, spot_mid, band, True),
                "bidUsdt": _depth_value(spot_bids, spot_mid, band, False),
            }
        depth_stats = {}
        for band in (0.01, 0.02, 0.05):
            depth_stats[str(int(band * 100)) + "pct"] = {
                "askUsdt": _depth_value(asks, mid, band, True),
                "bidUsdt": _depth_value(bids, mid, band, False),
            }

    meta = supply_meta or {}
    supply_source = meta.get("source") or "UNAVAILABLE"
    total_supply = meta.get("totalSupply")
    supply_status = "AVAILABLE" if supply_now and supply_now > 0 else (meta.get("status") or "INSUFFICIENT")
    supply_warning = meta.get("warning") if supply_status == "INSUFFICIENT" else None
    supply_validation = "VALID" if supply_status == "AVAILABLE" else "INSUFFICIENT"
    if supply_now and total_supply and supply_now > total_supply:
        supply_validation = "INVALID_CIRCULATING_EXCEEDS_TOTAL"
        supply_warning = "Circulating supply melebihi total supply; estimasi pump dinonaktifkan."
    pump = calculate_maximum_pump(
        price=mid,
        circulating_now=supply_now if supply_validation == "VALID" else None,
        spot_klines=spot_raw,
        futures_klines=futures_24h,
        now_ms=now_ms,
    )
    if supply_validation != "VALID":
        pump = {**pump, "status": "DATA_INSUFFICIENT", "reason": supply_warning}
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
            "note": "Market-cap delta, bukan modal masuk yang dibutuhkan.",
        })

    return {
        "ok": True, "symbol": symbol, "source": "Binance Spot + USD-M Futures",
        "asOf": int(time.time() * 1000), "price": mid, "closedCandles": len(candles),
        "coinData": build_coin_data(
            symbol=symbol, contract=contract_info, spot_ticker=spot_ticker,
            futures_ticker=ticker, oi_rows=oi_rows,
            spot_available=bool(spot_raw), spot_depth=spot_depth,
            futures_depth=depth, fetched_at=int(time.time() * 1000),
            warnings=warnings, spot_daily=spot_history_30d,
            futures_daily=candles[-90:], spot_hourly=spot_30,
            futures_hourly=futures_24h, funding_rows=funding_rows,
        ),
        "binanceAuth": binance_client.credential_status(),
        "periodDays": 30, "supply": {
            "circulatingNow": supply_now,
            "totalSupply": total_supply,
            "source": supply_source,
            "status": supply_status,
            "validation": supply_validation,
            "warning": supply_warning,
            "note": "Metrik SWMP memakai circulating supply (bukan total supply) untuk market cap dan turnover.",
        },
        "volume": {
            "source": "Binance Spot",
            "base24h": spot_base_30 if spot_30 else None,
            "quote24hUsdt": spot_quote_30 if spot_30 else None,
            "takerBuyBase": spot_buy_base_30 if spot_30 else None,
            "takerSellBase": spot_sell_base_30 if spot_30 else None,
            "takerBuyQuoteUsdt": spot_buy_quote_30 if spot_30 else None,
            "takerSellQuoteUsdt": spot_sell_quote_30 if spot_30 else None,
            "netBuyBase": spot_net_base_30 if spot_30 else None,
            "netBuyUsdt": spot_net_quote_30 if spot_30 else None,
            "spotCandles24h": len(spot_30),
            "priceReturn30d": spot_price_return_30d,
            "historySamples30d": len(spot_history_30d),
            "quoteVolume30dUsdt": spot_quote_volume_30d if spot_history_30d else None,
            "netBuyBase30d": spot_net_buy_base_30d if spot_history_30d else None
        },
        "derivatives": {
            "oiValueFirstUsdt": oi_first or None, "oiValueLastUsdt": oi_last or None,
            "oiChange": oi_growth, "oiSamples": len(oi_rows),
            "fundingLatest": funding_last, "fundingMean": funding_avg,
            "fundingSamples": len(funding_rows),
            "futuresVolume30dBase": base_30,
            "futuresVolume30dQuoteUsdt": quote_30,
            "futuresTakerBuyBase30d": buy_base_30,
            "futuresTakerSellBase30d": sell_base_30,
            "futuresNetBuyBase30d": net_base,
            "futuresNetBuyQuote30dUsdt": net_quote,
            "futuresPriceReturn30d": price_return_30
        },
        "liquidity": {
            "depth": depth_stats,
            "spotDepth": spot_depth_stats,
            "spotBestBid": _safe_float(spot_bids[0][0]) if spot_bids else None,
            "spotBestAsk": _safe_float(spot_asks[0][0]) if spot_asks else None,
            "bestBid": _safe_float(bids[0][0]) if bids else None,
            "bestAsk": _safe_float(asks[0][0]) if asks else None,
            "warning": "Snapshot order book dapat berubah cepat; kedalaman hanya sampai rentang yang tersedia."
        },
        "pumpEstimate": pump,
        "scenarios": target_rows,
        "warnings": warnings,
        "model": {
            "status": "RESEARCH_ONLY",
            "upsideProbability": None,
            "sustainabilityProbability": None,
            "reason": "Belum ada dataset hasil historis berlabel untuk kalibrasi probabilitas. Model tidak mengarang persentase peluang.",
            "interpretation": "Net taker flow, suplai, OI, funding, dan kedalaman ditampilkan sebagai bukti terpisah. Market-cap increase bukan kebutuhan dana aktual.",
            "scanner": "TIDAK ADA — SWMP adalah analisis manual satu koin. Gunakan /api/cyt/ui untuk scanner otomatis."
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
    # Binance tidak menyediakan circulating supply. Jangan substitusi dengan data futures.
    supply_now = None
    supply_meta: dict[str, Any] = {
        "source": "UNAVAILABLE",
        "status": "UNAVAILABLE",
        "warning": "Binance market-data API tidak menyediakan circulating supply token.",
        "totalSupply": None,
    }
    try:
        result = analyze(symbol, supply_now, supply_meta=supply_meta)
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except SWMPUpstreamError as exc:
        status = 429 if "rate limit" in exc.message.lower() else 502
        return jsonify({
            "ok": False,
            "error": f"SWMP gagal mengambil data ({exc.endpoint}): {exc.message}",
            "endpoint": exc.endpoint,
        }), status
    except httpx.HTTPStatusError as exc:
        return jsonify({"ok": False, "error": f"Binance API {exc.response.status_code}: data tidak tersedia atau rate limit."}), 502
    except Exception as exc:
        return jsonify({"ok": False, "error": f"SWMP data unavailable: {exc}"}), 502
