"""CoinGlass v4 supply resolver (opsional) untuk SWMP.

TIDAK ada kredensial di kode. API key dibaca dari environment variable
`COINGLASS_API_KEY` dan dikirim lewat header `CG-API-KEY`.

Endpoints resmi CoinGlass v4 (plan Startup ke atas):
  - GET /api/coin/market-data-history?symbol=BTC
      -> harga, circulating_supply, dan market cap harian (string -> float)
  - GET /api/coin/unlock-list?page=1&per_page=500
      -> total_supply, circulating_supply, max_supply, total_locked (paginasi)

Bila key tidak ada / plan tidak mengizinkan / data tidak ditemukan, modul ini
TIDAK menebak angka: mengembalikan status jujur agar SWMP tetap bisa dipakai
dengan input manual.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Any

import httpx

DEFAULT_BASE = "https://open-api-v4.coinglass.com/api"
CACHE_TTL = 3600.0
MAX_UNLOCK_PAGES = 3
PER_PAGE = 500
DAY_MS = 86_400_000


class CoinGlassError(RuntimeError):
    """Gagal mengambil atau memvalidasi data dari CoinGlass."""

    def __init__(self, message: str, status: str = "ERROR") -> None:
        super().__init__(message)
        self.message = message
        self.status = status


class _TTLCache:
    def __init__(self, ttl: float = CACHE_TTL) -> None:
        self.ttl = ttl
        self._items: dict[str, tuple[float, Any]] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> Any | None:
        with self._lock:
            item = self._items.get(key)
            if not item:
                return None
            ts, value = item
            if time.monotonic() - ts >= self.ttl:
                self._items.pop(key, None)
                return None
            return value

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._items[key] = (time.monotonic(), value)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


CACHE = _TTLCache()


def api_key() -> str:
    return os.getenv("COINGLASS_API_KEY", "").strip()


def _base_url() -> str:
    return os.getenv("COINGLASS_API_BASE", DEFAULT_BASE).rstrip("/")


def _safe_float(value: Any) -> float | None:
    try:
        out = float(value)
        return out if out > 0 and out == out and abs(out) != float("inf") else None
    except (TypeError, ValueError):
        return None


def _get(client: httpx.Client, path: str, params: dict[str, Any] | None = None) -> Any:
    key = api_key()
    if not key:
        raise CoinGlassError("COINGLASS_API_KEY belum diset di environment.", "NO_API_KEY")
    try:
        response = client.get(
            f"{_base_url()}{path}",
            params=params,
            headers={"accept": "application/json", "CG-API-KEY": key},
        )
    except (httpx.TimeoutException, httpx.NetworkError) as exc:
        raise CoinGlassError(f"CoinGlass tidak dapat dijangkau: {exc}", "NETWORK") from exc

    if response.status_code in (401, 403):
        raise CoinGlassError(
            "CoinGlass menolak key/plan (HTTP "
            f"{response.status_code}) — endpoint ini butuh plan Startup ke atas.",
            "PLAN_OR_KEY",
        )
    if response.status_code == 429:
        raise CoinGlassError("CoinGlass rate limit (HTTP 429).", "RATE_LIMIT")
    if response.status_code >= 400:
        raise CoinGlassError(f"CoinGlass HTTP {response.status_code}.", "HTTP_ERROR")

    try:
        payload = response.json()
    except ValueError as exc:
        raise CoinGlassError("Respons CoinGlass bukan JSON.", "BAD_RESPONSE") from exc
    if not isinstance(payload, dict) or str(payload.get("code")) != "0":
        msg = payload.get("msg") if isinstance(payload, dict) else None
        raise CoinGlassError(
            f"CoinGlass code={payload.get('code') if isinstance(payload, dict) else '?'} "
            f"(plan/key mungkin tidak mengizinkan endpoint ini): {msg or 'tidak ada detail'}",
            "API_CODE",
        )
    return payload.get("data")


def fetch_circulating_history(symbol_base: str) -> dict[str, Any]:
    """Ambil circulating_supply sekarang dan ~90 hari lalu dari market-data-history."""
    sym = symbol_base.upper().strip()
    cached = CACHE.get(f"hist:{sym}")
    if cached is not None:
        return cached
    with httpx.Client(timeout=12.0, headers={"user-agent": "MERI-SWMP/1.0"}) as client:
        data = _get(client, "/coin/market-data-history", {"symbol": sym})
    if not isinstance(data, list) or not data:
        raise CoinGlassError(f"CoinGlass tidak punya riwayat suplai untuk {sym}.", "NOT_FOUND")
    rows = []
    for item in data:
        if not isinstance(item, dict):
            continue
        ts = item.get("timestamp")
        supply = _safe_float(item.get("circulating_supply"))
        if ts is None or supply is None:
            continue
        try:
            stamp = int(ts)
            # CoinGlass payloads may encode Unix seconds or milliseconds.
            if 0 < stamp < 1_000_000_000_000:
                stamp *= 1000
            rows.append((stamp, supply))
        except (TypeError, ValueError):
            continue
    if not rows:
        raise CoinGlassError(f"Data circulating_supply kosong untuk {sym}.", "NOT_FOUND")
    rows.sort(key=lambda pair: pair[0])
    now_ts, now_supply = rows[-1]
    target_ts = now_ts - 90 * DAY_MS
    oldest = rows[0][0]
    # Pilih titik terdekat ke 90 hari lalu; toleransi ±3 hari agar jujur.
    closest = min(rows, key=lambda pair: abs(pair[0] - target_ts))
    supply_90d = closest[1] if abs(closest[0] - target_ts) <= 3 * DAY_MS else None
    result = {
        "symbol": sym,
        "circulatingNow": now_supply,
        "circulating90dAgo": supply_90d,
        "lastDataTs": now_ts,
        "daysAvailable": max(0, int((now_ts - oldest) / DAY_MS)),
    }
    CACHE.set(f"hist:{sym}", result)
    return result


def fetch_total_supply(symbol_base: str) -> float | None:
    """Cari total_supply dari unlock-list (maksimal MAX_UNLOCK_PAGES halaman)."""
    sym = symbol_base.upper().strip()
    cache_key = f"total:{sym}"
    cached = CACHE.get(cache_key)
    if cached is not None:
        return cached
    with httpx.Client(timeout=12.0, headers={"user-agent": "MERI-SWMP/1.0"}) as client:
        for page in range(1, MAX_UNLOCK_PAGES + 1):
            data = _get(client, "/coin/unlock-list", {"page": page, "per_page": PER_PAGE})
            if not isinstance(data, list) or not data:
                break
            for item in data:
                if isinstance(item, dict) and str(item.get("symbol") or "").upper() == sym:
                    total = _safe_float(item.get("total_supply")) or _safe_float(item.get("max_supply"))
                    CACHE.set(cache_key, total)
                    return total
    CACHE.set(cache_key, None)
    return None


def resolve_supply(symbol: str) -> dict[str, Any]:
    """Resolver gabungan; selalu mengembalikan status yang jujur, tidak pernah mengarang angka."""
    base = symbol[:-4] if symbol.upper().endswith("USDT") else symbol.upper()
    out: dict[str, Any] = {
        "source": "coinglass",
        "status": "INSUFFICIENT",
        "circulatingNow": None,
        "circulating90dAgo": None,
        "totalSupply": None,
        "warning": None,
    }
    try:
        hist = fetch_circulating_history(base)
        out["circulatingNow"] = hist["circulatingNow"]
        out["circulating90dAgo"] = hist["circulating90dAgo"]
        out["lastDataTs"] = hist["lastDataTs"]
        out["status"] = "AVAILABLE" if hist["circulating90dAgo"] else "PARTIAL"
        if not hist["circulating90dAgo"]:
            out["warning"] = (
                f"CoinGlass hanya punya {hist['daysAvailable']} hari riwayat untuk {base}; "
                "data 90 hari belum tersedia otomatis sehingga estimasi pump dinonaktifkan."
            )
        try:
            out["totalSupply"] = fetch_total_supply(base)
        except CoinGlassError:
            # total_supply opsional; kegagalannya tidak membatalkan circulating supply.
            pass
    except CoinGlassError as exc:
        out["status"] = "UNAVAILABLE"
        out["warning"] = f"CoinGlass: {exc.message}"
    return out
