"""Fetch, normalize and validate closed daily Binance Futures candles."""
from __future__ import annotations

import asyncio
import math
import os
import time
from typing import Any, Iterable

from .binance_client import BinanceFuturesClient
from .candle_store import CandleStore
from .universe import active_usdt_perpetuals

MIN_CLOSED_CANDLES = 90
DEFAULT_CANDLE_LIMIT = 90
DEFAULT_BATCH_SIZE = 20
DEFAULT_CACHE_TTL = float(os.getenv("CYT_DATA_CACHE_SECONDS", "900"))
STORE = CandleStore(ttl_seconds=DEFAULT_CACHE_TTL)


def normalize_closed_klines(raw: list, now_ms: int | None = None) -> list[dict[str, Any]]:
    """Convert Binance kline arrays to CYT candle dicts, excluding the open candle."""
    now = int(now_ms if now_ms is not None else time.time() * 1000)
    candles: list[dict[str, Any]] = []
    for row in raw:
        if not isinstance(row, (list, tuple)) or len(row) < 11:
            continue
        try:
            open_time, close_time = int(row[0]), int(row[6])
            if close_time >= now:
                continue
            candle = {
                "date": open_time,
                "open": float(row[1]),
                "high": float(row[2]),
                "low": float(row[3]),
                "close": float(row[4]),
                "volume": float(row[5]),
                "quoteVolume": float(row[7]),
                "trades": int(row[8]),
                "takerBuyBase": float(row[9]),
                "takerBuyQuote": float(row[10]),
            }
            numeric = [v for k, v in candle.items() if k != "date"]
            if not all(math.isfinite(v) for v in numeric):
                continue
            if candle["close"] <= 0 or candle["high"] < candle["low"] or candle["volume"] < 0:
                continue
            candles.append(candle)
        except (TypeError, ValueError, OverflowError):
            continue
    candles.sort(key=lambda item: item["date"])
    # Deduplicate by open time while preserving chronological order.
    unique: dict[int, dict[str, Any]] = {item["date"]: item for item in candles}
    return list(unique.values())


class CYTDataPipeline:
    def __init__(
        self,
        client: BinanceFuturesClient | None = None,
        store: CandleStore | None = None,
        candle_limit: int = DEFAULT_CANDLE_LIMIT,
        min_candles: int = MIN_CLOSED_CANDLES,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        if candle_limit < min_candles:
            raise ValueError("candle_limit cannot be lower than min_candles.")
        self.client = client
        self.store = store or STORE
        self.candle_limit = int(candle_limit)
        self.min_candles = int(min_candles)
        self.batch_size = max(1, int(batch_size))

    async def _fetch_symbol(self, client: BinanceFuturesClient, symbol: str, now_ms: int) -> dict[str, Any]:
        # Bucket harian UTC: cache tidak menyimpan kline lama melewati penutupan candle harian.
        utc_day = now_ms // 86_400_000
        key = f"binance:futures:1d:{symbol}:{self.candle_limit}:{utc_day}"
        cached = self.store.get(key)
        if cached is not None:
            return {"symbol": symbol, "ok": True, "cached": True, "candles": cached}
        raw = await client.klines(symbol, interval="1d", limit=self.candle_limit)
        candles = normalize_closed_klines(raw, now_ms=now_ms)
        if len(candles) < self.min_candles:
            return {
                "symbol": symbol,
                "ok": False,
                "cached": False,
                "candles": candles,
                "error": f"Only {len(candles)} closed daily candles; need {self.min_candles}.",
            }
        self.store.set(key, candles)
        return {"symbol": symbol, "ok": True, "cached": False, "candles": candles}

    async def scan_batch(
        self,
        symbols: Iterable[str],
        now_ms: int | None = None,
    ) -> dict[str, Any]:
        """Fetch one bounded batch. Caller controls pagination across all symbols."""
        own_client = self.client is None
        if own_client:
            async with BinanceFuturesClient(concurrency=min(self.batch_size, 5)) as client:
                return await self._scan_with_client(client, list(symbols), now_ms)
        return await self._scan_with_client(self.client, list(symbols), now_ms)

    async def _scan_with_client(
        self, client: BinanceFuturesClient, symbols: list[str], now_ms: int | None
    ) -> dict[str, Any]:
        if len(symbols) > self.batch_size:
            raise ValueError(f"Batch has {len(symbols)} symbols; maximum is {self.batch_size}.")
        now = int(now_ms if now_ms is not None else time.time() * 1000)
        tasks = [self._fetch_symbol(client, s.upper(), now) for s in symbols]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        rows = []
        for symbol, result in zip(symbols, results):
            if isinstance(result, Exception):
                rows.append({"symbol": symbol.upper(), "ok": False, "candles": [], "error": str(result)})
            else:
                rows.append(result)
        return {
            "ok": all(item["ok"] for item in rows),
            "count": len(rows),
            "success": sum(1 for item in rows if item["ok"]),
            "failed": sum(1 for item in rows if not item["ok"]),
            "results": rows,
        }

    async def discover_universe(self, client: BinanceFuturesClient | None = None) -> list[str]:
        if client is not None:
            info = await client.exchange_info()
        elif self.client is not None:
            info = await self.client.exchange_info()
        else:
            async with BinanceFuturesClient() as owned:
                info = await owned.exchange_info()
        return active_usdt_perpetuals(info)

    async def scan_all_batches(self, symbols: list[str] | None = None) -> list[dict[str, Any]]:
        """Convenience iterator collector; production Vercel routes should call scan_batch per page."""
        if symbols is None:
            symbols = await self.discover_universe()
        output = []
        for start in range(0, len(symbols), self.batch_size):
            output.append(await self.scan_batch(symbols[start:start + self.batch_size]))
        return output
