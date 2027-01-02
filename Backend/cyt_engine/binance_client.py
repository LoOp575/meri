"""Async client for Binance USD-M Futures public market data.

No API key is required. This module intentionally contains no trading endpoints.
"""
from __future__ import annotations

import asyncio
import random
from typing import Any

import httpx

FAPI_BASE = "https://fapi.binance.com"
DEFAULT_TIMEOUT = 12.0
MAX_RETRIES = 3


class BinanceAPIError(RuntimeError):
    """Raised when Binance market data cannot be fetched safely."""


class BinanceFuturesClient:
    def __init__(
        self,
        base_url: str = FAPI_BASE,
        timeout: float = DEFAULT_TIMEOUT,
        concurrency: int = 5,
        retries: int = MAX_RETRIES,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.retries = max(0, int(retries))
        self._semaphore = asyncio.Semaphore(max(1, int(concurrency)))
        self._client = client
        self._owns_client = client is None

    async def __aenter__(self) -> "BinanceFuturesClient":
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self.timeout,
                headers={"accept": "application/json", "user-agent": "MERI-CYT/1.0"},
            )
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _get_json(self, path: str, params: dict[str, Any] | None = None) -> Any:
        if self._client is None:
            raise RuntimeError("Use BinanceFuturesClient with 'async with' or pass an AsyncClient.")
        url = f"{self.base_url}{path}"
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                async with self._semaphore:
                    response = await self._client.get(url, params=params)
                if response.status_code in (418, 429):
                    raise BinanceAPIError(f"Binance rate limited request ({response.status_code}).")
                if response.status_code >= 500:
                    raise BinanceAPIError(f"Binance server error: HTTP {response.status_code}.")
                response.raise_for_status()
                return response.json()
            except (httpx.TimeoutException, httpx.NetworkError, BinanceAPIError) as exc:
                last_error = exc
                if attempt >= self.retries:
                    break
                if isinstance(exc, BinanceAPIError) and "rate limited" in str(exc):
                    try:
                        retry_after = float(response.headers.get("Retry-After", "1"))
                    except (ValueError, TypeError, UnboundLocalError):
                        retry_after = 1.0
                    await asyncio.sleep(min(max(retry_after, 1.0), 15.0))
                else:
                    await asyncio.sleep(min(0.5 * (2 ** attempt) + random.random() * 0.2, 4.0))
            except httpx.HTTPStatusError as exc:
                raise BinanceAPIError(f"Binance returned HTTP {exc.response.status_code}.") from exc
        raise BinanceAPIError(f"Binance request failed: {last_error}") from last_error

    async def exchange_info(self) -> dict[str, Any]:
        data = await self._get_json("/fapi/v1/exchangeInfo")
        if not isinstance(data, dict) or not isinstance(data.get("symbols"), list):
            raise BinanceAPIError("Unexpected exchangeInfo response.")
        return data

    async def server_time(self) -> int:
        data = await self._get_json("/fapi/v1/time")
        return int(data["serverTime"])

    async def klines(self, symbol: str, interval: str = "1d", limit: int = 90) -> list:
        if interval != "1d":
            raise ValueError("CYT data pipeline only supports interval='1d'.")
        if not 1 <= int(limit) <= 1500:
            raise ValueError("Kline limit must be between 1 and 1500.")
        data = await self._get_json(
            "/fapi/v1/klines",
            {"symbol": symbol.upper(), "interval": interval, "limit": int(limit)},
        )
        if not isinstance(data, list):
            raise BinanceAPIError(f"Unexpected kline response for {symbol}.")
        return data
