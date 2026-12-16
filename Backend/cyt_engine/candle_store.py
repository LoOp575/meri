"""Small process-local TTL cache for exchange metadata and normalized candles.

Vercel instances are ephemeral: this cache is an optimization, not durable storage.
A later phase can add persistent storage without changing the CYT formula.
"""
from __future__ import annotations

import time
from threading import RLock
from typing import Any


class CandleStore:
    def __init__(self, ttl_seconds: float = 900.0, max_entries: int = 5000) -> None:
        self.ttl_seconds = max(1.0, float(ttl_seconds))
        self.max_entries = max(1, int(max_entries))
        self._items: dict[str, tuple[float, Any]] = {}
        self._lock = RLock()

    def get(self, key: str) -> Any | None:
        now = time.monotonic()
        with self._lock:
            item = self._items.get(key)
            if item is None:
                return None
            inserted, value = item
            if now - inserted >= self.ttl_seconds:
                self._items.pop(key, None)
                return None
            return value

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            if key not in self._items and len(self._items) >= self.max_entries:
                oldest = min(self._items, key=lambda k: self._items[k][0])
                self._items.pop(oldest, None)
            self._items[key] = (time.monotonic(), value)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
