"""Binance market-data client for SWMP.

Market-data endpoints are public; X-MBX-APIKEY is attached when configured.
The API secret is never sent over the wire and is reserved for signed endpoints.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import time
from typing import Any
from urllib.parse import urlencode

import httpx

SPOT_BASE = "https://api.binance.com"
FUTURES_BASE = "https://fapi.binance.com"


def credentials() -> tuple[str, str]:
    return (
        os.getenv("BINANCE_API_KEY", "").strip(),
        os.getenv("BINANCE_API_SECRET", "").strip(),
    )


def credential_status() -> dict[str, Any]:
    key, secret = credentials()
    return {
        "apiKeyConfigured": bool(key),
        "apiSecretConfigured": bool(secret),
        "authentication": "API_KEY_HEADER" if key else "PUBLIC_ONLY",
        "signedAccessReady": bool(key and secret),
        "note": "SWMP market-data endpoints are public. The key is sent as X-MBX-APIKEY; the secret is only used to sign private endpoints if they are added later.",
    }


def request_headers() -> dict[str, str]:
    key, _ = credentials()
    headers = {"accept": "application/json", "user-agent": "MERI-SWMP/1.1"}
    if key:
        headers["X-MBX-APIKEY"] = key
    return headers


def signed_params(params: dict[str, Any] | None = None, *, recv_window: int = 5000) -> dict[str, Any]:
    """Build Binance HMAC-SHA256 signed parameters for future private endpoints."""
    key, secret = credentials()
    if not key or not secret:
        raise RuntimeError("BINANCE_API_KEY dan BINANCE_API_SECRET harus diset untuk endpoint signed.")
    output = dict(params or {})
    output.setdefault("recvWindow", recv_window)
    output["timestamp"] = int(time.time() * 1000)
    query = urlencode(output, doseq=True)
    output["signature"] = hmac.new(secret.encode(), query.encode(), hashlib.sha256).hexdigest()
    return output


def api_key_configured() -> bool:
    return bool(credentials()[0])
