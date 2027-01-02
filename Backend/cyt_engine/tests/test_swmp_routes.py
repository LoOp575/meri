"""Contract & robustness tests for the SWMP manual analysis module."""
import time

import httpx
from flask import Flask

from Backend import swmp_routes


class _Resp:
    def __init__(self, data, status_code=200, headers=None):
        self._data = data
        self.status_code = status_code
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}", request=None, response=self
            )

    def json(self):
        return self._data


def _fake_klines(now_ms):
    day = 86_400_000
    rows = []
    for i in range(95):
        ot = now_ms - (95 - i) * day
        c = 100.0 + i * 0.1
        rows.append([ot, str(c), str(c * 1.01), str(c * 0.99), str(c), "1000",
                     ot + day - 1, str(c * 1000), 100, "550", str(550 * c)])
    return rows


def _client(monkeypatch, *, oi_fails=False):
    now_ms = int(time.time() * 1000)

    def fake_get(self, url, params=None, headers=None):
        if "exchangeInfo" in url:
            return _Resp({"symbols": [{
                "symbol": "GUSDT", "contractType": "PERPETUAL",
                "quoteAsset": "USDT", "status": "TRADING",
            }]})
        if "klines" in url:
            return _Resp(_fake_klines(now_ms))
        if "openInterestHist" in url:
            if oi_fails:
                return _Resp({"code": -1121, "msg": "Invalid symbol."}, 400)
            return _Resp([{"timestamp": now_ms - (30 - i) * 86_400_000,
                           "sumOpenInterestValue": "100000"} for i in range(30)])
        if "fundingRate" in url:
            return _Resp([{"fundingTime": now_ms - (100 - i) * 28_800_000,
                           "fundingRate": "0.0001"} for i in range(100)])
        if "ticker/24hr" in url:
            return _Resp({"lastPrice": "109.4"})
        if "depth" in url:
            return _Resp({"asks": [["109.5", "100"]], "bids": [["109.4", "120"]]})
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(httpx.Client, "get", fake_get)
    swmp_routes._EXCHANGE_CACHE.clear()  # force fresh exchangeInfo
    app = Flask(__name__)
    app.register_blueprint(swmp_routes.swmp_bp)
    return app.test_client()


def test_swmp_page_and_symbol_validation(monkeypatch):
    c = _client(monkeypatch)
    page = c.get("/swmp")
    assert page.status_code == 200
    assert b"supplyNow" not in page.data and b"supplyOld" not in page.data
    bad = c.get("/api/swmp/analyze?symbol=G-USDT")
    assert bad.status_code == 400 and bad.get_json()["ok"] is False


def test_swmp_analyze_returns_auto_supply_payload(monkeypatch):
    from Backend import coinglass
    monkeypatch.setattr(coinglass, "resolve_supply", lambda _sym: {
        "status": "AVAILABLE", "circulatingNow": 1_000_000.0,
        "circulating90dAgo": 900_000.0, "totalSupply": 2_000_000.0,
        "source": "CoinGlass", "warning": None,
    })
    c = _client(monkeypatch)
    r = c.get("/api/swmp/analyze?symbol=GUSDT")
    body = r.get_json()
    assert r.status_code == 200 and body["ok"] is True
    assert body["supply"]["status"] == "AVAILABLE"
    assert body["supply"]["source"] == "CoinGlass"
    assert body["derivatives"]["oiSamples"] == 30
    assert body["derivatives"]["fundingSamples"] == 90
    assert "manual" in body["model"]["scanner"].lower()
    assert body["pumpEstimate"]["status"] == "CALCULATED"
    assert body["volume"]["source"] == "Binance Spot"
    assert body["volume"]["spotCandles30d"] > 0
    assert body["warnings"] == []
    # exchangeInfo kini ter-cache, tidak dipanggil ulang.
    assert swmp_routes._EXCHANGE_CACHE.get() is not None


def test_swmp_degrades_gracefully_when_oi_endpoint_fails(monkeypatch):
    c = _client(monkeypatch, oi_fails=True)
    r = c.get("/api/swmp/analyze?symbol=GUSDT")
    body = r.get_json()
    assert r.status_code == 200 and body["ok"] is True
    assert body["derivatives"]["oiChange"] is None
    assert any("openInterestHist" in w for w in body["warnings"])


def test_swmp_reports_upstream_endpoint_on_failure(monkeypatch):
    def failing_get(self, url, params=None):
        return _Resp({"code": -1003, "msg": "Too many requests"}, 429)

    monkeypatch.setattr(httpx.Client, "get", failing_get)
    monkeypatch.setattr(swmp_routes.time, "sleep", lambda _s: None)
    swmp_routes._EXCHANGE_CACHE.clear()
    app = Flask(__name__)
    app.register_blueprint(swmp_routes.swmp_bp)
    r = app.test_client().get("/api/swmp/analyze?symbol=GUSDT")
    body = r.get_json()
    assert r.status_code == 429
    assert "exchangeInfo" in body["endpoint"]


def test_coinglass_without_key_reports_honest_unavailable(monkeypatch):
    from Backend import coinglass

    monkeypatch.delenv("COINGLASS_API_KEY", raising=False)
    coinglass.CACHE.clear()
    out = coinglass.resolve_supply("GUSDT")
    assert out["status"] == "UNAVAILABLE"
    assert "COINGLASS_API_KEY" in out["warning"]
    assert out["circulatingNow"] is None and out["totalSupply"] is None


def test_coinglass_parses_history_and_total_supply(monkeypatch):
    from Backend import coinglass

    monkeypatch.setenv("COINGLASS_API_KEY", "test-key")
    coinglass.CACHE.clear()
    day_ms = 86_400_000
    now_ms = int(time.time() * 1000) // day_ms * day_ms

    seen_headers = []

    def fake_get(self, url, params=None, headers=None):
        seen_headers.append(headers or {})
        if "market-data-history" in url:
            return _Resp({"code": "0", "data": [
                {"timestamp": now_ms - 120 * day_ms, "circulating_supply": "8000000", "market_cap": 1},
                {"timestamp": now_ms - 90 * day_ms, "circulating_supply": "9000000", "market_cap": 1},
                {"timestamp": now_ms - day_ms, "circulating_supply": "10000000", "market_cap": 1},
            ]})
        if "unlock-list" in url:
            return _Resp({"code": "0", "data": [
                {"symbol": "G", "total_supply": "20000000", "circulating_supply": "10000000"},
            ]})
        raise AssertionError(url)

    monkeypatch.setattr(coinglass.httpx.Client, "get", fake_get)
    out = coinglass.resolve_supply("GUSDT")
    assert out["circulatingNow"] == 10_000_000.0
    assert out["circulating90dAgo"] == 9_000_000.0
    assert out["totalSupply"] == 20_000_000.0
    assert out["status"] == "AVAILABLE"
    assert all(h.get("CG-API-KEY") == "test-key" for h in seen_headers)


def test_swmp_autofills_supply_from_coinglass(monkeypatch):
    from Backend import coinglass

    monkeypatch.setenv("COINGLASS_API_KEY", "test-key")
    coinglass.CACHE.clear()
    monkeypatch.setattr(coinglass, "fetch_circulating_history", lambda _sym: {
        "symbol": "G", "circulatingNow": 10_000_000.0,
        "circulating90dAgo": 9_000_000.0, "lastDataTs": 0, "daysAvailable": 90,
    })
    monkeypatch.setattr(coinglass, "fetch_total_supply", lambda _sym: 20_000_000.0)
    c = _client(monkeypatch)
    r = c.get("/api/swmp/analyze?symbol=GUSDT&supply_now=123&supply_90d=100")
    body = r.get_json()
    assert r.status_code == 200 and body["ok"] is True
    assert body["supply"]["source"] == "CoinGlass"
    assert body["supply"]["circulatingNow"] == 10_000_000.0
    assert body["supply"]["circulatingNow"] == 10_000_000.0
    assert body["supply"]["totalSupply"] == 20_000_000.0
    assert body["volume"]["source"] == "Binance Spot"
    assert body["volume"]["spotCandles30d"] > 0
    assert body["pumpEstimate"]["status"] == "CALCULATED"
