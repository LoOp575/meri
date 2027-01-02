"""Contract & robustness tests for SWMP reference data API."""
import time

import httpx
from flask import Flask

from Backend import swmp_routes


DAY = 86_400_000


class _Resp:
    def __init__(self, data, status_code=200, headers=None):
        self._data = data
        self.status_code = status_code
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(f"HTTP {self.status_code}", request=None, response=self)

    def json(self):
        return self._data


def _fake_klines(now_ms, interval_ms=DAY, count=95):
    rows = []
    for i in range(count):
        ot = now_ms - (count - i) * interval_ms
        close = 100.0 + i * 0.1
        rows.append([ot, str(close), str(close * 1.01), str(close * 0.99), str(close),
                     "1000", ot + interval_ms - 1, str(close * 1000), 100,
                     "550", str(550 * close)])
    return rows


def _client(monkeypatch, *, oi_fails=False):
    now_ms = int(time.time() * 1000)

    def fake_get(self, url, params=None, headers=None):
        params = params or {}
        if "exchangeInfo" in url:
            return _Resp({"symbols": [{
                "symbol": "GUSDT", "contractType": "PERPETUAL",
                "quoteAsset": "USDT", "status": "TRADING",
                "isSpotTradingAllowed": True,
            }]})
        if "klines" in url:
            interval = params.get("interval", "1d")
            return _Resp(_fake_klines(now_ms, 3_600_000 if interval == "1h" else DAY,
                                      25 if interval == "1h" else 95))
        if "openInterestHist" in url:
            if oi_fails:
                return _Resp({"code": -1121, "msg": "Invalid symbol."}, 400)
            return _Resp([{"timestamp": now_ms - (30 - i) * DAY,
                           "sumOpenInterestValue": "100000"} for i in range(30)])
        if "fundingRate" in url:
            return _Resp([{"fundingTime": now_ms - (100 - i) * 28_800_000,
                           "fundingRate": "0.0001"} for i in range(100)])
        if "ticker/24hr" in url:
            return _Resp({"lastPrice": "109.4", "volume": "25000", "quoteVolume": "2700000"})
        if "depth" in url:
            return _Resp({"asks": [["109.5", "100"]], "bids": [["109.4", "120"]]})
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(httpx.Client, "get", fake_get)
    swmp_routes._EXCHANGE_CACHE.clear()
    app = Flask(__name__)
    app.register_blueprint(swmp_routes.swmp_bp)
    return app.test_client()


def test_swmp_page_uses_bybit_browser_stream_and_new_engine(monkeypatch):
    c = _client(monkeypatch)
    page = c.get("/swmp")
    assert page.status_code == 200
    assert b"wss://stream.bybit.com/v5/public/linear" in page.data
    assert b"Market Stress &amp; Anomaly Detector" in page.data or b"Market Stress & Anomaly Detector" in page.data
    assert b"MAXIMUM PUMP ESTIMATE" not in page.data
    bad = c.get("/api/swmp/analyze?symbol=G-USDT")
    assert bad.status_code == 400 and bad.get_json()["ok"] is False


def test_swmp_analyze_keeps_coin_data_center_and_removes_legacy_pump(monkeypatch):
    c = _client(monkeypatch)
    r = c.get("/api/swmp/analyze?symbol=GUSDT")
    body = r.get_json()
    assert r.status_code == 200 and body["ok"] is True
    assert body["supply"]["status"] == "UNAVAILABLE"
    assert body["supply"]["source"] == "UNAVAILABLE"
    assert body["supply"]["circulatingNow"] is None
    assert "pumpEstimate" not in body
    assert "scenarios" not in body
    assert body["marketStressEngine"]["samplingMs"] == 100
    assert body["marketStressEngine"]["rollingWindow"] == 300
    assert body["volume"]["source"] == "Binance Spot"
    assert body["volume"]["spotCandles24h"] == 24
    assert body["derivatives"]["oiSamples"] == 30
    assert body["derivatives"]["fundingSamples"] == 90
    assert body["binanceAuth"]["authentication"] == "PUBLIC_ONLY"
    assert body["coinData"]["coin"]["symbol"] == "GUSDT"
    assert swmp_routes._EXCHANGE_CACHE.get() is not None


def test_swmp_degrades_gracefully_when_oi_endpoint_fails(monkeypatch):
    c = _client(monkeypatch, oi_fails=True)
    r = c.get("/api/swmp/analyze?symbol=GUSDT")
    body = r.get_json()
    assert r.status_code == 200 and body["ok"] is True
    assert body["derivatives"]["oiChange"] is None
    assert any("openInterestHist" in w for w in body["warnings"])


def test_swmp_reports_upstream_endpoint_on_failure(monkeypatch):
    def failing_get(self, url, params=None, headers=None):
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


def test_spot_pair_missing_is_reported_without_legacy_pump(monkeypatch):
    now_ms = int(time.time() * 1000)

    def fake_get(self, url, params=None, headers=None):
        if "exchangeInfo" in url and "https://api.binance.com" in url:
            return _Resp({"symbols": []})
        if "exchangeInfo" in url:
            return _Resp({"symbols": [{"symbol": "GUSDT", "contractType": "PERPETUAL",
                                      "quoteAsset": "USDT", "status": "TRADING"}]})
        if "klines" in url:
            interval = (params or {}).get("interval", "1d")
            return _Resp(_fake_klines(now_ms, 3_600_000 if interval == "1h" else DAY,
                                      25 if interval == "1h" else 95))
        if "openInterestHist" in url:
            return _Resp([])
        if "fundingRate" in url:
            return _Resp([])
        if "ticker/24hr" in url:
            return _Resp({"lastPrice": "109.4"})
        if "depth" in url:
            return _Resp({"asks": [], "bids": []})
        raise AssertionError(url)

    monkeypatch.setattr(httpx.Client, "get", fake_get)
    swmp_routes._EXCHANGE_CACHE.clear()
    app = Flask(__name__)
    app.register_blueprint(swmp_routes.swmp_bp)
    body = app.test_client().get("/api/swmp/analyze?symbol=GUSDT").get_json()
    assert "pumpEstimate" not in body
    assert any("SPOT_NOT_LISTED" in warning for warning in body["warnings"])
