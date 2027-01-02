"""Contract tests for the MERI CYT Review API; no live Binance requests."""
from flask import Flask

from Backend import cyt_routes


def _candles(n=179):
    rows = []
    price = 100.0
    for i in range(n):
        price *= 1.001 + ((i % 7) - 3) * 0.0001
        volume = 1000.0 + i * 2.0 + (i % 5) * 7.0
        buy = volume * (0.51 + (i % 4) * 0.005)
        rows.append({
            "date": 1_700_000_000_000 + i * 86_400_000,
            "open": price * 0.999, "high": price * 1.01, "low": price * 0.99,
            "close": price, "volume": volume, "quoteVolume": volume * price,
            "trades": 100 + i, "takerBuyBase": buy, "takerBuyQuote": buy * price,
        })
    return rows


def _client():
    app = Flask(__name__)
    app.register_blueprint(cyt_routes.cyt_bp)
    return app.test_client()


def test_review_route_returns_scores_and_90_history_points(monkeypatch):
    monkeypatch.setattr(cyt_routes, "_load_closed_candles", lambda symbol: _candles())
    response = _client().get("/api/cyt/review?symbol=BTCUSDT")
    body = response.get_json()
    assert response.status_code == 200
    assert body["ok"] is True
    assert body["analysis"]["symbol"] == "BTCUSDT"
    assert set(body["analysis"]["scores"]) == {"Q_DR", "S_DR", "P_acc", "S_FILE", "P_BAD"}
    assert body["history"]["pointsAvailable"] == 90


def test_review_route_rejects_malformed_symbol():
    response = _client().get("/api/cyt/review?symbol=BTC-USDT")
    assert response.status_code == 400


def test_review_route_reports_upstream_failure(monkeypatch):
    def fail(_symbol):
        raise RuntimeError("Binance unavailable")
    monkeypatch.setattr(cyt_routes, "_load_closed_candles", fail)
    response = _client().get("/api/cyt/review?symbol=BTCUSDT")
    assert response.status_code == 502
    assert "Binance unavailable" in response.get_json()["error"]


def test_review_ui_route_serves_dashboard():
    response = _client().get("/api/cyt/ui")
    assert response.status_code == 200
    assert b"CYT Review" in response.data
    assert b"priceChart" in response.data



def test_live_review_route_returns_provisional_pressure(monkeypatch):
    payload = {
        "ok": True, "symbol": "BTCUSDT", "interval": "1d",
        "dataMode": "LIVE_PREVIEW", "trendState": "BEARISH",
        "livePressure": 68.2, "reversalState": "REVERSAL_DEVELOPING",
    }
    monkeypatch.setattr(cyt_routes, "_load_live_market", lambda symbol: payload)
    response = _client().get("/api/cyt/live/BTCUSDT")
    body = response.get_json()
    assert response.status_code == 200
    assert body["dataMode"] == "LIVE_PREVIEW"
    assert body["trendState"] == "BEARISH"
    assert body["reversalState"] == "REVERSAL_DEVELOPING"


def test_live_review_route_rejects_malformed_symbol():
    response = _client().get("/api/cyt/live/BTC-USDT")
    assert response.status_code == 400
