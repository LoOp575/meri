from urllib.parse import parse_qs, urlencode

from Backend import binance_client


def test_binance_api_key_is_added_as_header(monkeypatch):
    monkeypatch.setenv("BINANCE_API_KEY", "public-test-key")
    monkeypatch.setenv("BINANCE_API_SECRET", "secret-test-value")
    headers = binance_client.request_headers()
    assert headers["X-MBX-APIKEY"] == "public-test-key"
    assert "secret-test-value" not in str(headers)


def test_signed_params_uses_hmac_sha256(monkeypatch):
    import hashlib
    import hmac

    monkeypatch.setenv("BINANCE_API_KEY", "public-test-key")
    monkeypatch.setenv("BINANCE_API_SECRET", "secret-test-value")
    monkeypatch.setattr(binance_client.time, "time", lambda: 1700000000.0)
    params = binance_client.signed_params({"symbol": "BTCUSDT"})
    signature = params.pop("signature")
    query = urlencode(params, doseq=True)
    expected = hmac.new(b"secret-test-value", query.encode(), hashlib.sha256).hexdigest()
    assert signature == expected
    assert params["timestamp"] == 1700000000000
