"""Regressions for fixes found in the full repository audit."""
import json
import re
from pathlib import Path

from Backend.cyt_engine.analysis_engine import analyze_symbol, validate_candles
from Backend.cyt_engine.screening import compute_features

BACKEND = Path(__file__).resolve().parents[2]


def _candles(n=90, *, zero_volume_days=0, growth=0.01, taker=0.55):
    rows = []
    price = 100.0
    for i in range(n):
        vol = 1000.0 * (1.0 + growth) ** i
        if i < zero_volume_days:
            vol = 0.0
        price *= 1.001
        buy = vol * taker
        rows.append({
            "date": 1_700_000_000_000 + i * 86_400_000,
            "open": price * 0.999, "high": price * 1.01, "low": price * 0.99,
            "close": price, "volume": vol, "quoteVolume": vol * price,
            "trades": 100 + i, "takerBuyBase": buy, "takerBuyQuote": buy * price,
        })
    return rows


def test_ui_inline_scripts_have_no_stray_literal_newline():
    html = (BACKEND / "cyt_ui" / "index.html").read_text()
    scripts = re.findall(r"<script>(.*?)</script>", html, re.S)
    assert len(scripts) == 2
    for block in scripts:
        assert not re.search(r"(?m)^\\n", block)
    assert not re.search(r"(?m)^\\n<", html)


def test_legacy_modules_import_on_case_sensitive_filesystem():
    import Backend.Cryptorank
    import Backend.fokker_planck
    import Backend.market_data
    import Backend.Screner
    import Backend.Server
    assert Backend.market_data.seed_label("none") == "No data"
    assert Backend.market_data.seed_label("binance-vision") == "Live"


def test_dead_zone_61_to_89_candles_no_longer_forces_signal_to_zero():
    for n in (61, 75, 89):
        result = analyze_symbol("BTCUSDT", _candles(n))
        assert result["ok"] is True
        assert result["scores"]["S_DR"] > 0.0
        assert result["features"]["flowStability"] == 1.0


def test_zero_volume_days_not_counted_as_buy_dominant():
    rows = _candles(90, zero_volume_days=30, taker=0.0)
    result = compute_features(rows)
    assert result["features"]["grrAnalog"] == 0.0


def test_red_flag_is_hard_exclusion_over_billing_distortion():
    rows = _candles(90, growth=0.0)
    # USD volume naik tajam lewat harga, unit volume flat, plus event abnormal berkelompok.
    for i in range(60, 90):
        factor = 3.0 if i % 3 == 0 else 1.0
        rows[i]["quoteVolume"] = rows[i]["volume"] * rows[i]["close"] * factor
        if i in (70, 72, 74, 76):
            rows[i]["close"] *= 0.4 if i % 4 == 0 else 2.2
            rows[i]["high"] = max(rows[i]["high"], rows[i]["close"])
    result = compute_features(rows)
    assert result["filters"]["redFlagExcluded"] is True
    assert result["verdict"] == "AVOID"


def test_validate_candles_rejects_inconsistent_ohlcv():
    rows = _candles(61)
    rows[0]["high"] = rows[0]["close"] * 0.5
    try:
        validate_candles(rows)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected inconsistent OHLCV to be rejected")


def test_neuron_state_load_clamps_untrusted_client_values():
    from Backend.neuron import Neuron, W_CAP
    from Backend.neuron_memory import NeuronMemory

    n = Neuron.from_dict({
        "weights": {"screenSignal": 999.0},
        "cache": {"screenSignal": -5.0, "demandQuality": 1e30},
        "nUpdates": -42,
    })
    assert abs(n.weights["screenSignal"]) <= W_CAP
    assert n.cache["screenSignal"] >= 0.0
    assert n.cache["demandQuality"] <= 1e12
    assert n.n_updates == 0

    m = NeuronMemory.from_dict({
        "maxEpisodes": 10 ** 9,
        "episodes": [],
        # Pattern palsu tanpa episode tidak boleh dipercaya.
        "patterns": {"fake": {"n": 100, "successes": 100, "sumReturn": 999.0}},
    })
    assert m.max_episodes <= 2000
    assert m.patterns == {}
    assert json.dumps(m.to_dict())
