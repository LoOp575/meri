"""Tests for automatic scanner qualification without changing CYT thresholds."""
from Backend.cyt_engine.scanner_engine import classify_analysis


def test_original_long_verdict_is_qualified():
    assert classify_analysis({"ok": True, "verdict": "LONG"}) == "qualified"


def test_original_watch_verdict_stays_separate():
    assert classify_analysis({"ok": True, "verdict": "WATCH"}) == "watchlist"


def test_other_verdicts_are_not_qualified():
    for verdict in ("NEUTRAL", "NO_SIGNAL", "AVOID"):
        assert classify_analysis({"ok": True, "verdict": verdict}) == "rejected"


def test_invalid_analysis_is_not_qualified():
    assert classify_analysis({"ok": False, "verdict": "LONG"}) == "insufficient_data"
