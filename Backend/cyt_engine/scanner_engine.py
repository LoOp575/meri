"""Qualification rules for the automatic CYT market scanner."""
from __future__ import annotations

from typing import Any

QUALIFYING_VERDICT = "LONG"
WATCHLIST_VERDICT = "WATCH"


def classify_analysis(analysis: dict[str, Any]) -> str:
    """Use the original CYT verdict as-is; never create new score thresholds."""
    if not analysis.get("ok"):
        return "insufficient_data"
    verdict = str(analysis.get("verdict", "")).upper()
    if verdict == QUALIFYING_VERDICT:
        return "qualified"
    if verdict == WATCHLIST_VERDICT:
        return "watchlist"
    return "rejected"
