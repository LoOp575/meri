"""Flask routes that expose original CYT analysis to the MERI Review client."""
from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any

from flask import Blueprint, jsonify, request, send_from_directory

try:  # package import in tests; top-level import when Backend/Server.py is entrypoint
    from .cyt_engine.analysis_engine import analyze_symbol
    from .cyt_engine.data_pipeline import CYTDataPipeline
    from .cyt_engine.history_engine import build_history
except ImportError:  # pragma: no cover - deployment entrypoint compatibility
    from cyt_engine.analysis_engine import analyze_symbol
    from cyt_engine.data_pipeline import CYTDataPipeline
    from cyt_engine.history_engine import build_history

cyt_bp = Blueprint("cyt_review", __name__, url_prefix="/api/cyt")
SYMBOL_RE = re.compile(r"^[A-Z0-9]{3,30}$")
REVIEW_CANDLES = 179  # 90 rolling points x 90-candle lookback


def _error(message: str, status: int = 400):
    return jsonify({"ok": False, "error": message}), status


def _symbol_arg() -> str | None:
    symbol = (request.args.get("symbol") or "").strip().upper()
    if not SYMBOL_RE.fullmatch(symbol):
        return None
    return symbol


def _load_closed_candles(symbol: str) -> list[dict[str, Any]]:
    """Fetch one bounded symbol request; network work is kept outside formula modules."""
    pipeline = CYTDataPipeline(
        candle_limit=REVIEW_CANDLES + 1,  # one extra slot because Binance includes the live daily candle
        min_candles=90,
        batch_size=1,
    )
    batch = asyncio.run(pipeline.scan_batch([symbol]))
    row = batch["results"][0] if batch.get("results") else None
    if not row or not row.get("ok"):
        reason = row.get("error", "Binance returned no candle data.") if row else "No result from Binance."
        raise RuntimeError(reason)
    return row["candles"]



@cyt_bp.get("/ui")
def cyt_review_ui():
    """Serve the standalone responsive Review dashboard."""
    ui_dir = Path(__file__).resolve().parent / "cyt_ui"
    return send_from_directory(ui_dir, "index.html")


@cyt_bp.get("/health")
def cyt_health():
    return jsonify({
        "ok": True,
        "service": "meri-cyt-review",
        "formula": "original-cyt",
        "interval": "1d",
        "candleLookback": REVIEW_CANDLES,
        "historyPoints": 90,
    })


@cyt_bp.get("/review")
def cyt_review():
    """One request for Review: current CYT scores plus 90 point point-in-time history."""
    symbol = _symbol_arg()
    if not symbol:
        return _error("Parameter symbol wajib dan harus berupa simbol futures, contoh BTCUSDT.")
    try:
        candles = _load_closed_candles(symbol)
        analysis = analyze_symbol(symbol, candles[-90:])
        history = build_history(symbol, candles, points=90, window=90)
        return jsonify({
            "ok": bool(analysis.get("ok") and history.get("ok")),
            "symbol": symbol,
            "source": "Binance USD-M Futures",
            "interval": "1d",
            "closedCandles": len(candles),
            "analysis": analysis,
            "history": history,
        })
    except Exception as exc:
        return _error(f"CYT review gagal: {exc}", 502)
