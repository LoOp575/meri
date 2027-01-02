"""Flask routes that expose original CYT analysis to the MERI Review client."""
from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any

from flask import Blueprint, jsonify, request, send_from_directory
import httpx

try:  # package import in tests; top-level import when Backend/Server.py is entrypoint
    from .cyt_engine.analysis_engine import analyze_symbol
    from .cyt_engine.data_pipeline import CYTDataPipeline, normalize_closed_klines
    from .cyt_engine.history_engine import build_history
    from .cyt_engine.binance_client import BinanceFuturesClient
    from .cyt_engine.scanner_engine import classify_analysis
    from .cyt_engine.live_pressure import build_live_pressure
    from .cyt_engine.factor_preview import build_factor_preview
except ImportError:  # pragma: no cover - deployment entrypoint compatibility
    from cyt_engine.analysis_engine import analyze_symbol
    from cyt_engine.data_pipeline import CYTDataPipeline, normalize_closed_klines
    from cyt_engine.history_engine import build_history
    from cyt_engine.binance_client import BinanceFuturesClient
    from cyt_engine.scanner_engine import classify_analysis
    from cyt_engine.live_pressure import build_live_pressure
    from cyt_engine.factor_preview import build_factor_preview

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


@cyt_bp.get("/review/<symbol>")
def cyt_review_page(symbol: str):
    """Serve the coin-specific Review route; the client fetches live CYT data."""
    if not SYMBOL_RE.fullmatch(symbol.upper()):
        return _error("Invalid futures symbol.")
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



@cyt_bp.get("/scan")
def cyt_scan_batch():
    """Scan one bounded page of the automatically discovered USDT perpetual universe.

    The browser requests successive pages so one serverless invocation never tries
    to process the entire market and exceed its execution window.
    """
    try:
        offset = max(0, int(request.args.get("offset", "0")))
        batch_size = min(20, max(1, int(request.args.get("batch_size", "10"))))
    except (TypeError, ValueError):
        return _error("offset dan batch_size harus berupa bilangan bulat.")

    async def run_batch():
        async with BinanceFuturesClient(concurrency=5) as client:
            pipeline = CYTDataPipeline(
                client=client,
                candle_limit=91,  # Binance includes the currently open daily candle.
                min_candles=90,
                batch_size=min(batch_size, 5),
            )
            symbols = await pipeline.discover_universe(client)
            selected = symbols[offset:offset + batch_size]
            if not selected:
                return {
                    "ok": True, "source": "Binance USD-M Futures", "interval": "1d",
                    "totalSymbols": len(symbols), "offset": offset, "processed": 0,
                    "nextOffset": None, "done": True, "qualified": [], "watchlist": [],
                    "rejected": 0, "failed": [],
                }

            # The pipeline enforces its own batch limit; process this page in safe
            # sub-batches while keeping a single HTTP client alive.
            rows = []
            for start in range(0, len(selected), pipeline.batch_size):
                page = await pipeline.scan_batch(selected[start:start + pipeline.batch_size])
                rows.extend(page.get("results", []))

            qualified, watchlist, failed = [], [], []
            rejected = 0
            for row in rows:
                symbol = row["symbol"]
                if not row.get("ok"):
                    failed.append({"symbol": symbol, "error": row.get("error", "Data unavailable")})
                    continue
                analysis = analyze_symbol(symbol, row["candles"][-90:])
                status = classify_analysis(analysis)
                item = {
                    "symbol": symbol,
                    "verdict": analysis.get("verdict"),
                    "price": analysis.get("price"),
                    "scores": analysis.get("scores", {}),
                    "features": analysis.get("features", {}),
                    "reasons": analysis.get("reasons", []),
                }
                if status == "qualified":
                    qualified.append(item)
                elif status == "watchlist":
                    watchlist.append(item)
                else:
                    rejected += 1

            qualified.sort(key=lambda x: (
                float(x.get("scores", {}).get("S_DR", 0) or 0),
                float(x.get("scores", {}).get("Q_DR", 0) or 0),
            ), reverse=True)
            watchlist.sort(key=lambda x: float(x.get("scores", {}).get("S_DR", 0) or 0), reverse=True)
            next_offset = offset + len(selected)
            return {
                "ok": True,
                "source": "Binance USD-M Futures",
                "interval": "1d",
                "totalSymbols": len(symbols),
                "offset": offset,
                "processed": len(selected),
                "nextOffset": next_offset if next_offset < len(symbols) else None,
                "done": next_offset >= len(symbols),
                "qualified": qualified,
                "watchlist": watchlist,
                "rejected": rejected,
                "failed": failed,
            }

    try:
        return jsonify(asyncio.run(run_batch()))
    except Exception as exc:
        return _error(f"CYT market scan gagal: {exc}", 502)


def _load_live_market(symbol: str) -> dict[str, Any]:
    """Fetch the currently forming daily kline and last traded price for Review only."""
    base = "https://fapi.binance.com/fapi/v1"
    with httpx.Client(timeout=8.0, headers={"accept": "application/json", "user-agent": "MERI-Review-Live/1.0"}) as client:
        klines_response = client.get(
            f"{base}/klines",
            params={"symbol": symbol, "interval": "1d", "limit": 35},
        )
        klines_response.raise_for_status()
        raw_klines = klines_response.json()
        price_response = client.get(
            f"{base}/ticker/price",
            params={"symbol": symbol},
        )
        price_response.raise_for_status()
        last_price = float(price_response.json()["price"])
    return build_live_pressure(symbol, raw_klines, last_price)


@cyt_bp.get("/live/<symbol>")
def cyt_review_live(symbol: str):
    """Review-only provisional live pressure; does not call or modify Scanner."""
    symbol = symbol.strip().upper()
    if not SYMBOL_RE.fullmatch(symbol):
        return _error("Invalid futures symbol.")
    try:
        return jsonify(_load_live_market(symbol))
    except Exception as exc:
        return _error(f"Live Review data unavailable: {exc}", 502)


@cyt_bp.get("/factor-live/<symbol>")
def cyt_review_factor_live(symbol: str):
    """Review-only provisional CYT factor point; never feeds Scanner or verdicts."""
    symbol = symbol.strip().upper()
    if not SYMBOL_RE.fullmatch(symbol):
        return _error("Invalid futures symbol.")
    try:
        base = "https://fapi.binance.com/fapi/v1"
        with httpx.Client(timeout=8.0, headers={"accept": "application/json", "user-agent": "MERI-Review-Factor/1.0"}) as client:
            response = client.get(
                f"{base}/klines",
                params={"symbol": symbol, "interval": "1d", "limit": REVIEW_CANDLES + 1},
            )
            response.raise_for_status()
            raw_klines = response.json()
            price_response = client.get(f"{base}/ticker/price", params={"symbol": symbol})
            price_response.raise_for_status()
            last_price = float(price_response.json()["price"])
        candles = normalize_closed_klines(raw_klines)
        live = build_live_pressure(symbol, raw_klines, last_price)
        current_candle = live.get("currentCandle")
        if not isinstance(current_candle, dict):
            raise ValueError("Current Binance candle is unavailable.")
        preview = build_factor_preview(
            candles,
            current_candle,
            live.get("elapsedFraction", 0.0),
        )
        return jsonify(preview)
    except Exception as exc:
        return _error(f"CYT factor preview unavailable: {exc}", 502)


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
