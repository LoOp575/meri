"""Per-coin SWMP pump-capacity model using Spot flow, historical response and ask liquidity."""
from __future__ import annotations

import math
from typing import Any, Sequence

WINDOW_MS = 24 * 60 * 60 * 1000
MIN_CALIBRATION_SAMPLES = 8


def _f(value: Any) -> float:
    try:
        out = float(value)
        return out if math.isfinite(out) else 0.0
    except (TypeError, ValueError):
        return 0.0


def _parts(row: Sequence[Any] | None) -> dict[str, float]:
    if row is None or len(row) < 11:
        return {"volumeBase": 0.0, "volumeQuote": 0.0, "buyBase": 0.0,
                "buyQuote": 0.0, "sellBase": 0.0, "sellQuote": 0.0,
                "netBuyBase": 0.0, "netBuyQuote": 0.0}
    base = max(0.0, _f(row[5]))
    quote = max(0.0, _f(row[7]))
    buy_base = min(base, max(0.0, _f(row[9])))
    buy_quote = min(quote, max(0.0, _f(row[10])))
    sell_base = max(0.0, base - buy_base)
    sell_quote = max(0.0, quote - buy_quote)
    return {"volumeBase": base, "volumeQuote": quote, "buyBase": buy_base,
            "buyQuote": buy_quote, "sellBase": sell_base, "sellQuote": sell_quote,
            "netBuyBase": buy_base - sell_base, "netBuyQuote": buy_quote - sell_quote}


def _window_parts(rows: Sequence[Sequence[Any]] | None, now_ms: int) -> dict[str, float]:
    """Aggregate closed candles covering the most recent 24h (hourly data)."""
    selected = []
    for row in rows or []:
        if len(row) < 11:
            continue
        close_time = int(_f(row[6]))
        if now_ms - WINDOW_MS <= close_time < now_ms:
            selected.append(row)
    totals = _parts(None)
    for row in selected:
        part = _parts(row)
        for key in totals:
            totals[key] += part[key]
    return totals


def _daily_response_calibration(rows: Sequence[Sequence[Any]] | None) -> dict[str, Any]:
    """Estimate a coin-specific upper-quartile positive price response per unit Spot imbalance."""
    responses: list[float] = []
    valid = sorted(
        (row for row in (rows or []) if len(row) >= 11),
        key=lambda row: int(_f(row[6])),
    )
    for previous, current in zip(valid, valid[1:]):
        previous_close = _f(previous[4])
        close = _f(current[4])
        quote = max(0.0, _f(current[7]))
        buy_quote = min(quote, max(0.0, _f(current[10])))
        if previous_close <= 0 or close <= 0 or quote <= 0:
            continue
        imbalance = (2.0 * buy_quote - quote) / quote
        log_return = math.log(close / previous_close)
        if imbalance > 0 and log_return > 0:
            responses.append(log_return / imbalance)
    responses.sort()
    if len(responses) < MIN_CALIBRATION_SAMPLES:
        return {"valid": False, "samples": len(responses), "responseBeta": None}
    # 75th percentile captures a stronger, but still historically observed, response.
    position = 0.75 * (len(responses) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    fraction = position - lower
    beta = responses[lower] * (1.0 - fraction) + responses[upper] * fraction
    return {"valid": math.isfinite(beta) and beta > 0,
            "samples": len(responses), "responseBeta": beta}


def calculate_maximum_pump(*, price: float, circulating_now: float | None,
    spot_klines: Sequence[Sequence[Any]] | None,
    futures_klines: Sequence[Sequence[Any]] | None, now_ms: int,
    spot_history_klines: Sequence[Sequence[Any]] | None = None,
    spot_ask_depth_5pct: float | None = None) -> dict[str, Any]:
    """Estimate pump capacity from current Spot flow, this coin's history and current ask depth.

    Circulating supply is an optional weighting/diagnostic input, never a hard gate.
    Futures remain a separate derivatives-pressure series and are not counted as Spot demand.
    """
    spot = _window_parts(spot_klines, now_ms)
    futures = _window_parts(futures_klines, now_ms)
    supply = _f(circulating_now)
    ask_depth = max(0.0, _f(spot_ask_depth_5pct))
    calibration = _daily_response_calibration(spot_history_klines)
    result = {
        "spot": spot, "futures": futures,
        "futuresNetBuyQuote": futures["netBuyQuote"],
        "futuresNetBuyBase": futures["netBuyBase"],
        "futuresNetPressurePctOfSupply": futures["netBuyBase"] / supply * 100 if supply > 0 else None,
        "spotNetBuyQuote": spot["netBuyQuote"],
        "spotNetBuyBase": spot["netBuyBase"],
        "spotTurnoverPctOfSupply": spot["volumeBase"] / supply * 100 if supply > 0 else None,
        "spotDemandPctOfSupply": spot["netBuyBase"] / supply * 100 if supply > 0 else None,
        "circulatingSupplyUsed": supply if supply > 0 else None,
        "supplyWeightApplied": supply > 0,
        "spotAskDepth5pctUsdt": ask_depth if ask_depth > 0 else None,
        "calibrationSamples": calibration["samples"],
        "responseBeta75": calibration["responseBeta"],
        "capApplied": False,
        "futuresTreatment": "Separate derivative pressure; not counted as spot token accumulation.",
    }
    if spot["volumeQuote"] <= 0:
        return {**result, "status": "DATA_INSUFFICIENT",
                "reason": "Pasangan Spot tidak tersedia atau data candle Spot 24 jam tidak ditemukan."}
    if price <= 0:
        return {**result, "status": "DATA_INSUFFICIENT",
                "reason": "Harga Spot saat ini tidak tersedia atau tidak valid."}
    if not calibration["valid"]:
        return {**result, "status": "CALIBRATION_INSUFFICIENT",
                "reason": f"Respons harga historis positif belum cukup untuk kalibrasi per koin (minimal {MIN_CALIBRATION_SAMPLES} sampel; tersedia {calibration['samples']})."}
    if ask_depth <= 0:
        return {**result, "status": "LIQUIDITY_INSUFFICIENT",
                "reason": "Ask depth Spot sampai rentang 5% tidak tersedia; kapasitas pump belum dapat disesuaikan dengan hambatan likuiditas."}

    positive_net_buy = max(0.0, spot["netBuyQuote"])
    positive_net_buy_base = max(0.0, spot["netBuyBase"])
    current_imbalance = positive_net_buy / spot["volumeQuote"]
    liquidity_multiplier = 1.0 + positive_net_buy / ask_depth
    futures_imbalance = (
        futures["netBuyQuote"] / futures["volumeQuote"]
        if futures["volumeQuote"] > 0 else 0.0
    )
    # Derivatives can amplify or oppose price pressure, but never become Spot accumulation.
    derivatives_multiplier = max(0.0, 1.0 + futures_imbalance) if futures["volumeQuote"] > 0 else 1.0
    supply_demand_ratio = positive_net_buy_base / supply if supply > 0 else 0.0
    supply_turnover_ratio = spot["volumeBase"] / supply if supply > 0 else 0.0
    # Supply is a dynamic per-coin modifier when available, never a required input.
    supply_multiplier = 1.0 + supply_demand_ratio * (1.0 + supply_turnover_ratio)
    estimated_log_return = calibration["responseBeta"] * current_imbalance * liquidity_multiplier * supply_multiplier * derivatives_multiplier
    try:
        estimated_pump_pct = math.expm1(estimated_log_return) * 100.0
    except OverflowError:
        estimated_pump_pct = float("inf")
    if not math.isfinite(estimated_pump_pct):
        return {**result, "status": "MODEL_NUMERIC_ERROR",
                "reason": "Hasil kalibrasi menghasilkan nilai numerik tidak valid."}
    return {
        **result, "status": "CALCULATED",
        "estimatedPumpPct": estimated_pump_pct,
        "estimatedMaxPrice": price * (1.0 + estimated_pump_pct / 100.0),
        "currentPrice": price,
        "currentSpotImbalance": current_imbalance,
        "liquidityMultiplier": liquidity_multiplier,
        "futuresImbalance": futures_imbalance if futures["volumeQuote"] > 0 else None,
        "derivativesMultiplier": derivatives_multiplier,
        "supplyDemandRatio": supply_demand_ratio if supply > 0 else None,
        "supplyTurnoverRatio": supply_turnover_ratio if supply > 0 else None,
        "supplyMultiplier": supply_multiplier,
        "formula": "100 * (exp(beta75_coin * SpotImbalance * LiquidityMultiplier * SupplyMultiplier * DerivativesMultiplier) - 1); SupplyMultiplier = 1 + (max(SpotNetBuyBase,0)/CirculatingSupply) * (1 + SpotVolumeBase/CirculatingSupply), or 1 without supply; DerivativesMultiplier = max(0, 1 + FuturesNetBuyQuote/FuturesQuoteVolume), or 1 without Futures data",
        "horizon": "Next 24H capacity estimate from current closed 24H Spot flow",
        "calibrationMethod": "75th percentile of positive daily log-price-return / Spot taker-imbalance ratios for this coin",
        "warning": "Estimasi kapasitas tekanan pump, bukan jaminan harga atau target trading. Supply hanya menjadi bobot tambahan jika tersedia; Futures tetap terpisah.",
    }
