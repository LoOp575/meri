"""Supply-weighted, coin-specific SWMP pump-capacity model.

The estimate is an empirical response extrapolation, not a price guarantee.
There is deliberately no fixed upper cap on the resulting percentage.
"""
from __future__ import annotations

from statistics import median
from typing import Any, Sequence

FUTURES_DEMAND_WEIGHT = 0.10
MIN_CALIBRATION_SAMPLES = 10
DAY_MS = 86_400_000


def _f(value: Any) -> float:
    try:
        out = float(value)
        return out if out == out and abs(out) != float("inf") else 0.0
    except (TypeError, ValueError):
        return 0.0


def _supply_for_day(current: float, old: float, index: int, total: int) -> float:
    if total <= 1:
        return current
    # Linear interpolation is only an estimate between the two observed supply
    # snapshots. The response reports this assumption explicitly.
    return old + (current - old) * (index / (total - 1))


def _daily_parts(row: Sequence[Any]) -> tuple[float, float, float, float]:
    """Return base volume, quote volume, taker-buy base, taker-buy quote."""
    if len(row) < 11:
        return 0.0, 0.0, 0.0, 0.0
    return _f(row[5]), _f(row[7]), _f(row[9]), _f(row[10])


def _net_base(row: Sequence[Any]) -> float:
    base, _, buy_base, _ = _daily_parts(row)
    return 2.0 * buy_base - base


def _weighted_net_base(spot_row: Sequence[Any] | None, futures_row: Sequence[Any] | None) -> float:
    spot_net = _net_base(spot_row) if spot_row is not None else 0.0
    futures_net = _net_base(futures_row) if futures_row is not None else 0.0
    return spot_net + FUTURES_DEMAND_WEIGHT * futures_net


def _median(values: list[float]) -> float | None:
    return float(median(values)) if values else None


def calculate_maximum_pump(
    *,
    price: float,
    circulating_now: float | None,
    circulating_90d_ago: float | None,
    spot_klines: Sequence[Sequence[Any]] | None,
    futures_klines: Sequence[Sequence[Any]] | None,
    now_ms: int,
) -> dict[str, Any]:
    """Estimate next-24h upside from today's net demand and the coin's own history.

    Historical feature: weighted net-buy base units / interpolated circulating
    supply. Historical response: next daily candle high / current close - 1.
    The median response-per-demand coefficient is applied to today's live
    weighted net-buy/supply pressure. No percentage cap is applied.
    """
    supply = _f(circulating_now)
    old_supply = _f(circulating_90d_ago)
    if price <= 0 or supply <= 0 or old_supply <= 0:
        return {"status": "DATA_INSUFFICIENT", "reason": "Harga dan dua titik circulating supply wajib valid."}

    spot_rows = list(spot_klines or [])
    futures_rows = list(futures_klines or [])

    def closed(rows: list[Sequence[Any]]) -> list[Sequence[Any]]:
        return [r for r in rows if len(r) > 6 and int(_f(r[6])) < now_ms]

    spot_closed, futures_closed = closed(spot_rows), closed(futures_rows)
    if len(futures_closed) < MIN_CALIBRATION_SAMPLES + 2:
        return {"status": "DATA_INSUFFICIENT", "reason": "Histori futures tertutup belum cukup untuk kalibrasi."}

    # Today's currently forming candle is preferred. If exchange returns only
    # closed candles, today's live demand cannot be estimated safely.
    spot_live = next((r for r in reversed(spot_rows) if len(r) > 6 and int(_f(r[6])) >= now_ms), None)
    futures_live = next((r for r in reversed(futures_rows) if len(r) > 6 and int(_f(r[6])) >= now_ms), None)
    if futures_live is None:
        return {"status": "DATA_INSUFFICIENT", "reason": "Candle futures hari ini belum tersedia."}

    live_supply = supply
    spot_base, spot_quote, spot_buy_base, spot_buy_quote = _daily_parts(spot_live) if spot_live else (0.0, 0.0, 0.0, 0.0)
    futures_base, futures_quote, futures_buy_base, futures_buy_quote = _daily_parts(futures_live)
    spot_sell_base = max(0.0, spot_base - spot_buy_base)
    futures_sell_base = max(0.0, futures_base - futures_buy_base)
    spot_net_base = 2.0 * spot_buy_base - spot_base
    futures_net_base = 2.0 * futures_buy_base - futures_base
    effective_net_base = spot_net_base + FUTURES_DEMAND_WEIGHT * futures_net_base
    demand_pressure = effective_net_base / live_supply
    turnover = (spot_base + FUTURES_DEMAND_WEIGHT * futures_base) / live_supply

    # Pair closed daily observations by date. For each day i, use the next
    # day's high as the realized upside response to day-i demand.
    spot_by_open = {int(_f(r[0])): r for r in spot_closed if len(r) > 10}
    futures_by_open = {int(_f(r[0])): r for r in futures_closed if len(r) > 10}
    common = sorted(set(futures_by_open))
    if len(common) < MIN_CALIBRATION_SAMPLES + 2:
        return {"status": "DATA_INSUFFICIENT", "reason": "Tanggal historis futures tidak cukup."}

    # Align spot candles by exact daily open timestamp. Missing spot days are
    # treated as no separately observed spot contribution, never fabricated.
    sample_coefficients: list[float] = []
    sample_turnovers: list[float] = []
    sample_pressures: list[float] = []
    count = len(common)
    for i in range(count - 1):
        ts = common[i]
        row_f = futures_by_open[ts]
        next_f = futures_by_open[common[i + 1]]
        row_s = spot_by_open.get(ts)
        close = _f(row_f[4])
        next_high = _f(next_f[2])
        if close <= 0 or next_high <= 0:
            continue
        hist_supply = _supply_for_day(old_supply, supply, i, count)
        if hist_supply <= 0:
            continue
        net_units = _weighted_net_base(row_s, row_f)
        pressure = net_units / hist_supply
        base_vol = _daily_parts(row_f)[0] + FUTURES_DEMAND_WEIGHT * (_daily_parts(row_s)[0] if row_s else 0.0)
        turnover_i = base_vol / hist_supply
        realized_upside = max(0.0, next_high / close - 1.0)
        if pressure > 0 and realized_upside > 0 and turnover_i > 0:
            sample_coefficients.append(realized_upside / pressure)
            sample_pressures.append(pressure)
            sample_turnovers.append(turnover_i)

    if len(sample_coefficients) < MIN_CALIBRATION_SAMPLES:
        return {
            "status": "DATA_INSUFFICIENT",
            "reason": f"Hanya {len(sample_coefficients)} sampel historis positif; minimal {MIN_CALIBRATION_SAMPLES}.",
            "calibrationSamples": len(sample_coefficients),
        }

    response_coefficient = _median(sample_coefficients)
    if response_coefficient is None or response_coefficient <= 0:
        return {"status": "DATA_INSUFFICIENT", "reason": "Koefisien respons historis tidak valid."}

    # No clipping: unusually strong demand can produce an estimate >100% or
    # >1000%. The UI must show this as a model estimate, not a guarantee.
    estimated_return = response_coefficient * max(0.0, demand_pressure)
    estimated_price = price * (1.0 + estimated_return)
    return {
        "status": "CALIBRATED" if spot_live is not None else "FUTURES_ONLY",
        "estimatedPumpPct": estimated_return * 100.0,
        "estimatedMaxPrice": estimated_price,
        "currentPrice": price,
        "demandPressurePct": demand_pressure * 100.0,
        "turnoverPct": turnover * 100.0,
        "effectiveNetBuyBase": effective_net_base,
        "spot": {
            "volumeBase": spot_base, "volumeQuote": spot_quote,
            "takerBuyBase": spot_buy_base, "takerSellBase": spot_sell_base,
            "netBuyBase": spot_net_base,
        },
        "futures": {
            "volumeBase": futures_base, "volumeQuote": futures_quote,
            "takerBuyBase": futures_buy_base, "takerSellBase": futures_sell_base,
            "netBuyBase": futures_net_base,
            "demandWeight": FUTURES_DEMAND_WEIGHT,
        },
        "calibrationSamples": len(sample_coefficients),
        "responseCoefficient": response_coefficient,
        "historicalDemandMedianPct": (_median(sample_pressures) or 0.0) * 100.0,
        "historicalTurnoverMedianPct": (_median(sample_turnovers) or 0.0) * 100.0,
        "supplyInterpolation": "Linear between CoinGlass circulating supply snapshots at -90D and now.",
        "capApplied": False,
        "horizon": "next 24h high, calibrated from historical daily candles",
        "warning": "Empirical research estimate, not a guaranteed price target. Thin liquidity, news, and large orders can change the outcome.",
    }
