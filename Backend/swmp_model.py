"""SWMP Market Stress & Anomaly Detector reference mathematics.

The live 100 ms stream runs in the browser. This module mirrors the core
snapshot equations so they can be unit-tested independently of WebSockets.
"""
from __future__ import annotations

import math
from typing import Iterable

EPSILON = 1e-12


def _f(value: float) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else 0.0
    except (TypeError, ValueError):
        return 0.0


def rolling_zscore(current: float, history: Iterable[float], *, minimum: int = 300,
                   epsilon: float = EPSILON) -> float | None:
    """Z-score against prior samples only; None until the window is calibrated."""
    values = [_f(v) for v in history]
    if len(values) < minimum:
        return None
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    std = math.sqrt(variance)
    if std <= epsilon:
        return 0.0
    return (_f(current) - mean) / (std + epsilon)


def calculate_market_stress(*, previous_bid_volume: float, previous_ask_volume: float,
    bid_volume: float, ask_volume: float, market_buy: float, market_sell: float,
    previous_mid: float, mid: float, previous_imbalance: float | None = None,
    previous_return: float | None = None, epsilon: float = EPSILON) -> dict[str, float]:
    """Calculate 3-level stress tensor, estimated cancellations and commutator.

    Volumes are base-asset quantities. Cancellation is an estimate because
    aggregate depth deltas cannot perfectly distinguish cancels from executions
    when price levels roll into/out of the top three.
    """
    pb, pa = max(0.0, _f(previous_bid_volume)), max(0.0, _f(previous_ask_volume))
    b, a = max(0.0, _f(bid_volume)), max(0.0, _f(ask_volume))
    buy, sell = max(0.0, _f(market_buy)), max(0.0, _f(market_sell))
    cancel_bid = max(0.0, pb - b - sell)
    cancel_ask = max(0.0, pa - a - buy)
    sigma_xx = (buy + max(0.0, b - pb)) / (a + epsilon)
    sigma_yy = (sell + max(0.0, a - pa)) / (b + epsilon)
    tau_xy = (cancel_ask - cancel_bid) / (b + a + epsilon)
    tau_max = math.sqrt(((sigma_xx - sigma_yy) / 2.0) ** 2 + tau_xy ** 2)
    stress = (sigma_xx - sigma_yy) * (1.0 + abs(tau_max))
    imbalance = (b - a) / (b + a + epsilon)
    price_return = (mid - previous_mid) / previous_mid if previous_mid > 0 else 0.0
    commutator = (
        (_f(previous_imbalance) * price_return)
        - (_f(previous_return) * imbalance)
        if previous_imbalance is not None and previous_return is not None else 0.0
    )
    return {
        "cancelBid": cancel_bid, "cancelAsk": cancel_ask,
        "sigmaXX": sigma_xx, "sigmaYY": sigma_yy, "tauXY": tau_xy,
        "tauMax": tau_max, "stress": stress, "imbalance": imbalance,
        "priceReturn": price_return, "commutator": commutator,
    }


def temporal_contraction(values: Iterable[float], *, ticks: int = 15,
                         alpha: float = 0.25) -> float:
    """Exponentially contract the newest temporal stress samples."""
    samples = [_f(v) for v in values][-max(1, int(ticks)):][::-1]
    if not samples:
        return 0.0
    weights = [math.exp(-max(0.0, _f(alpha)) * k) for k in range(len(samples))]
    return sum(v * w for v, w in zip(samples, weights)) / sum(weights)


def directional_persistence(values: Iterable[float], *, ticks: int = 10) -> float:
    """Mean sign over the latest full window; zeros count as neutral."""
    window = max(1, int(ticks))
    samples = [_f(v) for v in values][-window:]
    if len(samples) < window:
        return 0.0
    return sum(1.0 if v > 0 else -1.0 if v < 0 else 0.0 for v in samples) / window
