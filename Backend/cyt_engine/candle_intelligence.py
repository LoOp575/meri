"""Additive candle/technical analysis used only by the MERI Review endpoint.

This module is deliberately independent from CYT screening and scoring.
All inputs must be chronological, closed OHLCV candles.
"""
from __future__ import annotations

from math import isfinite, sqrt
from typing import Any

EPS = 1e-12


def _num(c: dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        value = float(c.get(key, default))
        return value if isfinite(value) else default
    except (TypeError, ValueError):
        return default


def _ema(values: list[float], period: int) -> list[float | None]:
    out: list[float | None] = [None] * len(values)
    if period <= 0 or len(values) < period:
        return out
    seed = sum(values[:period]) / period
    out[period - 1] = seed
    alpha = 2.0 / (period + 1.0)
    prev = seed
    for i in range(period, len(values)):
        prev = alpha * values[i] + (1.0 - alpha) * prev
        out[i] = prev
    return out


def _sma(values: list[float], period: int) -> list[float | None]:
    out: list[float | None] = [None] * len(values)
    if period <= 0:
        return out
    running = 0.0
    for i, value in enumerate(values):
        running += value
        if i >= period:
            running -= values[i - period]
        if i >= period - 1:
            out[i] = running / period
    return out


def _rolling_mid(highs: list[float], lows: list[float], period: int) -> list[float | None]:
    out: list[float | None] = [None] * len(highs)
    for i in range(period - 1, len(highs)):
        out[i] = (max(highs[i - period + 1:i + 1]) + min(lows[i - period + 1:i + 1])) / 2.0
    return out


def _atr(highs: list[float], lows: list[float], closes: list[float], period: int = 14) -> list[float | None]:
    tr = [highs[0] - lows[0]] if highs else []
    for i in range(1, len(highs)):
        tr.append(max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1])))
    out: list[float | None] = [None] * len(tr)
    if len(tr) < period:
        return out
    prev = sum(tr[:period]) / period
    out[period - 1] = prev
    for i in range(period, len(tr)):
        prev = ((period - 1) * prev + tr[i]) / period
        out[i] = prev
    return out


def _rsi(closes: list[float], period: int = 14) -> list[float | None]:
    out: list[float | None] = [None] * len(closes)
    if len(closes) <= period:
        return out
    gains, losses = [], []
    for i in range(1, len(closes)):
        change = closes[i] - closes[i - 1]
        gains.append(max(change, 0.0))
        losses.append(max(-change, 0.0))
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    out[period] = 100.0 if avg_loss <= EPS and avg_gain > EPS else (0.0 if avg_gain <= EPS else 100.0 - 100.0 / (1.0 + avg_gain / avg_loss))
    for i in range(period + 1, len(closes)):
        j = i - 1
        avg_gain = ((period - 1) * avg_gain + gains[j]) / period
        avg_loss = ((period - 1) * avg_loss + losses[j]) / period
        out[i] = 100.0 if avg_loss <= EPS and avg_gain > EPS else (0.0 if avg_gain <= EPS else 100.0 - 100.0 / (1.0 + avg_gain / avg_loss))
    return out


def _mfi(highs: list[float], lows: list[float], closes: list[float], volumes: list[float], period: int = 14) -> list[float | None]:
    out: list[float | None] = [None] * len(closes)
    typical = [(h + l + c) / 3.0 for h, l, c in zip(highs, lows, closes)]
    positive, negative = [0.0] * len(closes), [0.0] * len(closes)
    for i in range(1, len(closes)):
        flow = typical[i] * volumes[i]
        if typical[i] > typical[i - 1]:
            positive[i] = flow
        elif typical[i] < typical[i - 1]:
            negative[i] = flow
    for i in range(period, len(closes)):
        pos, neg = sum(positive[i - period + 1:i + 1]), sum(negative[i - period + 1:i + 1])
        out[i] = 100.0 if neg <= EPS and pos > EPS else (0.0 if pos <= EPS else 100.0 - 100.0 / (1.0 + pos / neg))
    return out


def _adx(highs: list[float], lows: list[float], closes: list[float], period: int = 14):
    n = len(closes)
    tr, plus_dm, minus_dm = [0.0] * n, [0.0] * n, [0.0] * n
    for i in range(1, n):
        up, down = highs[i] - highs[i - 1], lows[i - 1] - lows[i]
        plus_dm[i] = up if up > down and up > 0 else 0.0
        minus_dm[i] = down if down > up and down > 0 else 0.0
        tr[i] = max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
    atr_s, plus_s, minus_s = [None] * n, [None] * n, [None] * n
    if n <= period:
        return atr_s, plus_s, minus_s, [None] * n
    tr_sum, p_sum, m_sum = sum(tr[1:period + 1]), sum(plus_dm[1:period + 1]), sum(minus_dm[1:period + 1])
    dx = [None] * n
    for i in range(period, n):
        if i > period:
            tr_sum = tr_sum - tr_sum / period + tr[i]
            p_sum = p_sum - p_sum / period + plus_dm[i]
            m_sum = m_sum - m_sum / period + minus_dm[i]
        atr_s[i] = tr_sum / period
        plus_s[i] = 100.0 * p_sum / tr_sum if tr_sum > EPS else 0.0
        minus_s[i] = 100.0 * m_sum / tr_sum if tr_sum > EPS else 0.0
        denom = (plus_s[i] or 0.0) + (minus_s[i] or 0.0)
        dx[i] = 100.0 * abs((plus_s[i] or 0.0) - (minus_s[i] or 0.0)) / denom if denom > EPS else 0.0
    adx: list[float | None] = [None] * n
    valid = [float(x) for x in dx[period:] if x is not None]
    if len(valid) >= period:
        start = period * 2 - 1
        prev = sum(valid[:period]) / period
        adx[start] = prev
        for i in range(start + 1, n):
            if dx[i] is not None:
                prev = ((period - 1) * prev + float(dx[i])) / period
                adx[i] = prev
    return atr_s, plus_s, minus_s, adx


def _cmf(highs: list[float], lows: list[float], closes: list[float], volumes: list[float], period: int = 20):
    mult = [((2 * c - h - l) / (h - l)) if h > l else 0.0 for h, l, c in zip(highs, lows, closes)]
    out: list[float | None] = [None] * len(closes)
    for i in range(period - 1, len(closes)):
        vol = sum(volumes[i - period + 1:i + 1])
        out[i] = sum(mult[j] * volumes[j] for j in range(i - period + 1, i + 1)) / vol if vol > EPS else 0.0
    return out


def _bollinger(closes: list[float], period: int = 20, deviations: float = 2.0):
    mid = _sma(closes, period)
    upper, lower = [None] * len(closes), [None] * len(closes)
    for i in range(period - 1, len(closes)):
        window = closes[i - period + 1:i + 1]
        mean = mid[i] or 0.0
        sd = sqrt(sum((x - mean) ** 2 for x in window) / period)
        upper[i], lower[i] = mean + deviations * sd, mean - deviations * sd
    return mid, upper, lower


def _pattern_snapshot(candles: list[dict[str, Any]]) -> dict[str, Any]:
    c = candles[-1]
    o, h, l, close = (_num(c, k) for k in ("open", "high", "low", "close"))
    span = max(h - l, EPS)
    body = abs(close - o)
    upper = h - max(o, close)
    lower = min(o, close) - l
    body_ratio, upper_ratio, lower_ratio = body / span, upper / span, lower / span
    clv = ((close - l) - (h - close)) / span
    prev = candles[-2] if len(candles) > 1 else None
    prior = candles[-4:-1] if len(candles) >= 4 else candles[:-1]
    prior_down = len(prior) >= 2 and _num(prior[-1], "close") < _num(prior[0], "close")
    prior_up = len(prior) >= 2 and _num(prior[-1], "close") > _num(prior[0], "close")
    patterns = []

    def add(name, bias, description, confirmation=None):
        patterns.append({"name": name, "bias": bias, "status": "DETECTED", "description": description,
                         "confirmation": confirmation or "Pola terbentuk pada candle yang sudah close; konteks tren tetap perlu diperiksa."})

    if body_ratio <= 0.10:
        add("Doji", "NEUTRAL", "Open dan close sangat berdekatan dibanding rentang candle. Menunjukkan keseimbangan sementara, bukan otomatis reversal.")
    if lower >= 2.0 * max(body, span * 0.03) and upper <= max(body * 0.8, span * 0.12) and body_ratio <= 0.42:
        add("Hammer" if prior_down else "Hanging Man", "POTENTIAL_BULLISH" if prior_down else "CONTEXT_DEPENDENT",
            "Ekor bawah panjang menunjukkan harga rendah ditolak. Hammer memerlukan konteks penurunan; bentuk yang sama setelah kenaikan disebut Hanging Man.",
            "Konfirmasi bullish: candle berikutnya ditutup di atas high pola.")
    if upper >= 2.0 * max(body, span * 0.03) and lower <= max(body * 0.8, span * 0.12) and body_ratio <= 0.42:
        add("Inverted Hammer" if prior_down else "Shooting Star", "POTENTIAL_BULLISH" if prior_down else "POTENTIAL_BEARISH",
            "Ekor atas panjang menunjukkan harga tinggi ditolak. Makna bergantung pada tren sebelum pola.",
            "Konfirmasi: candle berikutnya bergerak searah bias dan menembus ekstrem pola.")
    if body_ratio >= 0.88 and upper_ratio <= 0.06 and lower_ratio <= 0.06:
        add("Marubozu", "BULLISH" if close > o else "BEARISH", "Body mendominasi rentang candle dengan ekor sangat kecil.")
    if body_ratio <= 0.30 and upper_ratio >= 0.20 and lower_ratio >= 0.20:
        add("Spinning Top", "NEUTRAL", "Body relatif kecil dengan dua ekor; menunjukkan tarik-menarik dan ketidakpastian.")

    if prev:
        po, pc = _num(prev, "open"), _num(prev, "close")
        if pc < po and close > o and o <= pc and close >= po:
            add("Bullish Engulfing", "POTENTIAL_BULLISH", "Body bullish saat ini menelan body bearish sebelumnya.", "Konfirmasi lebih kuat jika muncul setelah downtrend dan harga berikutnya bertahan di atas high pola.")
        if pc > po and close < o and o >= pc and close <= po:
            add("Bearish Engulfing", "POTENTIAL_BEARISH", "Body bearish saat ini menelan body bullish sebelumnya.", "Konfirmasi lebih kuat jika muncul setelah uptrend dan harga berikutnya bertahan di bawah low pola.")
        ph, pl = _num(prev, "high"), _num(prev, "low")
        if h <= ph and l >= pl:
            add("Inside Bar", "NEUTRAL", "Rentang candle berada di dalam high-low candle sebelumnya; pasar sedang mengompresi rentang.")
        if h > ph and l < pl:
            add("Outside Bar", "CONTEXT_DEPENDENT", "Rentang candle melampaui high dan low candle sebelumnya; volatilitas meningkat.")
        if abs(l - pl) / max(abs(l), abs(pl), EPS) <= 0.0015:
            add("Tweezer Bottom", "POTENTIAL_BULLISH", "Dua candle memiliki area low yang berdekatan.")
        if abs(h - ph) / max(abs(h), abs(ph), EPS) <= 0.0015:
            add("Tweezer Top", "POTENTIAL_BEARISH", "Dua candle memiliki area high yang berdekatan.")

    if len(candles) >= 3:
        a, b = candles[-3], candles[-2]
        ao, ac = _num(a, "open"), _num(a, "close")
        bo, bc = _num(b, "open"), _num(b, "close")
        mid_a = (ao + ac) / 2.0
        if ac < ao and abs(bc - bo) < abs(ac - ao) * 0.55 and close > o and close > mid_a:
            add("Morning Star", "POTENTIAL_BULLISH", "Tiga candle: bearish panjang, candle tengah kecil, lalu bullish yang pulih melewati tengah body pertama.")
        if ac > ao and abs(bc - bo) < abs(ac - ao) * 0.55 and close < o and close < mid_a:
            add("Evening Star", "POTENTIAL_BEARISH", "Tiga candle: bullish panjang, candle tengah kecil, lalu bearish yang turun melewati tengah body pertama.")
        if all(_num(x, "close") > _num(x, "open") for x in candles[-3:]) and all(_num(candles[i], "close") > _num(candles[i - 1], "close") for i in (-2, -1)):
            add("Three White Soldiers", "BULLISH", "Tiga candle bullish berurutan dengan close yang meningkat.")
        if all(_num(x, "close") < _num(x, "open") for x in candles[-3:]) and all(_num(candles[i], "close") < _num(candles[i - 1], "close") for i in (-2, -1)):
            add("Three Black Crows", "BEARISH", "Tiga candle bearish berurutan dengan close yang menurun.")

    return {
        "candle": {"date": c.get("date"), "open": o, "high": h, "low": l, "close": close,
                   "body": body, "range": h - l, "bodyRatio": body_ratio,
                   "upperWick": upper, "upperWickRatio": upper_ratio,
                   "lowerWick": lower, "lowerWickRatio": lower_ratio, "clv": clv,
                   "direction": "BULLISH" if close > o else ("BEARISH" if close < o else "DOJI")},
        "patterns": patterns,
        "patternStateNote": "DETECTED berarti bentuk pola lengkap pada candle terakhir yang sudah close. Konfirmasi reversal memerlukan candle sesudahnya."
    }


def analyze_candles(candles: list[dict[str, Any]]) -> dict[str, Any]:
    """Return Review-only technical indicators, pattern findings and chart data."""
    if len(candles) < 60:
        raise ValueError("Candle Intelligence membutuhkan minimal 60 candle close.")
    rows = candles[-179:]
    opens = [_num(x, "open") for x in rows]
    highs = [_num(x, "high") for x in rows]
    lows = [_num(x, "low") for x in rows]
    closes = [_num(x, "close") for x in rows]
    volumes = [_num(x, "volume") for x in rows]
    dates = [x.get("date") for x in rows]

    tenkan = _rolling_mid(highs, lows, 9)
    kijun = _rolling_mid(highs, lows, 26)
    span_a = [((tenkan[i] + kijun[i]) / 2.0) if tenkan[i] is not None and kijun[i] is not None else None for i in range(len(rows))]
    span_b = _rolling_mid(highs, lows, 52)
    atr = _atr(highs, lows, closes, 14)
    rsi = _rsi(closes, 14)
    mfi = _mfi(highs, lows, closes, volumes, 14)
    _, plus_di, minus_di, adx = _adx(highs, lows, closes, 14)
    cmf = _cmf(highs, lows, closes, volumes, 20)
    obv = [0.0] * len(rows)
    for i in range(1, len(rows)):
        obv[i] = obv[i - 1] + (volumes[i] if closes[i] > closes[i - 1] else (-volumes[i] if closes[i] < closes[i - 1] else 0.0))
    macd_fast, macd_slow = _ema(closes, 12), _ema(closes, 26)
    macd_line = [(macd_fast[i] - macd_slow[i]) if macd_fast[i] is not None and macd_slow[i] is not None else None for i in range(len(rows))]
    macd_values = [float(x) for x in macd_line if x is not None]
    compact_signal = _ema(macd_values, 9)
    signal: list[float | None] = [None] * len(rows)
    valid_macd_indices = [j for j, value in enumerate(macd_line) if value is not None]
    for compact_i, original_i in enumerate(valid_macd_indices):
        signal[original_i] = compact_signal[compact_i]
    bb_mid, bb_upper, bb_lower = _bollinger(closes, 20, 2.0)
    williams: list[float | None] = [None] * len(rows)
    stochastic_k: list[float | None] = [None] * len(rows)
    cci20: list[float | None] = [None] * len(rows)
    donchian_high: list[float | None] = [None] * len(rows)
    donchian_low: list[float | None] = [None] * len(rows)
    typical = [(highs[j] + lows[j] + closes[j]) / 3.0 for j in range(len(rows))]
    adl = [0.0] * len(rows)
    for j in range(len(rows)):
        if j:
            clv_j = ((2 * closes[j] - highs[j] - lows[j]) / (highs[j] - lows[j])) if highs[j] > lows[j] else 0.0
            adl[j] = adl[j - 1] + clv_j * volumes[j]
        if j >= 13:
            hh, ll = max(highs[j - 13:j + 1]), min(lows[j - 13:j + 1])
            williams[j] = -100.0 * (hh - closes[j]) / (hh - ll) if hh > ll else 0.0
            stochastic_k[j] = 100.0 * (closes[j] - ll) / (hh - ll) if hh > ll else 50.0
        if j >= 19:
            window = typical[j - 19:j + 1]
            mean = sum(window) / 20.0
            mean_dev = sum(abs(x - mean) for x in window) / 20.0
            cci20[j] = (typical[j] - mean) / (0.015 * mean_dev) if mean_dev > EPS else 0.0
            donchian_high[j] = max(highs[j - 19:j + 1])
            donchian_low[j] = min(lows[j - 19:j + 1])
    stochastic_d = _sma([float(x or 0.0) for x in stochastic_k], 3)

    i = len(rows) - 1
    cloud_idx = i - 26  # cloud currently visible was calculated 26 periods earlier
    cloud_top = max(span_a[cloud_idx], span_b[cloud_idx]) if cloud_idx >= 0 and span_a[cloud_idx] is not None and span_b[cloud_idx] is not None else None
    cloud_bottom = min(span_a[cloud_idx], span_b[cloud_idx]) if cloud_idx >= 0 and span_a[cloud_idx] is not None and span_b[cloud_idx] is not None else None
    if cloud_top is None:
        cloud_position = "UNAVAILABLE"
    elif closes[i] > cloud_top:
        cloud_position = "ABOVE_CLOUD"
    elif closes[i] < cloud_bottom:
        cloud_position = "BELOW_CLOUD"
    else:
        cloud_position = "INSIDE_CLOUD"
    def last(values):
        return values[-1] if values else None
    def clean(v):
        return round(float(v), 10) if v is not None and isfinite(float(v)) else None

    indicators = {
        "ichimoku": {"tenkan": clean(last(tenkan)), "kijun": clean(last(kijun)),
                     "senkouA": clean(last(span_a)), "senkouB": clean(last(span_b)),
                     "cloudPosition": cloud_position, "chikouValue": clean(closes[i]),
                     "chikouReferenceClose26": clean(closes[i - 26]) if i >= 26 else None,
                     "tenkanKijun": "BULLISH" if last(tenkan) is not None and last(kijun) is not None and last(tenkan) > last(kijun) else ("BEARISH" if last(tenkan) is not None and last(kijun) is not None and last(tenkan) < last(kijun) else "NEUTRAL"),
                     "note": "Senkou spans are computed from current available values; chart displacement of 26 periods is a display convention, not future data."},
        "atr14": {"value": clean(last(atr)), "percentOfClose": clean((last(atr) / closes[i] * 100.0) if last(atr) is not None and closes[i] else None)},
        "mfi14": clean(last(mfi)),
        "adx14": {"value": clean(last(adx)), "plusDI": clean(last(plus_di)), "minusDI": clean(last(minus_di))},
        "obv": clean(last(obv)),
        "cmf20": clean(last(cmf)),
        "rsi14": clean(last(rsi)),
        "macd": {"line": clean(last(macd_line)), "signal": clean(last(signal)),
                 "histogram": clean((last(macd_line) - last(signal)) if last(macd_line) is not None and last(signal) is not None else None)},
        "bollinger20": {"middle": clean(last(bb_mid)), "upper": clean(last(bb_upper)), "lower": clean(last(bb_lower))},
        "williamsR14": clean(last(williams)),
        "stochastic14": {"k": clean(last(stochastic_k)), "d": clean(last(stochastic_d))},
        "cci20": clean(last(cci20)),
        "donchian20": {"upper": clean(last(donchian_high)), "lower": clean(last(donchian_low))},
        "adl": clean(last(adl)),
        "roc10Percent": clean(((closes[i] / closes[i - 10] - 1.0) * 100.0) if i >= 10 and closes[i - 10] else None),
        "ema20": clean(last(_ema(closes, 20))), "ema50": clean(last(_ema(closes, 50))),
    }
    return {
        "ok": True, "timeframe": "1d", "calculation": "closed_candles_only",
        "latestCandle": _pattern_snapshot(rows),
        "indicators": indicators,
        "chart": [{"date": dates[j], "open": opens[j], "high": highs[j], "low": lows[j], "close": closes[j],
                   "volume": volumes[j], "tenkan": tenkan[j], "kijun": kijun[j],
                   "senkouA": span_a[j], "senkouB": span_b[j], "bbUpper": bb_upper[j], "bbMiddle": bb_mid[j], "bbLower": bb_lower[j],
                   "atr14": atr[j]} for j in range(max(0, len(rows) - 90), len(rows))],
        "dataQuality": {"closedCandlesUsed": len(rows), "minimumRequired": 60}
    }
