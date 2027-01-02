"""MERIDIAN v3 — Racikan rumus SCANNER + ANALISIS KOIN (crypto desk engine).

Arsitektur "meja trading" 2 lapis, dibangun di atas modul yang sudah ada di repo
meri (LoOp575/meri) TANPA mengubah satu baris pun dari modul produksi:

  LAPIS 1 — SCANNER v3 (harian, seluruh universe, menjawab "APA yang layak")
    basis   : Screner.compute_features_v2 (7 fix resmi repo, bobot provisional)
    FIX A   : ROBUST DEMAND — diagnostik volume_robust dipromosikan jadi input.
              Hari volume ekstrem dipotong di 3x median pool 60 hari (seluruh
              field flow diskalakan dengan faktor sama agar rasio harian utuh).
              gOrganic/gQuoteVol/partisipasi jadi tahan wash-trading & spike.
    FIX B   : LIQUIDITY FLOOR — avg quote volume 30h < ambang => LONG diturunkan
              ke WATCH (sinyal mikrostruktur di bawah ambang = noise dominan).
    FIX C   : REGIME GATE — sat(return 30h BTC) dialirkan ke fitur regime v2.
    RANK    : (S_DR/100) x p_acc x (1 - 0.40 x S_FILE/100)  dalam [0,1]
              = kualitas x keyakinan x stabilitas (untuk urutan hasil scan).

  LAPIS 2 — ANALISIS KOIN v3 (satu koin, menjawab "KAPAN masuk, BERAPA risiko")
    SUMBU QUALITY : verdict scanner v3 (harian).
    SUMBU RISK    : fokker_planck.analyze_candles_fp -> pTailCrash, pStable
                    + S_FILE -> riskScore 0-100 -> sizeHint FULL/HALF/QUARTER/ZERO.
    SUMBU TIMING  : live_pressure.build_live_pressure (candle hari ini)
                    -> decision matrix (verdict x tekanan intraday).
    OVERLAY       : neuron.predict (bobot PROVISIONAL, cold start) sebagai
                    lapis adaptif; SWMP browser stress-engine = gerbang
                    mikro-timing terakhir sebelum eksekusi (kontrak integrasi).

Penggunaan (dari root repo meri):
  python3 Backend/meridian_v3.py selftest
  python3 Backend/meridian_v3.py scan --top 36 --extra-illiquid 8
  python3 Backend/meridian_v3.py analyze BTCUSDT

Catatan venue: lab ini memakai Binance Spot API (skema kline identik, rumus
venue-agnostic). Saat dipromosikan, ganti SPOT_BASE ke fapi dan universe ke
USDT perpetuals, lalu verifikasi ulang ambang likuiditas & CAP_MULT.

Semua angka p_acc TETAP provisional sampai lulus gerbang wieght_lab
(Brier <= 0.25, AUC >= 0.60) — disiplin yang sudah ditanamkan repo ini.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from statistics import median
from typing import Any

# ---------------------------------------------------------------------------
# Import modul repo (tanpa memodifikasinya)
# ---------------------------------------------------------------------------
# File ini hidup di Backend/ → sebagai skrip, modul saudara otomatis tersedia.
# Saat diimpor sebagai Backend.meridian_v3 (pytest dari root repo), Backend/
# ditambahkan di AKHIR sys.path agar tidak menimpa modul lain. MERI_ROOT tetap
# didukung untuk menjalankan salinan file ini dari luar repo.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
_REPO = os.environ.get("MERI_ROOT", "")
if _REPO:
    sys.path.insert(0, os.path.join(_REPO, "Backend"))

try:
    import Screner as screener_v2                                   # v2 core (7 fix)
    from cyt_engine.screening import compute_features as compute_v1  # v1 produksi
    from cyt_engine import volume_robust                            # diagnostik -> input
    import fokker_planck                                            # sumbu risiko
    from cyt_engine.live_pressure import build_live_pressure         # sumbu timing
    from neuron import Neuron, build_dendrites                      # overlay adaptif
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        f"Modul repo meri tidak ditemukan ({exc}). Jalankan dari root repo "
        "(python3 Backend/meridian_v3.py ...) atau set MERI_ROOT=/path/ke/meri."
    )

MODEL_VERSION = "meridian-v3.0"
EPS = 1e-9

# --- Konstanta v3 (dokumentasi lengkap di MERIDIAN_V3_SPEC.md) --------------
CAP_MULT = 3.0            # sama dengan volume_robust.CAP_MULT (satu sumber kebenaran)
MIN_AVG_QUOTE_30D = 10e6  # lantai likuiditas Spot (USD/hari); futures beda ambang
RANK_INSTABILITY_W = 0.40 # bobot penalti instability di RANK
RISK_TAIL_NORM = 0.20     # pTailCrash >= 20% dianggap risiko maksimal
RISK_W_TAIL, RISK_W_FILE = 0.60, 0.40
ENTRY_PRESSURE, STANDBY_PRESSURE = 65.0, 45.0
SPOT_BASE = "https://api.binance.com"
STABLE_BASES = {
    "USDC", "FDUSD", "TUSD", "BUSD", "DAI", "USDP", "AEUR", "EURI", "EUR",
    "USDS", "SUSD", "XUSD", "USD1", "PYUSD",
}


def sat(x: float) -> float:
    return x / (1.0 + abs(x))


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


# ---------------------------------------------------------------------------
# FIX A — transformasi data robust (promosi volume_robust jadi input)
# ---------------------------------------------------------------------------

def cap_flow_outliers(candles: list[dict[str, Any]], cap_mult: float = CAP_MULT) -> tuple[list[dict], dict]:
    """Potong hari volume ekstrem di cap_mult x median(pool 60 hari terakhir).

    Semua field flow hari itu (volume, quoteVolume, takerBuy*, trades)
    diskalakan dengan faktor sama sehingga rasio intrahari (c_cash, dsb.)
    tidak berubah — hanya BOBOT hari ekstrem yang dipangkas.
    Cap diterapkan HANYA pada 60 candle terakhir (window cur+prev) —
    persis semantik volume_robust.robust_growth(); window prior dibiarkan.
    Setiap agregat window (jumlah 30 hari) otomatis menjadi jumlah
    ter-median-cap.
    """
    rows = [dict(c) for c in candles]
    pool = [float(c["volume"]) for c in rows[-60:]]
    if not pool:
        return rows, {"capMultiple": cap_mult, "capValue": None, "cappedDays": 0}
    cap = cap_mult * median(pool)
    capped = 0
    if cap > EPS:
        for c in rows[-60:]:
            v = float(c["volume"])
            if v > cap:
                f = cap / v
                capped += 1
                for k in ("volume", "quoteVolume", "takerBuyBase", "takerBuyQuote", "trades"):
                    c[k] = float(c[k]) * f
    return rows, {"capMultiple": cap_mult, "capValue": cap, "cappedDays": capped}


def spike_check(candles: list[dict[str, Any]]) -> dict[str, Any]:
    """Diagnostik volume_robust pada window cur/prev (30+30)."""
    cur = [c["volume"] for c in candles[-30:]]
    prev = [c["volume"] for c in candles[-60:-30]] if len(candles) >= 60 else []
    return volume_robust.spike_diagnostics(cur, prev)


# ---------------------------------------------------------------------------
# RANK — urutan hasil scan (kualitas x keyakinan x stabilitas)
# ---------------------------------------------------------------------------

def rank_score(scores: dict[str, Any]) -> float:
    s_dr = clamp(float(scores.get("signal") or 0.0) / 100.0, 0.0, 1.0)
    p_acc = clamp(float(scores.get("pAcceleration") or 0.0), 0.0, 1.0)
    s_file = clamp(float(scores.get("instability") or 0.0) / 100.0, 0.0, 1.0)
    return clamp(s_dr * p_acc * (1.0 - RANK_INSTABILITY_W * s_file), 0.0, 1.0)


# ---------------------------------------------------------------------------
# LAPIS 1 — SCANNER v3
# ---------------------------------------------------------------------------

def scan_v3(
    candles: list[dict[str, Any]],
    regime: float | None = None,
    liquidity_floor: float = MIN_AVG_QUOTE_30D,
    cap_mult: float = CAP_MULT,
) -> dict[str, Any]:
    """v2 core + FIX A (robust demand) + FIX B (liquidity floor) + FIX C (regime)."""
    n = len(candles)
    if n < 61:
        return {"ok": False, "model": MODEL_VERSION, "verdict": "INSUFFICIENT_DATA",
                "reason": f"Butuh minimal 61 candle harian, dapat {n}."}

    # FIX A: DEMAND dihitung di data ter-cap (jujur thd wash/spike),
    #        INSTABILITY dihitung di data MENTAH — ledakan volume adalah
    #        event abnormal yang tetap wajib di-red-flag walau demand
    #        sudah dipangkas (manipulasi volume = risikonya sendiri).
    capped, cap_info = cap_flow_outliers(candles, cap_mult)
    robust = screener_v2.compute_features_v2(capped, regime=regime)
    if not robust.get("ok"):
        return {"ok": False, "model": MODEL_VERSION, "verdict": "INSUFFICIENT_DATA",
                "reason": robust.get("reason", "v2 core menolak data.")}
    raw = screener_v2.compute_features_v2([dict(c) for c in candles], regime=regime)
    if not raw.get("ok"):
        raw = robust  # fallback: tidak seharusnya terjadi (input sama)

    # FIX B: lantai likuiditas dihitung dari data MENTAH (likuiditas fakta pasar).
    avg_q30 = sum(float(c["quoteVolume"]) for c in candles[-30:]) / 30.0
    liquidity_hit = avg_q30 < liquidity_floor

    spikes = spike_check(candles)
    verdict = robust["verdict"]
    reasons = list(robust.get("reasons", []))
    filters = dict(robust.get("filters", {}))

    # Instability & red-flag dari data MENTAH (event-honest).
    s_file_raw = float(raw.get("scores", {}).get("instability") or 0.0)
    p_bad_raw = float(raw.get("scores", {}).get("pAdverse") or 0.0)
    red_flag_raw = bool(raw.get("filters", {}).get("redFlagExcluded"))
    red_flag_capped = bool(filters.get("redFlagExcluded"))

    if cap_info["cappedDays"] > 0:
        reasons.insert(0, f"FIX A robust demand: {cap_info['cappedDays']} hari volume ekstrem "
                          f"dipotong di {cap_info['capMultiple']:.0f}x median pool 60h.")
    if spikes.get("spikeDriven"):
        reasons.insert(0, "PERINGATAN: pertumbuhan organik murni didorong hari ekstrem "
                          "(gOrganicRobust <= 0 setelah dipotong 3x median) — demand rapuh.")
    if red_flag_raw and not red_flag_capped:
        verdict = "AVOID"
        reasons.insert(0, f"RED FLAG dari data mentah: S_FILE {s_file_raw:.0f}/100 · "
                          "ledakan volume/abnormal-move tetap dieksklusi meski demand sudah di-cap.")
    if verdict == "LONG" and liquidity_hit:
        verdict = "WATCH"
        reasons.append(f"FIX B liquidity floor: avg quote volume 30h ${avg_q30/1e6:.1f}juta "
                       f"< ${liquidity_floor/1e6:.0f}juta -> LONG diturunkan ke WATCH.")
    if regime is not None:
        reasons.append(f"FIX C regime BTC-30h: {regime:+.2f} "
                       f"({'risk-on' if regime > 0.15 else 'risk-off' if regime < -0.15 else 'netral'}).")

    filters["liquidityFloor"] = liquidity_hit
    filters["spikeDriven"] = bool(spikes.get("spikeDriven"))
    filters["redFlagFromRawData"] = red_flag_raw and not red_flag_capped
    # Skor hybrid: demand dari data capped, instability dari data mentah.
    scores = dict(robust.get("scores", {}))
    scores["instability"] = round(s_file_raw, 1)
    scores["pAdverse"] = round(p_bad_raw, 4)
    return {
        "ok": True, "model": MODEL_VERSION, "approx": robust.get("approx", False),
        "verdict": verdict, "price": robust.get("price"),
        "avgQuote30d": avg_q30, "regime": regime,
        "cap": cap_info, "spike": spikes,
        "scores": scores, "features": robust.get("features", {}),
        "risk": raw.get("risk", {}), "filters": filters,
        "reasons": reasons, "exitTriggers": robust.get("exitTriggers", []),
        "rank": round(rank_score(scores), 4),
        "delta": {  # dampak FIX A terhadap skor demand
            "signalRaw": raw.get("scores", {}).get("signal"),
            "signalRobust": robust.get("scores", {}).get("signal"),
            "verdictRaw": raw.get("verdict"),
        },
    }


# ---------------------------------------------------------------------------
# LAPIS 2 — ANALISIS KOIN v3 (3 sumbu)
# ---------------------------------------------------------------------------

def risk_axis(fp: dict[str, Any], s_file_100: float) -> dict[str, Any]:
    """Sumbu RISK: distribusi Fokker-Planck + instability -> riskScore & sizeHint.

    Heuristik (belum terkalibrasi — angka absolut jangan dipakai sendirian):
      riskScore = 100 x (0.60 x min(pTailCrash/0.20, 1) + 0.40 x S_FILE/100)
    """
    m = (fp or {}).get("metrics", {}) if (fp or {}).get("ok") else {}
    p_tail = float(m.get("pTailCrash") or 0.0)
    p_stable = float(m.get("pStable") or 0.0)
    s_file = clamp(float(s_file_100 or 0.0) / 100.0, 0.0, 1.0)
    comp_tail = min(p_tail / RISK_TAIL_NORM, 1.0)
    risk = 100.0 * clamp(RISK_W_TAIL * comp_tail + RISK_W_FILE * s_file, 0.0, 1.0)
    if risk < 25.0:
        size, mult = "FULL", 1.0
    elif risk < 45.0:
        size, mult = "HALF", 0.5
    elif risk < 65.0:
        size, mult = "QUARTER", 0.25
    else:
        size, mult = "ZERO", 0.0
    return {
        "ok": bool(m), "riskScore": round(risk, 1),
        "pTailCrash": round(p_tail, 4), "pStable": round(p_stable, 4),
        "instabilityInput": round(s_file * 100, 1),
        "sizeHint": size, "sizeMultiplier": mult,
        "note": "Heuristik belum terkalibrasi; ukuran posisi maksimum relatif.",
    }


def timing_axis(live: dict[str, Any]) -> dict[str, Any]:
    """Ringkasan sumbu TIMING dari live_pressure (candle hari ini)."""
    return {
        "pressure": live.get("livePressure"),
        "trendState": live.get("trendState"),
        "reversalState": live.get("reversalState"),
        "priceChangeFromOpen": live.get("priceChangeFromOpen"),
        "buyPressureRatio": live.get("buyPressureRatio"),
        "volumePace": live.get("volumePace"),
        "dataMode": live.get("dataMode"),
    }


def decision_matrix(verdict: str, live: dict[str, Any]) -> dict[str, str]:
    """Matriks keputusan meja: verdict harian x tekanan intraday -> aksi.

    Ini pengganti "kapan beli": verdict harian menyatakan KUALITAS,
    tekanan intraday menyatakan MOMEN. SWMP browser-engine tetap gerbang
    terakhir (zStress + hysteresis) sebelum eksekusi.
    """
    p = float(live.get("livePressure") or 0.0)
    up = (live.get("priceChangeFromOpen") or 0.0) > 0
    rs = live.get("reversalState") or ""
    if verdict == "LONG":
        if p >= ENTRY_PRESSURE and up:
            return {"action": "ENTRY WINDOW OPEN", "tone": "green",
                    "note": "Kualitas harian + tekanan intraday searah; eksekusi tinggal menunggu konfirmasi SWMP (zStress)."}
        if p >= STANDBY_PRESSURE:
            return {"action": "STAND BY", "tone": "yellow",
                    "note": "Tekanan sedang terbentuk; pasang alert, jangan kejar."}
        return {"action": "WAIT — JANGAN KEJAR", "tone": "red",
                "note": "Harian bullish tapi tape intraday melawan; tunggu tekanan >= 45-65."}
    if verdict == "WATCH":
        if rs in ("REVERSAL_DEVELOPING", "EARLY_BULLISH_PRESSURE"):
            return {"action": "EARLY — MONITOR KONFIRMASI", "tone": "cyan",
                    "note": f"Reversal state: {rs}; tunggu verdict naik ke LONG."}
        return {"action": "MONITOR", "tone": "cyan",
                "note": "Watchlist; belum ada momen."}
    if verdict == "NO_SIGNAL":
        return {"action": "NO TRADE", "tone": "red", "note": "Distorsi volume; tidak ada sinyal organik."}
    if verdict == "AVOID":
        return {"action": "NO TRADE — AVOID", "tone": "red", "note": "Red-flag / low-quality growth."}
    return {"action": "SKIP", "tone": "red", "note": "Data tidak cukup."}


def analyze_v3(
    symbol: str,
    closed_candles: list[dict[str, Any]],
    raw_klines_with_forming: list[list[Any]],
    last_price: float,
    regime: float | None = None,
    horizon_days: float = 7.0,
) -> dict[str, Any]:
    """Analisis satu koin penuh: QUALITY x RISK x TIMING + neuron overlay."""
    scan = scan_v3(closed_candles, regime=regime)
    fp = fokker_planck.analyze_candles_fp(closed_candles, horizon_days=horizon_days)
    try:
        live = build_live_pressure(symbol, raw_klines_with_forming, last_price)
    except ValueError as exc:
        live = {"ok": False, "reason": str(exc)}

    risk = risk_axis(fp, (scan.get("scores") or {}).get("instability", 0.0))
    timing = timing_axis(live)
    action = decision_matrix(scan.get("verdict", "SKIP"), live)

    dendrites = build_dendrites(
        screen=scan.get("robust") or scan,
        fp=fp,
        fp_live_dir=sat(float(live.get("priceChangeFromOpen") or 0.0) * 10.0),
    )
    neuron_pred = Neuron().predict(dendrites)

    return {
        "ok": bool(scan.get("ok")), "model": MODEL_VERSION, "symbol": symbol.upper(),
        "quality": scan,
        "risk": risk,
        "fp": {"ok": fp.get("ok"), "metrics": fp.get("metrics"),
               "regime": fp.get("regime"), "params": fp.get("params")},
        "timing": timing,
        "decision": action,
        "neuronOverlay": neuron_pred,
        "swmpGate": {
            "contract": "Gerbang eksekusi terakhir di browser: eksekusi hanya jika SWMP state searah "
                        "(zStress > +3.2 sigma utk long / < -3.2 utk short, persistence >= 70%); "
                        "anomaly zComm > 2.5 sigma -> tunda entry.",
        },
    }


# ---------------------------------------------------------------------------
# Data — Binance Spot (fapi diblokir dari sandbox; rumus venue-agnostic)
# ---------------------------------------------------------------------------

def _get(path: str, params: dict[str, Any] | None = None) -> Any:
    import httpx
    r = httpx.get(SPOT_BASE + path, params=params, timeout=15.0,
                  headers={"accept": "application/json", "user-agent": "meri-v3-lab/1.0"})
    r.raise_for_status()
    return r.json()


def parse_klines(raw: list[list[Any]], now_ms: int | None = None) -> tuple[list[dict], list[list]]:
    """-> (candle tertutup, baris kline dgn flag isClosed utk live_pressure)."""
    now = now_ms or int(time.time() * 1000)
    closed, rows = [], []
    for k in raw:
        if not isinstance(k, list) or len(k) < 11:
            continue
        is_closed = int(k[6]) < now
        row = list(k)
        while len(row) < 12:
            row.append(False)
        row[11] = is_closed  # live_pressure membaca flag ini (baris Spot tidak punya)
        rows.append(row)
        if is_closed:
            closed.append({
                "date": int(k[0]),
                "open": float(k[1]), "high": float(k[2]),
                "low": float(k[3]), "close": float(k[4]),
                "volume": float(k[5]), "quoteVolume": float(k[7]),
                "trades": float(k[8]), "takerBuyBase": float(k[9]),
                "takerBuyQuote": float(k[10]),
            })
    return closed, rows


def spot_universe(top_n: int, extra_illiquid: int) -> list[dict[str, Any]]:
    """Top-N by 24h quote volume + sampel likuiditas rendah (uji FIX B)."""
    tickers = _get("/api/v3/ticker/24hr")
    rows = []
    for t in tickers:
        s = t.get("symbol", "")
        if not s.endswith("USDT"):
            continue
        base = s[:-4]
        if not base or base in STABLE_BASES:
            continue
        rows.append({"symbol": s, "base": base,
                     "quoteVolume24h": float(t.get("quoteVolume") or 0.0),
                     "lastPrice": float(t.get("lastPrice") or 0.0)})
    rows.sort(key=lambda x: x["quoteVolume24h"], reverse=True)
    picked = rows[:top_n]
    if extra_illiquid and len(rows) > 260:
        picked += rows[200:260: max(1, 60 // extra_illiquid)][:extra_illiquid]
    return picked


def btc_regime() -> float:
    raw = _get("/api/v3/klines", {"symbol": "BTCUSDT", "interval": "1d", "limit": 40})
    closed, _ = parse_klines(raw)
    if len(closed) < 31:
        return 0.0
    ret = closed[-1]["close"] / closed[-31]["close"] - 1.0
    return sat(ret)


# ---------------------------------------------------------------------------
# Self-test (deterministik, tanpa jaringan)
# ---------------------------------------------------------------------------

def _mk(closes, vols, trades=None, taker=None):
    out = []
    for i, (c, v) in enumerate(zip(closes, vols)):
        o = closes[i - 1] if i else c
        tb = v * (taker[i] if taker else 0.55)
        out.append({"date": f"d{i:03d}", "open": o, "high": max(o, c) * 1.001,
                    "low": min(o, c) * 0.999, "close": c, "volume": v,
                    "quoteVolume": v * c, "trades": trades[i] if trades else int(v * 0.5) + 1,
                    "takerBuyBase": tb, "takerBuyQuote": tb * c})
    return out


def _self_test() -> None:
    # --- FIX A: hari ekstrem dipangkas, skor menyusut -----------------------
    cl = [100.0 + i * 0.04 for i in range(95)]
    vl = [1000.0] * 94 + [40000.0]  # 1 hari wash/spike 40x di window terakhir
    raw = screener_v2.compute_features_v2(_mk(cl, vl))
    v3 = scan_v3(_mk(cl, vl), regime=0.0)
    assert v3["cap"]["cappedDays"] == 1
    assert v3["delta"]["signalRobust"] < raw["scores"]["signal"], "FIX A tidak memangkas skor"
    assert v3["spike"]["gOrganicRobust"] < v3["spike"]["gOrganic"], "robust growth harus lebih kecil"
    # Hari ekstrem di luar 60h terakhir tidak boleh ter-cap (pool hanya 60h)
    vl2 = [40000.0] + [1000.0] * 94
    v3b = scan_v3(_mk(cl, vl2), regime=0.0)
    assert v3b["cap"]["cappedDays"] == 0, "cap harus hanya dari pool 60h terakhir"

    # --- Instability tetap dari data MENTAH: ledakan volume cluster -> AVOID
    vl_c = [1000.0] * 90 + [20000.0] * 5  # 5 hari 20x berkelompok di window akhir
    v3c = scan_v3(_mk(cl, vl_c), regime=0.0)
    assert v3c["verdict"] == "AVOID", f"red flag data mentah harus AVOID, dapat {v3c['verdict']}"
    assert v3c["scores"]["instability"] >= 55, "S_FILE hybrid harus memakai nilai mentah"
    # Skor demand tetap dari data capped (transparansi delta tersedia)
    assert v3c["delta"]["signalRobust"] is not None

    # --- FIX B: lantai likuiditas menurunkan LONG -> WATCH -------------------
    cl_a = [100.0 + i * 0.04 for i in range(120)]
    vl_a = [1000.0] * 90 + [1500.0] * 30  # pola LONG dari self-test v2 (kasus A)
    base = scan_v3(_mk(cl_a, vl_a), regime=0.0, liquidity_floor=1.0)
    assert base["verdict"] == "LONG", f"baseline harus LONG, dapat {base['verdict']}"
    # quote volume ~ 100*1500 = 150k/hari << floor 10 juta
    floored = scan_v3(_mk(cl_a, vl_a), regime=0.0, liquidity_floor=10e6)
    assert floored["verdict"] == "WATCH" and floored["filters"]["liquidityFloor"], "FIX B gagal"

    # --- RANK: batas & monotonic --------------------------------------------
    hi = rank_score({"signal": 80, "pAcceleration": 0.8, "instability": 10})
    lo = rank_score({"signal": 40, "pAcceleration": 0.5, "instability": 60})
    assert 0.0 <= lo < hi <= 1.0, "RANK tidak monoton/terikat"

    # --- RISK: batas & ukuran posisi ----------------------------------------
    r0 = risk_axis({"ok": True, "metrics": {"pTailCrash": 0.0, "pStable": 0.99}}, 0.0)
    r1 = risk_axis({"ok": True, "metrics": {"pTailCrash": 0.30, "pStable": 0.30}}, 100.0)
    assert r0["riskScore"] < 25 and r0["sizeHint"] == "FULL"
    assert r1["riskScore"] >= 65 and r1["sizeHint"] == "ZERO"

    # --- Matriks keputusan ----------------------------------------------------
    up = {"livePressure": 70, "priceChangeFromOpen": 0.02, "reversalState": "BULLISH_PRESSURE"}
    dn = {"livePressure": 30, "priceChangeFromOpen": -0.02, "reversalState": "BEARISH_PRESSURE"}
    assert decision_matrix("LONG", up)["action"] == "ENTRY WINDOW OPEN"
    assert decision_matrix("LONG", dn)["action"].startswith("WAIT")
    assert decision_matrix("WATCH", {"livePressure": 60, "priceChangeFromOpen": 0.01,
                                     "reversalState": "REVERSAL_DEVELOPING"})["action"].startswith("EARLY")
    assert decision_matrix("AVOID", up)["action"].startswith("NO TRADE")

    # --- Integrasi penuh (tanpa jaringan) ------------------------------------
    comp = analyze_v3("TESTUSDT", _mk(cl_a, vl_a), [], 150.0, regime=0.5)
    assert comp["ok"] and comp["decision"]["tone"] in ("green", "yellow", "red", "cyan")
    assert comp["neuronOverlay"]["ok"]

    print("SELF-TEST OK — meridian v3 (FIX A/B/C, RANK, RISK, TIMING, MATRIX, integrasi)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _fmt_pct(x, plus=True):
    if x is None:
        return "  n/a "
    return f"{x:+.0%}" if plus else f"{x:.0%}"


def cmd_scan(top: int, extra_illiquid: int, floor: float) -> dict[str, Any]:
    regime = btc_regime()
    uni = spot_universe(top, extra_illiquid)
    print(f"Universe Spot USDT: {len(uni)} simbol (top {top} + {extra_illiquid} illiquid) · "
          f"regime BTC-30h = {regime:+.2f} · floor likuiditas ${floor/1e6:.0f}jt/hari\n")

    results = []
    for u in uni:
        sym = u["symbol"]
        try:
            raw = _get("/api/v3/klines", {"symbol": sym, "interval": "1d", "limit": 100})
            closed, rows = parse_klines(raw)
        except Exception as exc:
            results.append({"symbol": sym, "ok": False, "error": str(exc)[:80]})
            continue
        try:
            v1 = compute_v1([dict(c) for c in closed])
            v3 = scan_v3(closed, regime=regime, liquidity_floor=floor)
        except Exception as exc:
            results.append({"symbol": sym, "ok": False, "error": f"compute: {exc}"[:80]})
            continue
        results.append({
            "symbol": sym, "ok": True, "price": v3.get("price"),
            "avgQuote30d": v3.get("avgQuote30d"),
            "verdictV1": v1.get("verdict"), "verdictV3": v3.get("verdict"),
            "scoresV3": v3.get("scores", {}),
            "signalV1": (v1.get("scores") or {}).get("signal"),
            "delta": v3.get("delta"), "rank": v3.get("rank"),
            "cap": v3.get("cap"), "spike": v3.get("spike"),
            "filters": v3.get("filters"), "reasons": v3.get("reasons", [])[:6],
        })
        time.sleep(0.12)

    ok = [r for r in results if r.get("ok")]
    order = {"LONG": 0, "WATCH": 1, "NO_SIGNAL": 2, "NEUTRAL": 3, "AVOID": 4, "INSUFFICIENT_DATA": 5}
    ok.sort(key=lambda r: (order.get(r["verdictV3"], 9), -(r["rank"] or 0)))

    hdr = (f"{'SYM':<13}{'V1':>10}{'V3':>10}{'Sv1':>6}{'Sv3':>6}{'pAcc':>6}{'FILE':>6}"
           f"{'gOrg raw->rob':>16}{'RANK':>7}")
    print(hdr); print("-" * len(hdr))
    for r in ok:
        s = r["scoresV3"]; sp = r.get("spike") or {}
        graw, grob = sp.get("gOrganic"), sp.get("gOrganicRobust")
        print(f"{r['symbol']:<13}{(r['verdictV1'] or '?'):>10}{(r['verdictV3'] or '?'):>10}"
              f"{(r.get('signalV1') or 0):>6.0f}{(s.get('signal') or 0):>6.0f}"
              f"{(s.get('pAcceleration') or 0):>6.2f}{(s.get('instability') or 0):>6.0f}"
              f"{(_fmt_pct(graw) + '->' + _fmt_pct(grob)):>16}{(r['rank'] or 0):>7.3f}")
    n_long = sum(1 for r in ok if r["verdictV3"] == "LONG")
    n_watch = sum(1 for r in ok if r["verdictV3"] == "WATCH")
    flips = sum(1 for r in ok if r["verdictV1"] != r["verdictV3"])
    print(f"\nRingkas: {n_long} LONG · {n_watch} WATCH · {len(ok)-n_long-n_watch} lainnya · "
          f"{flips} verdict berubah vs v1 (FIX A/B/C bekerja)")
    return {"model": MODEL_VERSION, "asOf": int(time.time() * 1000), "regimeBtc30d": regime,
            "liquidityFloorUsd": floor, "results": results}


def cmd_analyze(symbol: str, horizon: float, floor: float) -> dict[str, Any]:
    sym = symbol.strip().upper()
    regime = btc_regime()
    raw = _get("/api/v3/klines", {"symbol": sym, "interval": "1d", "limit": 100})
    closed, rows = parse_klines(raw)
    ticker = _get("/api/v3/ticker/price", {"symbol": sym})
    last = float(ticker["price"])
    comp = analyze_v3(sym, closed, rows[-35:], last, regime=regime, horizon_days=horizon)

    q, rsk, tim, dec, neu = comp["quality"], comp["risk"], comp["timing"], comp["decision"], comp["neuronOverlay"]
    print(f"\n=== {sym} · MERIDIAN v3 · regime BTC-30h {regime:+.2f} ===")
    print(f"[QUALITY ] verdict: {q['verdict']}  ·  S_DR {q['scores']['signal']:.0f}/100  "
          f"·  Q_DR {q['scores']['demandQuality']:.0f}  ·  p_acc {q['scores']['pAcceleration']:.2f} (provisional)")
    print(f"           gOrganic {q['spike']['gOrganic']:+.1%} -> robust {q['spike']['gOrganicRobust']:+.1%}  "
          f"·  S_FILE {q['scores']['instability']:.0f}  ·  rank {q['rank']:.3f}")
    for reason in q["reasons"][:5]:
        print(f"           - {reason}")
    print(f"[RISK    ] riskScore {rsk['riskScore']}/100  ·  pTailCrash(7h) {rsk['pTailCrash']:.1%}  "
          f"·  pStable {rsk['pStable']:.1%}  ·  sizeHint {rsk['sizeHint']} ({rsk['sizeMultiplier']}x)")
    print(f"[TIMING  ] pressure {tim['pressure']:.0f}/100  ·  trend {tim['trendState']}  "
          f"·  {tim['reversalState']}  ·  buyRatio {tim['buyPressureRatio']:.2f}  ·  pace {tim['volumePace']:.2f}x")
    print(f"[DECISION] {dec['action']}   ({dec['note']})")
    print(f"[NEURON  ] overlay provisional: {neu['verdict']} (y={neu['y']:+.2f}, conf {neu['confidence']:.2f}) — "
          f"belum belajar (cold start); mulai adaptif setelah update() per outcome.")
    print(f"[SWMP    ] {comp['swmpGate']['contract']}")
    return comp


def main() -> None:
    ap = argparse.ArgumentParser(description="Meridian v3 lab")
    ap.add_argument("command", choices=["selftest", "scan", "analyze"])
    ap.add_argument("symbol", nargs="?", default="BTCUSDT")
    ap.add_argument("--top", type=int, default=36)
    ap.add_argument("--extra-illiquid", type=int, default=8)
    ap.add_argument("--floor", type=float, default=MIN_AVG_QUOTE_30D)
    ap.add_argument("--horizon", type=float, default=7.0)
    ap.add_argument("--out", default=None, help="simpan hasil JSON ke path ini")
    args = ap.parse_args()

    if args.command == "selftest":
        _self_test()
    elif args.command == "scan":
        payload = cmd_scan(args.top, args.extra_illiquid, args.floor)
        if args.out:
            with open(args.out, "w") as fh:
                json.dump(payload, fh, indent=1, default=str)
            print(f"Hasil lengkap: {args.out}")
    elif args.command == "analyze":
        payload = cmd_analyze(args.symbol, args.horizon, args.floor)
        if args.out:
            with open(args.out, "w") as fh:
                json.dump(payload, fh, indent=1, default=str)
            print(f"Hasil lengkap: {args.out}")


if __name__ == "__main__":
    main()
