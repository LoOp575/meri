"""Diagnostik ketahanan pertumbuhan volume terhadap satu hari lonjakan.

Murni komputasi, tanpa I/O. HANYA informasional: modul ini tidak dipakai oleh
skor, filter, atau verdict. Tujuannya memberi tahu pembaca ketika
`gOrganic` (volume window 30 hari vs 30 hari sebelumnya) positif hanya karena
satu atau dua hari ekstrem, bukan permintaan yang tumbuh bertahap.

Cara kerja:
  cap     = CAP_MULT x median(volume seluruh dua window)
  robust  = pertumbuhan jumlah volume setelah tiap hari dipotong di `cap`
  topShare = hari terbesar / total volume window sekarang
  spikeDriven = pertumbuhan asli > 0 TETAPI pertumbuhan robust <= 0
"""
from __future__ import annotations

from statistics import median
from typing import Any, Sequence

CAP_MULT = 3.0
EPS = 1e-9


def _growth(now: float, before: float) -> float:
    if before <= EPS:
        return 0.0
    return (now - before) / before


def robust_growth(cur: Sequence[float], prev: Sequence[float], cap_mult: float = CAP_MULT) -> float:
    """Pertumbuhan jumlah volume cur vs prev dengan tiap hari dipotong di cap_mult x median gabungan."""
    pool = [float(v) for v in cur] + [float(v) for v in prev]
    if not pool:
        return 0.0
    cap = cap_mult * median(pool)
    if cap <= EPS:
        return 0.0
    return _growth(sum(min(float(v), cap) for v in cur), sum(min(float(v), cap) for v in prev))


def top_day_share(cur: Sequence[float]) -> float:
    total = sum(float(v) for v in cur)
    if total <= EPS:
        return 0.0
    return max(float(v) for v in cur) / total


def spike_diagnostics(cur: Sequence[float], prev: Sequence[float]) -> dict[str, Any]:
    """Ringkasan diagnostik untuk dua window volume basis (satuan token)."""
    g = _growth(sum(float(v) for v in cur), sum(float(v) for v in prev))
    g_robust = robust_growth(cur, prev)
    share = top_day_share(cur)
    return {
        "gOrganic": g,
        "gOrganicRobust": g_robust,
        "topDayShare30": share,
        "capMultiple": CAP_MULT,
        "spikeDriven": bool(g > 0.0 and g_robust <= 0.0),
        "note": (
            "Informasional. Tidak mengubah skor atau verdict. spikeDriven = pertumbuhan organik "
            "positif hanya karena hari ekstrem (di atas 3x median) — setelah dipotong jadi nol/negatif."
        ),
    }