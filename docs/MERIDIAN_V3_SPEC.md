# MERIDIAN v3 — Spesifikasi Rumus Scanner & Analisis Koin

**Status:** PROPOSAL / LAB — belum produksi. Dibangun 100% di atas modul yang ada
(`Screner.py` v2, `cyt_engine/screening.py` v1, `volume_robust.py`, `fokker_planck.py`,
`live_pressure.py`, `neuron.py`, `wieght_lab.py`) **tanpa mengubah satu baris pun**
dari modul produksi. Semua angka `p_acc` tetap PROVISIONAL sampai lulus gerbang
`wieght_lab.py` (Brier ≤ 0.25, AUC ≥ 0.60, precision gates).

**Diuji live:** 2027-01-02, Binance Spot top-36 + 8 illiquid (rumus venue-agnostic;
saat dipromosikan, ganti universe ke USDT perpetuals dan verifikasi ulang ambang
likuiditas/CAP di venue futures).

---

## 1. Prinsip

Repo meri sudah punya tiga keunggulan yang jarang dimiliki repo riset crypto:
(1) kejujuran data (tidak ada substitusi data palsu), (2) pemisahan rumus murni
dari I/O, (3) gerbang kalibrasi sebelum produksi. v3 tidak mengganti disiplin itu —
v3 hanya meracik bahan yang **sudah ada** menjadi satu sistem yang menjawab tiga
pertanyaan meja trading:

| Pertanyaan | Dijawab oleh | Horizon |
|---|---|---|
| **APA** yang layak dimiliki? | Lapis 1 — Scanner v3 | harian |
| **SEBERAPA** risikonya? | Lapis 2 — sumbu RISK (Fokker–Planck) | 7 hari |
| **KAPAN** masuk? | Lapis 2 — sumbu TIMING (live pressure) + SWMP browser | intraday |

```
┌─────────────────────── LAPIS 1 · SCANNER v3 (harian) ───────────────────────┐
│  universe → FIX A (robust demand) → v2 core (7 fix) → FIX B/C → verdict+RANK │
└──────────────────────────────────┬───────────────────────────────────────────┘
                                   │  LONG / WATCH / NEUTRAL / NO_SIGNAL / AVOID
┌─────────────────── LAPIS 2 · ANALISIS KOIN v3 (per koin) ───────────────────┐
│  QUALITY (verdict v3) ─┐                                                    │
│  RISK (FP → riskScore, sizeHint) ├→ MATRIKS KEPUTUSAN → aksi               │
│  TIMING (live pressure) ┘        │                                          │
│  NEURON overlay (adaptif, provisional)                                      │
│  SWMP browser engine = GERBANG EKSEKUSI TERAKHIR (zStress + hysteresis)     │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Lapis 1 — Scanner v3

Basis: `compute_features_v2` (7 fix resmi repo). Tiga tambahan:

### FIX A — Robust Demand (promosi `volume_robust` dari diagnostik → input)

**Masalah:** `gOrganic` (pertumbuhan volume 30h vs 30h) bisa positif hanya karena
1–2 hari lonjakan ekstrem (wash trading / spike berita / pump). `volume_robust.py`
sudah mendeteksi ini tapi hanya *informasional* — v3 mempromosikannya jadi input.

**Rumus (transformasi data, bukan perubahan rumus v2):**

```
pool = volume 60 candle terakhir (window cur + prev)
cap  = 3 × median(pool)                      # CAP_MULT volume_robust
untuk tiap candle di 60 terakhir dengan volume > cap:
    f = cap / volume
    volume *= f · quoteVolume *= f · takerBuyBase *= f · takerBuyQuote *= f · trades *= f
```

- Semua field flow hari itu diskalakan faktor sama → **rasio intrahari utuh**
  (c_cash, grr-day-count tidak berubah); hanya *bobot* hari ekstrem dipangkas.
- Setiap agregat window otomatis menjadi jumlah ter-median-cap — semantik identik
  `volume_robust.robust_growth()`.
- Semua skor demand (S_DR, Q_DR, p_acc, filter billing/low-quality) dihitung v2
  **di atas data ter-cap**.

### FIX A×S_FILE — keputusan desain penting

**Instability (S_FILE, p_bad, red-flag) tetap dihitung di data MENTAH.**

Alasan: ledakan volume adalah *event abnormal* — kalau volume 30 hari meledak 10×,
itu justru bukti manipulasi/kejadian ekstrem yang **wajib tetap di-red-flag**,
meskipun skor demand-nya sudah jujur dipangkas. (Pelajaran dari uji live: tanpa
aturan ini, DIA +1135% volume lolos jadi WATCH; dengan aturan ini → AVOID.)

Konsekuensi yang diterima: volume-shock yang *sah* (berita besar genuine) juga
tetap menaikkan S_FILE. Ini konservatif — aman untuk sisi risiko.

### FIX B — Lantai Likuiditas

```
avgQuote30 = mean(quoteVolume 30 candle tertutup terakhir, data mentah)
jika verdict == LONG dan avgQuote30 < MIN_AVG_QUOTE_30D:
    LONG → WATCH  (alasan: liquidity floor)
```

Default Spot: **US$10 juta/hari**. Di bawah ambang ini, spread/impact dan wash
trading mendominasi sinyal mikrostruktur — sinyal "demand quality" tidak lagi
bisa dipercaya. (Nilai futures ditentukan terpisah saat rollout.)

### FIX C — Regime Gate

```
regime = sat(return 30h BTC)    # dimasukkan ke fitur regime v2 (bobot 0.30, z-scored)
```

Menghubungkan hook yang sudah disediakan v2 (fix #7) dengan data nyata.
risk-on: regime > +0.15 · netral: −0.15..+0.15 · risk-off: < −0.15.

### RANK — urutan hasil scan

```
rank = (S_DR/100) × p_acc × (1 − 0.40 × S_FILE/100)   ∈ [0, 1]
       kualitas    keyakinan    penalti instability (dari data mentah)
```

Monoton di semua komponen yang penting; interpretable; tidak dipakai untuk
verdict — hanya urutan.

### Urutan veto (tidak berubah dari v1/v2)

```
red-flag (data mentah atau capped) → AVOID
low-quality growth                  → AVOID
billing distortion                  → NO_SIGNAL
liquidity floor (khusus LONG)       → WATCH
kriteria LONG (S_DR≥55, p_acc≥0.60, 0<g_org≤0.90, price>VWAP20) → LONG
kriteria WATCH (S_DR≥38, p_acc≥0.50)                          → WATCH
else                                                          → NEUTRAL
```

---

## 3. Lapis 2 — Analisis Koin v3

### Sumbu RISK (distribusi Fokker–Planck, horizon 7 hari)

```
riskScore = 100 × clamp( 0.60 × min(pTailCrash/0.20, 1) + 0.40 × S_FILE_raw/100 , 0, 1)

sizeHint:  riskScore < 25 → FULL (1.0×)    25–44 → HALF (0.5×)
           45–64 → QUARTER (0.25×)         ≥ 65 → ZERO (0.0×)
```

`pTailCrash` dari `analyze_candles_fp` (solver Chang–Cooper, kappa adaptif
variance-ratio, drift-uncertainty blending — sudah audited repo). **Heuristik,
belum terkalibrasi** — angka absolut jangan dipakai sendirian.

### Sumbu TIMING (candle hari ini, `live_pressure`)

`pressure` 0–100 (45% impluse harga + 40% taker-buy share + 15% volume pace),
`trendState` (7h), `reversalState`, `volumePace`.

### Matriks keputusan (QUALITY × TIMING)

| Verdict harian \ Tekanan intraday | pressure ≥ 65 & hari hijau | 45–64 | < 45 |
|---|---|---|---|
| **LONG** | **ENTRY WINDOW OPEN** | STAND BY | **WAIT — jangan kejar** |
| **WATCH** | EARLY — monitor konfirmasi (jika reversal state) | MONITOR | MONITOR |
| **NEUTRAL / NO_SIGNAL** | NO TRADE | NO TRADE | NO TRADE |
| **AVOID** | NO TRADE | NO TRADE | NO TRADE |

Filosofinya: verdict harian menyatakan *kualitas*, tekanan intraday menyatakan
*momen*. LONG tidak berarti "beli sekarang" — beli saat tekanan searah.

### Overlay NEURON (provisional)

`build_dendrites(screen=v3, fp=fp, fp_live_dir)` → `Neuron.predict()` → verdict
adaptif. **Cold start = bobot PROVISIONAL.** Saat uji live, neuron cold-start
menyebut DIA "LONG" sementara aturan bilang AVOID — contoh sempurna mengapa
neuron **tidak boleh** memutuskan sendirian sebelum belajar (update RMSProp per
outcome) dan lulus `wieght_lab`. Dalam arsitektur ini neuron hanya *overlay
informasi*, bukan pengambil keputusan.

### GERBANG SWMP (kontrak integrasi — sudah ada di browser)

Eksekusi nyata hanya jika SWMP Market Stress Engine (Bybit WS, 100 ms) searah:
`zStress > +3.2σ` + persistence ≥ 70% untuk long (kebalikannya untuk short),
dan **tunda entry** jika anomaly `zComm > 2.5σ`. Hysteresis (hold ±1.5σ, cooldown
3 dtk) mencegah chatter. Dengan ini rantai lengkap:

```
Scanner (APA, harian) → FP Risk (BERAPA, ukuran) → Timing (KAPAN, hari ini)
→ SWMP (MOMEN, 100 ms) → eksekusi
```

---

## 4. Hasil uji live — 2027-01-02 (Binance Spot, 44 simbol)

Regime BTC-30h = **−0.16 (risk-off)**. Hasil: **0 LONG · 6 WATCH · 38 lainnya**.

Temuan kunci:

1. **FIX A terbukti memangkas sinyal palsu.** BANANA +934% → robust +26%.
   RWUSD: gOrganic mentah +16% → robust **−19%** (growth murni spike-driven,
   verdict WATCH→NEUTRAL). U: 47→0. MANTRA: −8% → +34% (spike di window *prev*
   mengecilkan basis — cap bekerja dua arah, benar).
2. **Red-flag mentah menahan nama pump.** DIA (+1135% volume) → AVOID dengan
   S_FILE 54 dari data mentah, meski demand-capped-nya masih +130% — persis
   perilaku yang diinginkan (demand jujur TAPI event manipulasi tetap diexcluded).
3. **Major semua AVOID** (BTC FILE 69, ETH 62, SOL 68) — konsisten dengan regime
   risk-off & 3+ hari abnormal dalam 30h. Jawaban jujur, bukan bug.
4. **ENA** = kasus marginal: v1 LONG → v3 WATCH (p_acc 0.58 < 0.60 setelah 2 hari
   ekstrem dipotong). Risk axis: pTailCrash 24% → sizeHint ZERO. Timing bearish
   (pressure 32). MONITOR — sistem memaksa sabar.
5. **Neuron cold-start vs aturan** (DIA: neuron LONG vs aturan AVOID) — bukti
   live kenapa neuron harus tetap di belakang gerbang belajar.

Artefak uji (`scan_results_v3.json`, `analyze_{DIA,ENA,BTC}.json`) adalah snapshot
2027-01-02 dan sengaja tidak di-commit ke repo.

---

## 5. Tata kelola & rencana rollout

| Fase | Isi | Gerbang naik fase |
|---|---|---|
| 0 (sekarang) | v3 sebagai modul lab + dokumen ini | — |
| 1 | `weight_lab` dijalankan pada data 3 tahun (point-in-time, `history_engine`) untuk bobot p_acc v2 | Brier ≤ 0.25, AUC ≥ 0.60 |
| 2 | Neuron online per koin (update per outcome harian); kalibrasi SWMP 24h + baseline random-entry | neuron konsisten mengalahkan cold-start pada data holdout |
| 3 | Pasang v3 di route terisolasi (`/api/scan-v3/*`), A/B vs v1 produksi | review + kesepakatan manual (pemilik repo) |

Urutan yang TIDAK berubah: v1 produksi tetap jalan sampai fase 3 selesai.

## 6. Keterbatasan & kejujuran

- `p_acc` v2 dan `riskScore` **belum terkalibrasi** — dipakai untuk urutan/ukuran
  relatif, bukan probabilitas absolut, sampai fase 1 lulus.
- FIX B (lantai likuiditas) menurunkan LONG→WATCH, bukan mengeksklusi — nama
  illiquid tetap bisa dianalisis manual via SWMP.
- Demo memakai Spot; universe produksi (USD-M perpetuals) punya karakter volume
  berbeda (leverage) — angka ambang likuiditas dan konstanta CAP harus
  diverifikasi ulang di venue futures.
- `S_FILE` mentah bisa "double count" hari yang sama dengan volume-shock DAN
  price-shock — perilaku ini diwarisi dari v1/v2, tidak diubah v3.
- Regime dipakai 2× (fitur sigmoid v2 + konteks alasan) — masih aman karena bobot
  regime kecil (0.30), tapi jangan menambah pemakaian regime lain sebelum kalibrasi.

## 7. Cara pakai

```bash
# dari root repo meri (self-test deterministik, tanpa jaringan)
python3 Backend/meridian_v3.py selftest

# scan universe (Spot; ganti ke futures di produksi)
python3 Backend/meridian_v3.py scan --top 36 --extra-illiquid 8 --out scan.json

# analisis 3-sumbu satu koin
python3 Backend/meridian_v3.py analyze BTCUSDT --out btc.json
```

Dependensi: hanya modul repo + `httpx`. Tidak menulis, tidak memodifikasi, tidak
trading — sama seperti prinsip repo: tanpa kunci API, tanpa order, tanpa data demo.
