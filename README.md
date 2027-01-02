# meri

Meridian CYT Review & Research backend.

## Arsitektur

| Entrypoint / modul | Peran | Status |
|---|---|---|
| `Backend/cyt_app.py` + `Backend/cyt_routes.py` | **Aplikasi produksi** (Vercel): Review dashboard, scanner, live pressure | Aktif |
| `Backend/cyt_engine/` | Rumus CYT v1 (kanonik), pipeline data Binance USD-M Futures, history point-in-time | Aktif |
| `Backend/cyt_ui/index.html` | UI responsif (Chart.js) | Aktif |
| `Backend/Server.py` + `Backend/Screner.py` | Server eksperimen: screener v2 + neuron online/refit/weight-lab | Terisolasi (bukan entrypoint Vercel) |
| `Backend/fokker_planck.py` | Solver Itô Fokker–Planck 1D (Chang–Cooper) + analisis distribusi | Riset / modul mandiri |
| `Backend/Cryptorank.py`, `Backend/market_data.py` | Tokenomics & akses data pasar dengan fallback chain jujur | Modul pendukung |

Semua harga/volume berasal dari endpoint publik Binance — **tanpa kunci API, tanpa order/trading, tanpa data demo**.

### Suplai untuk SWMP (opsional: CoinGlass)
SWMP memakai **circulating supply** (bukan total supply) untuk market cap & turnover. Bila kolom suplai dikosongkan, aplikasi akan mengambil otomatis dari CoinGlass v4 jika environment variable `COINGLASS_API_KEY` diset (header `CG-API-KEY`, plan **Startup+**):
- `/api/coin/market-data-history?symbol=<BASE>` → circulating supply sekarang & 90 hari lalu
- `/api/coin/unlock-list` → `total_supply` sebagai informasi tambahan

Tanpa key / plan tidak mengizinkan / simbol tidak ada, SWMP **tidak menebak angka** dan menandai status `INSUFFICIENT`/`UNAVAILABLE` serta pesan jujur; input manual tetap tersedia.

## Rumus utama (CYT v1, `Backend/cyt_engine/screening.py`)

- `Q_DR` = `score100(g_pos · s_flow · max(1+q_ret,0) · (1+c_cash), 0.45)`, dengan `g_pos = pos_sat(g_org)`.
- `S_DR` = `score100(g_pos^0.4 · a_pos^0.2 · d_pos^0.2 · gap_pos^0.2, 0.12)` (eksponen dinormalisasi `0.5/0.25/0.25` bila history < 90 candle, karena akselerasi belum tersedia).
- `p_acc` = sigmoid heuristik dari `P_ACC_WEIGHTS` (**belum terkalibrasi**, bukan probabilitas forecast).
- `S_FILE` = `score100((n_events/10)(0.35+0.65·q_corr)(1+1.2·r_topic), 0.35)`; `p_bad` = sigmoid((`S_FILE`−52)/12 + 0.5·`r_topic`).
- Veto: `red_flag_exclude` → `AVOID`, `low_quality_growth` → `AVOID`, `billing_distortion` → `NO_SIGNAL`; lalu `LONG` / `WATCH` / `NEUTRAL`.

`Backend/Screner.py` berisi kandidat v2 (7 perbaikan, bobot sigmoid provisional). v2 **tidak** dipasang ke produksi sebelum lolos gerbang `wieght_lab.py` pada data nyata.

## Menjalankan

```bash
cd Backend
python3 -m flask --app cyt_app run --host 0.0.0.0 --port 3000
# atau server eksperimen:
python3 Server.py
```

Endpoint utama: `/api/cyt/ui`, `/api/cyt/health`, `/api/cyt/review?symbol=BTCUSDT`, `/api/cyt/scan?offset=0&batch_size=10`, `/api/cyt/live/BTCUSDT`, `/review/BTCUSDT`.

## Pengujian

```bash
python3 -m pytest -q                      # 25+ tes kontrak & rumus
python3 Backend/market_data.py            # self-test mandiri
python3 Backend/Cryptorank.py
python3 Backend/fokker_planck.py
python3 Backend/Screner.py
python3 Backend/neuron.py
python3 Backend/neuron_memory.py
python3 Backend/neuron_logistics.py
python3 Backend/wieght_lab.py
```
