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

### Binance API untuk SWMP

SWMP mengambil data pasar dari Binance Spot dan USD-M Futures. Konfigurasikan environment variables berikut di Vercel:

- `BINANCE_API_KEY`: API Key Binance.
- `BINANCE_API_SECRET`: API Secret Binance (disimpan untuk kebutuhan signature endpoint privat di masa depan).

Untuk endpoint market-data yang dipakai saat ini, Binance mengizinkan akses publik. SWMP tetap mengirim `X-MBX-APIKEY` jika key tersedia. Secret tidak pernah dikirim ke Binance; fungsi HMAC-SHA256 tersedia untuk endpoint signed jika kelak diperlukan. Beri API key izin **Read Only** saja. Jangan aktifkan Spot Trading atau Futures Trading.

Sumber data SWMP:
- **Spot:** exchangeInfo, hourly klines, 24h ticker, taker buy/sell, order book depth.
- **USD-M Futures:** exchangeInfo, 1D historical klines, 1H flow klines, 24h ticker, taker buy/sell, open interest history, funding rate, order book depth.
- **Circulating supply / total supply:** tidak disediakan oleh Binance market-data API. Nilainya ditandai `UNAVAILABLE`; supply menjadi bobot tambahan bila tersedia, bukan syarat mutlak untuk Maximum Pump.

Tidak ada API secret, API key, atau kredensial yang boleh ditulis ke source code atau commit repository.

## SWMP Maximum Pump Capacity

Maximum Pump adalah estimasi kapasitas kenaikan harga yang didukung tekanan transaksi Spot pada koin yang dianalisis, bukan target trading. Model menggabungkan:
- Net taker buy Spot 24 jam terakhir dari candle tertutup.
- Kalibrasi respons harga khusus koin: persentil ke-75 dari rasio positive daily log-return terhadap Spot taker imbalance selama histori 30 hari.
- Ask-side Spot order-book depth sampai rentang 5% sebagai pengali hambatan likuiditas.
- Circulating supply sebagai pembobot dinamis bila tersedia: net buy base relatif terhadap supply dan turnover base relatif terhadap supply. Supply yang hilang/tidak valid membuat multiplier supply netral (1), bukan mematikan estimasi.
- Futures net taker imbalance masuk sebagai multiplier tekanan derivatif yang terpisah; ia tidak pernah dihitung sebagai akumulasi token Spot. OI dan funding tetap ditampilkan sebagai konteks risiko, bukan arah tunggal karena keduanya sendiri tidak menentukan long/short flow.

Jika histori respons positif belum mencapai 8 sampel, Spot flow tidak tersedia, atau Spot ask depth tidak tersedia, model mengembalikan status data/kualifikasi yang sesuai, bukan angka buatan. Tidak ada hard cap persentase. Hasil adalah estimasi riset berdasarkan snapshot saat ini, bukan jaminan harga.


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
