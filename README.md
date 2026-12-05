# Olist Analytics — Segmentasi Pelanggan & Dashboard Business Intelligence

Proyek analitik e-commerce *end-to-end* berbasis metodologi **CRISP-DM** pada dataset **Olist Brazilian E-Commerce**, menggabungkan:
1. **Pemodelan Clustering Manual (Pure Python)** — implementasi **K-Means++**, **DBSCAN (Grid Spatial Hashing)**, dan **Gaussian Mixture Model (EM Diagonal)** tanpa library ML/NumPy pada proses *training* dan *testing/inference*.
2. **Data Warehouse (Star Schema SQLite) & OLAP** — 2 tabel fakta (`fact_orders`, `fact_order_items`) dan 5 tabel dimensi (`dim_date`, `dim_customer`, `dim_product`, `dim_seller`, `dim_payment`).
3. **Dashboard Interaktif Streamlit** — mendukung 3 peran pengguna (*Role-Based Access Control*): **Eksekutif**, **Manajer Pemasaran**, dan **Admin & Data Scientist**.

---

## Struktur Proyek Inti

```text
Project/
├── app/                                       # Aplikasi Dashboard Streamlit
│   ├── app.py                                 # Entry point utama dashboard
│   ├── config/roles.py                        # Definisi 3 peran RBAC & hak akses
│   ├── components/                            # Data loader, tema Light Mode, komponen UI
│   └── views/                                 # Halaman Executive, OLAP, Segmentation, Admin & ETL
├── data/                                      # Dataset mentah Olist, artefak final model, & SQLite DW
│   ├── olist_*.csv                            # 8 file CSV mentah Olist (input)
│   ├── olist_customer_segments.csv            # Output segmentasi final (93.349 pelanggan)
│   ├── champion_model_artifact.json           # Artefak Champion Model untuk inferensi dashboard
│   ├── model_benchmark_results.json           # Hasil evaluasi eksperimen model (Tahap A & C)
│   └── warehouse/olist_dw.db                  # Data Warehouse SQLite (Star Schema)
├── notebook/
│   └── olist_customer_segmentation_crisp_dm.ipynb  # Notebook utama CRISP-DM (Bab 1 - 6)
├── src/
│   ├── etl/                                   # Pipeline Extract -> Transform -> Load ke SQLite
│   ├── models/                                # Algoritma manual (scratch_clustering.py) & inferensi (segment_predictor.py)
│   └── olap/                                  # Query OLAP, verifikasi DW, & workflow strategi/batch
└── requirements.txt                           # Daftar dependensi Python
```

---

## Prasyarat

1. **Python 3.10+** (disarankan menggunakan *virtual environment* seperti `venv` atau `conda`).
2. **Dataset mentah Olist** (8 file CSV wajib) sudah berada di dalam folder `data/`:
   - `olist_customers_dataset.csv`
   - `olist_orders_dataset.csv`
   - `olist_order_items_dataset.csv`
   - `olist_order_payments_dataset.csv`
   - `olist_order_reviews_dataset.csv`
   - `olist_products_dataset.csv`
   - `olist_sellers_dataset.csv`
   - `product_category_name_translation.csv`

---

## Langkah Menjalankan Proyek

### 1. Siapkan Environment & Instalasi Dependensi

Buka terminal pada root direktori proyek, lalu buat *virtual environment* (opsional tetapi disarankan) dan pasang paket dari `requirements.txt`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(Jika menggunakan Conda, aktifkan environment Anda terlebih dahulu lalu jalankan `pip install -r requirements.txt`.)*

---

### 2. Jalankan Notebook CRISP-DM (Menghasilkan Artefak Model & Segmentasi)

> **Catatan:** Jika file `data/olist_customer_segments.csv`, `data/champion_model_artifact.json`, dan `data/model_benchmark_results.json` sudah tersedia di folder `data/`, Anda dapat **langsung melompat ke Langkah 3**.

Jika ingin menjalankan ulang seluruh tahapan CRISP-DM dari data mentah:
1. Buka `notebook/olist_customer_segmentation_crisp_dm.ipynb` melalui VS Code atau Jupyter (`jupyter notebook`).
2. Jalankan seluruh sel secara berurutan (**Run All**).
3. Di akhir eksekusi (Bagian `6. Deployment`), notebook akan mengekspor 3 artefak final ke folder `data/`:
   - `data/olist_customer_segments.csv`
   - `data/champion_model_artifact.json`
   - `data/model_benchmark_results.json`

---

### 3. Bangun Data Warehouse SQLite (Pipeline ETL) & Verifikasi

Jalankan pipeline ETL dari root proyek untuk membangun Star Schema di `data/warehouse/olist_dw.db`:

```powershell
python -m src.etl.run_etl
```

Verifikasi integritas *foreign key*, rekonsiliasi data, KPI eksekutif, dan 5 operasi OLAP:

```powershell
python -m src.olap.verify_dw
```

Pastikan muncul status `[ETL SUCCESS]` dan `[OK] PRAGMA foreign_key_check: 0 pelanggaran`.

---

### 4. Jalankan Dashboard Streamlit

Jalankan perintah berikut dari root direktori proyek:

```powershell
streamlit run app/app.py
```

Dashboard akan terbuka otomatis di browser pada alamat lokal (default `http://localhost:8501`).

---

## Panduan Singkat Fitur & Peran di Dashboard

Gunakan pemilih peran di kanan atas dashboard untuk berpindah antar 3 tampilan peran:

1. **Eksekutif (`Pengambil Keputusan`)**
   - Memantau 5 KPI utama, tren bulanan (pendapatan, pesanan, kepuasan vs keterlambatan), kontribusi 5 segmen pelanggan, serta performa wilayah teratas.
   - Meninjau, menyesuaikan diskon/syarat minimum belanja, dan menyetujui usulan strategi pemasaran.
2. **Manajer Pemasaran (`Strategi & Kampanye`)**
   - Melihat profil bisnis 5 segmen pelanggan, mengajukan & mengeksekusi kampanye pemasaran, serta mengunduh daftar target pelanggan (CSV).
   - Menjelajahi **Pasar & Penjualan (OLAP)**: produk unggulan per segmen (*Slice*), perbandingan lintas dimensi (*Dice*), peta omzet bulanan (*Pivot*), dan penelusuran keterlambatan (*Drill-Down*).
   - Melakukan prediksi segmen untuk satu pelanggan baru (**Cek Pelanggan Baru**) menggunakan Champion Model manual.
3. **Admin & Data Scientist (`Data, ETL & Pemodelan ML`)**
   - Melihat evaluasi komparatif model manual (`ScratchKMeans`, `ScratchDBSCAN`, `ScratchGMM`) langsung dari `data/model_benchmark_results.json` dan *Snake Plot* centroid aktif.
   - Mengunggah CSV pelanggan baru untuk **Batch Scoring** (hasil otomatis tersimpan di SQLite dan tampil di halaman Manajer Pemasaran).
   - Memantau kapasitas Star Schema, riwayat audit ETL, dan menjalankan ulang pipeline ETL langsung dari antarmuka dashboard.
