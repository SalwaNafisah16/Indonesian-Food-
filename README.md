# Clustering Nutrisi Makanan dan Minuman Indonesia (Streamlit Multipage)

Aplikasi web interaktif berbasis **Streamlit Multipage** untuk mengelompokkan makanan dan minuman Indonesia berdasarkan kandungan gizi (`calories`, `proteins`, `fat`, `carbohydrate`) menggunakan tiga algoritma *clustering*:

1. **K-Means Clustering** (`pages/1_K-Means.py`)
2. **Hierarchical Agglomerative Clustering / HAC Ward Linkage** (`pages/2_HAC.py`)
3. **DBSCAN + Hyperparameter Optimization** (`pages/3_DBSCAN.py`)
4. **Ringkasan & Perbandingan Seluruh Metode** (`pages/4_Ringkasan_Perbandingan.py`)

## Struktur Proyek

```text
Indonesian-Food-Clustering/
├── .streamlit/
│   └── config.toml                   # Konfigurasi tema tampilan Streamlit
├── utils/
│   └── ui.py                         # Komponen UI, tema CSS, & loader data bersama
├── app.py                            # Beranda: profil dataset, statistik, visualisasi & navigasi
├── data/
│   └── nutrition.csv                 # Dataset nutrisi makanan & minuman Indonesia (1.346 data)
├── pages/
│   ├── 1_K-Means.py                  # Implementasi K-Means Clustering
│   ├── 2_HAC.py                      # Implementasi HAC (Ward Linkage) & Dendrogram Interaktif
│   ├── 3_DBSCAN.py                   # Implementasi DBSCAN, K-Distance & HPO (Manual/Grid/Random)
│   └── 4_Ringkasan_Perbandingan.py   # Ringkasan & perbandingan lintas ketiga metode
├── requirements.txt                  # Daftar dependensi Python (siap Streamlit Community Cloud)
├── .gitignore
└── README.md
```

## Cara Menjalankan Secara Lokal

1. **Clone repositori ini** dan masuk ke foldernya:
   ```bash
   git clone https://github.com/SalwaNafisah16/Indonesian-Food-.git
   cd Indonesian-Food-
   ```

2. **Buat dan aktifkan virtual environment** (disarankan):
   - Windows (PowerShell):
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - macOS / Linux:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Instal seluruh dependensi**:
   ```bash
   pip install -r requirements.txt
   ```
   > **Catatan instalasi `hdbscan` di Windows:** Jika `pip install hdbscan` gagal karena tidak adanya compiler C++ (*Microsoft C++ Build Tools*), Anda dapat:
   > - Menginstal **Visual Studio Build Tools (Desktop development with C++)**, atau
   > - Menggunakan Conda (`conda install -c conda-forge hdbscan`), atau
   > - Menginstal paket lainnya tanpa `hdbscan` — halaman DBSCAN tetap berjalan normal tanpa crash, sementara metrik **DBCV** otomatis aktif saat di-deploy di **Streamlit Community Cloud** (Linux).

4. **Jalankan aplikasi Streamlit**:
   ```bash
   streamlit run app.py
   ```

## Deploy ke Streamlit Community Cloud

1. Pastikan repositori sudah di-push ke GitHub pada branch `main`.
2. Buka [share.streamlit.io](https://share.streamlit.io/), klik **New app**.
3. Pilih repositori `SalwaNafisah16/Indonesian-Food-`, branch `main`, dan Main file path `app.py`.
4. Klik **Deploy!**.
