import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from utils.ui import (
    FEATURES,
    FEATURE_LABELS,
    PALETTE,
    configure_plot_style,
    inject_custom_css,
    load_dataset,
    render_footer,
    render_hero,
    render_note,
)

st.set_page_config(
    page_title="Beranda — Pengelompokan Nutrisi Makanan Indonesia",
    page_icon="🍽️",
    layout="wide",
)

configure_plot_style()
inject_custom_css()

df = load_dataset()

render_hero(
    title="🍽️ Pengelompokan Nutrisi Makanan & Minuman Indonesia",
    subtitle=(
        "Aplikasi ini mengelompokkan 1.346 makanan dan minuman Indonesia berdasarkan kemiripan "
        "kandungan gizinya (Kalori, Protein, Lemak, dan Karbohidrat per 100 gram) menggunakan tiga metode "
        "pengelompokan otomatis: K-Means, HAC, dan DBSCAN."
    ),
    badges=[
        "1.346 Makanan & Minuman",
        "4 Kandungan Gizi Utama",
        "3 Metode + 1 Halaman Ringkasan",
    ],
)

# 4 Kartu Angka Utama (lega, tidak berdesakan)
total_rows = len(df)
total_missing = int(df[FEATURES].isna().sum().sum())
avg_cal = df["calories"].mean()
avg_pro = df["proteins"].mean()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Makanan", f"{total_rows:,}", help="Jumlah data makanan dan minuman Indonesia dalam dataset.")
c2.metric("Rata-rata Kalori", f"{avg_cal:.0f} kkal", help="Rata-rata kalori per 100 gram dari seluruh makanan.")
c3.metric("Rata-rata Protein", f"{avg_pro:.1f} g", help="Rata-rata protein per 100 gram dari seluruh makanan.")
c4.metric("Data Kosong", f"{total_missing}", help="Jumlah nilai gizi yang kosong (missing value).")

render_note(
    "<strong>Cara menggunakan aplikasi ini:</strong> Pilih salah satu menu di bawah ini (atau lewat daftar halaman di sebelah kiri). "
    "Jika ingin langsung melihat <strong>kesimpulan dari semua metode sekaligus</strong>, buka halaman "
    "<strong>4. Ringkasan & Perbandingan</strong>."
)

# Navigasi 4 Halaman (2x2 rapi)
st.subheader("Pilih Halaman")
r1c1, r1c2 = st.columns(2)
r2c1, r2c2 = st.columns(2)

with r1c1:
    st.markdown(
        """
        <div class="clean-card">
            <h4>1. Metode K-Means</h4>
            <p>Membagi seluruh makanan ke dalam beberapa kelompok besar yang rapi berdasarkan kemiripan gizi.
            Anda bisa mengatur jumlah kelompok sendiri dan mencoba fitur <strong>prediksi kelompok</strong>
            dengan memasukkan angka kalori, protein, lemak, dan karbohidrat.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/1_K-Means.py", label="Buka K-Means →", width="stretch")

with r1c2:
    st.markdown(
        """
        <div class="clean-card">
            <h4>2. Metode HAC (Hierarki / Pohon)</h4>
            <p>Mengelompokkan makanan secara bertahap seperti pohon keluarga (<em>dendrogram</em>).
            Anda bisa menggeser jumlah kelompok (2–9) untuk melihat bagaimana cabang makanan dipotong
            dan makanan apa saja yang berada di tiap kelompok.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/2_HAC.py", label="Buka HAC →", width="stretch")

with r2c1:
    st.markdown(
        """
        <div class="clean-card">
            <h4>3. Metode DBSCAN (Berbasis Kepadatan)</h4>
            <p>Menemukan kelompok makanan yang padat secara otomatis sekaligus mendeteksi
            <strong>makanan unik / pencilan (Noise)</strong> yang gizinya sangat berbeda dari kebanyakan makanan lain.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/3_DBSCAN.py", label="Buka DBSCAN →", width="stretch")

with r2c2:
    st.markdown(
        """
        <div class="clean-card">
            <h4>4. Ringkasan &amp; Perbandingan Semua Metode</h4>
            <p>Cocok untuk melihat <strong>gambaran besar</strong>: perbandingan ketiga metode secara berdampingan,
            kesimpulan utama, serta fitur <strong>cari 1 makanan</strong> untuk melihat masuk ke kelompok mana di ketiga metode.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/4_Ringkasan_Perbandingan.py", label="Buka Ringkasan →", width="stretch")

st.divider()

# Eksplorasi Dataset Sederhana
st.subheader("Mengenal Dataset Makanan Indonesia")

tab_cari, tab_grafik, tab_ringkasan = st.tabs(
    ["Cari Makanan", "Sebaran Kandungan Gizi", "Ringkasan Statistik"]
)

with tab_cari:
    query = st.text_input(
        "Ketik nama makanan atau minuman yang ingin dilihat gizinya:",
        placeholder="Contoh: nasi, ayam goreng, tempe, ikan, alpukat...",
    )
    display_df = df[["name"] + FEATURES].rename(
        columns={"name": "Nama Makanan", **FEATURE_LABELS}
    )
    if query:
        filtered = display_df[display_df["Nama Makanan"].astype(str).str.contains(query, case=False, na=False)]
        st.caption(f"Ditemukan {len(filtered)} makanan yang cocok:")
        st.dataframe(filtered, width="stretch", hide_index=True)
    else:
        st.caption("Menampilkan 15 data pertama dari 1.346 makanan:")
        st.dataframe(display_df.head(15), width="stretch", hide_index=True)

with tab_grafik:
    st.caption("Grafik di bawah menunjukkan sebaran nilai gizi dari seluruh 1.346 makanan pada dataset.")
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.2))
    for idx, (col, ax) in enumerate(zip(FEATURES, axes.flatten())):
        sns.histplot(df[col].dropna(), kde=True, ax=ax, color=PALETTE[idx], alpha=0.65, edgecolor="white")
        ax.set_title(FEATURE_LABELS[col])
        ax.set_xlabel(FEATURE_LABELS[col])
        ax.set_ylabel("Jumlah Makanan")
        sns.despine(ax=ax)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with tab_ringkasan:
    stats = df[FEATURES].describe().T[["mean", "50%", "min", "max", "std"]].rename(
        index=FEATURE_LABELS,
        columns={
            "mean": "Rata-rata",
            "50%": "Nilai Tengah (Median)",
            "min": "Minimum",
            "max": "Maksimum",
            "std": "Simpangan Baku",
        },
    )
    st.dataframe(stats.round(2), width="stretch")

    with st.expander("Lihat Detail Teknis Kolom Dataset"):
        info_df = pd.DataFrame(
            {
                "Nama Kolom": df.columns,
                "Tipe Data": df.dtypes.astype(str).values,
                "Data Terisi": df.notna().sum().values,
                "Data Kosong": df.isna().sum().values,
                "Fungsi": [
                    "Nomor ID (bukan fitur)"
                    if c == "id"
                    else "Fitur Pengelompokan"
                    if c in FEATURES
                    else "Informasi Pendukung (bukan fitur)"
                    for c in df.columns
                ],
            }
        )
        st.dataframe(info_df, width="stretch", hide_index=True)

render_footer()
