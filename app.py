import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from utils.ui import (
    FEATURES,
    PALETTE,
    configure_plot_style,
    inject_custom_css,
    load_dataset,
    render_footer,
    render_hero,
)

st.set_page_config(
    page_title="Clustering Nutrisi Makanan Indonesia",
    page_icon="🍽️",
    layout="wide",
)

configure_plot_style()
inject_custom_css()

df = load_dataset()

render_hero(
    title="🍽️ Clustering Nutrisi Makanan & Minuman Indonesia",
    subtitle=(
        "Dashboard analitik multipage untuk mengelompokkan 1.346 makanan & minuman Indonesia "
        "berdasarkan kemiripan komposisi gizi menggunakan K-Means, HAC (Ward Linkage), dan DBSCAN + HPO."
    ),
    badges=[
        "Dataset: 1.346 Makanan Indonesia",
        "4 Fitur Nutrisi: Kalori · Protein · Lemak · Karbohidrat",
        "3 Algoritma + 1 Halaman Ringkasan Terpadu",
    ],
)

# KPI Profil Dataset
total_rows, total_cols = df.shape
total_missing = int(df[FEATURES].isna().sum().sum())
dup_features = int(df[FEATURES].duplicated().sum())
dup_all = int(df.duplicated().sum())

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Jumlah Observasi", f"{total_rows:,}")
m2.metric("Jumlah Kolom", total_cols)
m3.metric("Fitur Clustering", len(FEATURES))
m4.metric("Missing Value", total_missing)
m5.metric("Duplikasi Nilai Nutrisi", dup_features)

st.markdown(
    """
    <div class="insight-banner">
        <strong>Tentang Proyek:</strong> Analisis <em>unsupervised learning</em> ini menggunakan empat fitur numerik per 100 gram
        (<code>calories</code>, <code>proteins</code>, <code>fat</code>, <code>carbohydrate</code>).
        Kolom <code>id</code>, <code>name</code>, dan <code>image</code> disimpan sebagai informasi deskriptif dan
        <strong>tidak</strong> dipakai dalam perhitungan jarak clustering.
    </div>
    """,
    unsafe_allow_html=True,
)

# Panduan Navigasi 4 Halaman
st.subheader("🧭 Jelajahi Halaman Analisis")
row1_col1, row1_col2 = st.columns(2)
row2_col1, row2_col2 = st.columns(2)

with row1_col1:
    st.markdown(
        """
        <div class="method-card">
            <h4>1️⃣ K-Means Clustering</h4>
            <p>Pemeriksaan data lengkap (missing value, duplikasi, nilai nol, skewness, outlier IQR),
            StandardScaler, eksperimen K=2/3/5, Elbow Method, slider interaktif K (2–9), evaluasi internal,
            scatter/PCA 2D, heatmap profil nutrisi, serta form prediksi cluster.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/1_K-Means.py", label="Buka Halaman K-Means →", width="stretch")

with row1_col2:
    st.markdown(
        """
        <div class="method-card indigo">
            <h4>2️⃣ HAC — Ward Linkage</h4>
            <p>Preprocessing & StandardScaler, visualisasi dendrogram Ward linkage
            (<code>truncate_mode='lastp'</code>, <code>p=30</code>) dengan garis potong interaktif berdasarkan
            slider jumlah cluster (2–9), evaluasi metrik, profil rata-rata nutrisi, dan contoh makanan tiap cluster.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/2_HAC.py", label="Buka Halaman HAC →", width="stretch")

with row2_col1:
    st.markdown(
        """
        <div class="method-card amber">
            <h4>3️⃣ DBSCAN + Hyperparameter Optimization</h4>
            <p>Preprocessing & StandardScaler, K-Distance Plot, slider interaktif <code>eps</code> &amp;
            <code>min_samples</code>, evaluasi (Silhouette, DBI, CHI tanpa noise + DBCV dengan noise),
            perbandingan Manual Tuning vs Grid Search vs Random Search, serta profil cluster &amp; noise (<code>-1</code>).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/3_DBSCAN.py", label="Buka Halaman DBSCAN →", width="stretch")

with row2_col2:
    st.markdown(
        """
        <div class="method-card violet">
            <h4>4️⃣ Ringkasan &amp; Perbandingan Semua Metode</h4>
            <p>Halaman rangkuman menyeluruh yang membandingkan performa K-Means, HAC Ward, dan DBSCAN
            secara berdampingan (tabel metrik, grafik evaluasi, PCA 2D lintas metode, serta inspektor
            makanan untuk melihat hasil cluster tiap metode sekaligus).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/4_Ringkasan_Perbandingan.py", label="Buka Halaman Ringkasan →", width="stretch")

st.divider()

# Profil Dataset & Eksplorasi Singkat
st.subheader("📊 Profil Dataset (`data/nutrition.csv`)")

tab_overview, tab_preview, tab_stats, tab_info, tab_search = st.tabs(
    [
        "Ringkasan Visual",
        "Pratinjau Data",
        "Statistik Deskriptif",
        "Struktur Kolom",
        "Cari Makanan",
    ]
)

with tab_overview:
    ov1, ov2 = st.columns([3, 2])
    with ov1:
        st.markdown("**Distribusi 4 Fitur Nutrisi**")
        fig_dist, axes = plt.subplots(2, 2, figsize=(9.5, 6.2))
        for idx, (col, ax) in enumerate(zip(FEATURES, axes.flatten())):
            sns.histplot(df[col].dropna(), kde=True, ax=ax, color=PALETTE[idx], alpha=0.75)
            ax.set_title(f"Distribusi {col}")
            ax.set_xlabel(col)
            ax.set_ylabel("Frekuensi")
            sns.despine(ax=ax)
        plt.tight_layout()
        st.pyplot(fig_dist)
        plt.close(fig_dist)

    with ov2:
        st.markdown("**Korelasi Antar Fitur Nutrisi**")
        fig_corr, ax = plt.subplots(figsize=(6.2, 6.2))
        corr = df[FEATURES].corr()
        sns.heatmap(
            corr,
            annot=True,
            fmt=".2f",
            cmap="Teal" if "Teal" in plt.colormaps() else "YlGnBu",
            vmin=-1,
            vmax=1,
            square=True,
            linewidths=0.6,
            ax=ax,
        )
        ax.set_title("Matriks Korelasi Pearson")
        plt.tight_layout()
        st.pyplot(fig_corr)
        plt.close(fig_corr)

with tab_preview:
    col_head, col_tail = st.columns(2)
    with col_head:
        st.markdown("**5 Baris Pertama**")
        st.dataframe(df[["id", "name"] + FEATURES].head(5), width="stretch", hide_index=True)
    with col_tail:
        st.markdown("**5 Baris Terakhir**")
        st.dataframe(df[["id", "name"] + FEATURES].tail(5), width="stretch", hide_index=True)

with tab_stats:
    st.markdown("**Statistik Deskriptif Fitur Nutrisi**")
    st.dataframe(df[FEATURES].describe().T.round(3), width="stretch")

    st.markdown("**Ringkasan Seluruh Kolom**")
    st.dataframe(df.describe(include="all").T, width="stretch")

with tab_info:
    info_df = pd.DataFrame(
        {
            "Kolom": df.columns,
            "Tipe Data": df.dtypes.astype(str).values,
            "Non-Null": df.notna().sum().values,
            "Missing Value": df.isna().sum().values,
            "Nilai Unik": df.nunique().values,
            "Peran": [
                "Identitas (non-fitur)"
                if c == "id"
                else "Fitur Clustering"
                if c in FEATURES
                else "Informasi Deskriptif (non-fitur)"
                for c in df.columns
            ],
        }
    )
    st.dataframe(info_df, width="stretch", hide_index=True)
    st.caption(
        f"Duplikasi pada seluruh kolom: {dup_all} baris | "
        f"Duplikasi pada 4 fitur nutrisi: {dup_features} baris."
    )

with tab_search:
    query = st.text_input(
        "Cari nama makanan/minuman pada dataset:",
        placeholder="Contoh: ayam, nasi, tempe, ikan, abon...",
    )
    if query:
        filtered = df[df["name"].astype(str).str.contains(query, case=False, na=False)]
        st.write(f"Ditemukan **{len(filtered)}** data yang cocok:")
        st.dataframe(filtered[["id", "name"] + FEATURES], width="stretch", hide_index=True)
    else:
        st.dataframe(df[["id", "name"] + FEATURES].head(20), width="stretch", hide_index=True)

render_footer()
