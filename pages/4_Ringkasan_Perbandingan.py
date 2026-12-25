import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.model_selection import ParameterGrid

from utils.ui import (
    FEATURES,
    FEATURE_LABELS,
    PALETTE,
    RANDOM_STATE,
    configure_plot_style,
    inject_custom_css,
    load_dataset,
    prepare_scaled_data,
    render_footer,
    render_hero,
    render_note,
)

try:
    from hdbscan.validity import validity_index
    HAS_HDBSCAN = True
except ImportError:
    validity_index = None
    HAS_HDBSCAN = False

st.set_page_config(
    page_title="Ringkasan & Perbandingan — Nutrisi Indonesia",
    page_icon="🏆",
    layout="wide",
)

configure_plot_style()
inject_custom_css()

DBSCAN_GRID = {
    "eps": [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50],
    "min_samples": [4, 5, 6],
}


@st.cache_data
def get_best_dbscan_hpo(X_scaled: np.ndarray, has_hdbscan_flag: bool):
    rows = []
    for p in ParameterGrid(DBSCAN_GRID):
        labels = DBSCAN(eps=p["eps"], min_samples=p["min_samples"]).fit_predict(X_scaled)
        mask = labels != -1
        sil = dbcv = np.nan
        if len(np.unique(labels[mask])) >= 2:
            sil = float(silhouette_score(X_scaled[mask], labels[mask]))
            if has_hdbscan_flag:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        dbcv = float(validity_index(X_scaled.astype(np.float64), labels.astype(int)))
                except Exception:
                    dbcv = np.nan
        rows.append({"eps": float(p["eps"]), "min_samples": int(p["min_samples"]), "sil": sil, "dbcv": dbcv})

    df_res = pd.DataFrame(rows)
    rank_col = "dbcv" if has_hdbscan_flag and df_res["dbcv"].notna().any() else "sil"
    return df_res.sort_values(rank_col, ascending=False, na_position="last").dropna(subset=[rank_col]).iloc[0].to_dict()


@st.cache_data
def compute_all_methods(X_scaled: np.ndarray, kmeans_k: int, hac_k: int, db_eps: float, db_ms: int, has_hdbscan_flag: bool):
    km_labels = KMeans(n_clusters=kmeans_k, init="k-means++", n_init=10, random_state=RANDOM_STATE).fit_predict(X_scaled)
    hac_labels = AgglomerativeClustering(n_clusters=hac_k, linkage="ward").fit_predict(X_scaled)
    db_labels = DBSCAN(eps=db_eps, min_samples=db_ms).fit_predict(X_scaled)

    db_n_clusters = len(set(db_labels)) - (1 if -1 in db_labels else 0)
    db_n_noise = int(np.sum(db_labels == -1))
    db_pct_noise = float(db_n_noise / len(db_labels) * 100.0)

    db_sil = db_dbi = db_chi = db_dbcv = np.nan
    mask = db_labels != -1
    if len(np.unique(db_labels[mask])) >= 2:
        db_sil = float(silhouette_score(X_scaled[mask], db_labels[mask]))
        db_dbi = float(davies_bouldin_score(X_scaled[mask], db_labels[mask]))
        db_chi = float(calinski_harabasz_score(X_scaled[mask], db_labels[mask]))
        if has_hdbscan_flag:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    db_dbcv = float(validity_index(X_scaled.astype(np.float64), db_labels.astype(int)))
            except Exception:
                db_dbcv = np.nan

    summary_df = pd.DataFrame(
        [
            {
                "Metode": "K-Means",
                "Pengaturan": f"{kmeans_k} Kelompok",
                "Jumlah Kelompok": kmeans_k,
                "Makanan Unik (Noise)": "0 (0%)",
                "Silhouette (↑)": float(silhouette_score(X_scaled, km_labels)),
                "DBI (↓)": float(davies_bouldin_score(X_scaled, km_labels)),
                "CHI (↑)": float(calinski_harabasz_score(X_scaled, km_labels)),
            },
            {
                "Metode": "HAC (Ward)",
                "Pengaturan": f"{hac_k} Kelompok",
                "Jumlah Kelompok": hac_k,
                "Makanan Unik (Noise)": "0 (0%)",
                "Silhouette (↑)": float(silhouette_score(X_scaled, hac_labels)),
                "DBI (↓)": float(davies_bouldin_score(X_scaled, hac_labels)),
                "CHI (↑)": float(calinski_harabasz_score(X_scaled, hac_labels)),
            },
            {
                "Metode": "DBSCAN + HPO",
                "Pengaturan": f"eps={db_eps:.2f}, min={db_ms}",
                "Jumlah Kelompok": db_n_clusters,
                "Makanan Unik (Noise)": f"{db_n_noise} ({db_pct_noise:.1f}%)",
                "Silhouette (↑)": db_sil,
                "DBI (↓)": db_dbi,
                "CHI (↑)": db_chi,
            },
        ]
    )
    return summary_df, km_labels, hac_labels, db_labels, db_n_noise, db_pct_noise


df = load_dataset()
_, X_clean, X_scaled, _, X_pca, pca_var, _, _ = prepare_scaled_data(df)
best_db = get_best_dbscan_hpo(X_scaled, HAS_HDBSCAN)

st.sidebar.header("Pengaturan Perbandingan")
mode = st.sidebar.radio(
    "Mode Tampilan:",
    options=["Hasil Final Bawaan", "Ubah Parameter Sendiri"],
    index=0,
)

if mode == "Hasil Final Bawaan":
    kmeans_k, hac_k = 3, 6
    db_eps, db_ms = float(best_db["eps"]), int(best_db["min_samples"])
else:
    kmeans_k = st.sidebar.slider("K-Means: Jumlah Kelompok", 2, 9, 3)
    hac_k = st.sidebar.slider("HAC: Jumlah Kelompok", 2, 9, 6)
    db_eps = st.sidebar.slider("DBSCAN: eps", 0.15, 0.80, float(best_db["eps"]), 0.05)
    db_ms = st.sidebar.slider("DBSCAN: min_samples", 2, 12, int(best_db["min_samples"]), 1)

summary_df, km_labels, hac_labels, db_labels, db_n_noise, db_pct_noise = compute_all_methods(
    X_scaled, kmeans_k, hac_k, db_eps, db_ms, HAS_HDBSCAN
)

combined_df = df[["name"] + FEATURES].copy()
combined_df["Cluster_KMeans"] = km_labels
combined_df["Cluster_HAC"] = hac_labels
combined_df["Cluster_DBSCAN"] = db_labels

render_hero(
    title="🏆 Ringkasan & Perbandingan Semua Metode",
    subtitle=(
        "Halaman ini merangkum hasil dari ketiga metode (K-Means, HAC, dan DBSCAN) secara berdampingan "
        "agar Anda bisa langsung membandingkan performa dan melihat kesimpulan utamanya."
    ),
    badges=[
        f"K-Means ({kmeans_k} kelompok)",
        f"HAC ({hac_k} kelompok)",
        f"DBSCAN (eps={db_eps:.2f}, min={db_ms})",
    ],
)

best_sil = summary_df.loc[summary_df["Silhouette (↑)"].idxmax()]
best_dbi = summary_df.loc[summary_df["DBI (↓)"].idxmin()]
best_chi = summary_df.loc[summary_df["CHI (↑)"].idxmax()]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Pemisahan Terbaik (Silhouette)", best_sil["Metode"], f"{best_sil['Silhouette (↑)']:.3f}")
c2.metric("Tumpang Tindih Terkecil (DBI)", best_dbi["Metode"], f"{best_dbi['DBI (↓)']:.3f}")
c3.metric("Kepadatan Tertinggi (CHI)", best_chi["Metode"], f"{best_chi['CHI (↑)']:.1f}")
c4.metric("Makanan Unik (DBSCAN)", f"{db_n_noise} makanan", f"{db_pct_noise:.1f}% dari dataset")

render_note(
    "<strong>Kesimpulan cepat:</strong> "
    "<strong>K-Means (3 kelompok)</strong> paling sederhana untuk membagi makanan menjadi rendah kalori, tinggi karbohidrat, dan tinggi protein/lemak; "
    "<strong>HAC (6 kelompok)</strong> paling detail karena ikut memisahkan kelompok khusus seperti minyak/lemak murni; "
    "sedangkan <strong>DBSCAN</strong> unggul untuk mendeteksi makanan bernutrisi ekstrem sebagai <em>Noise (-1)</em>."
)

tab_ringkas, tab_cek, tab_peta, tab_kesimpulan = st.tabs(
    [
        "1. Tabel & Grafik Perbandingan",
        "2. Cek 1 Makanan di Semua Metode",
        "3. Peta Sebaran 3 Metode",
        "4. Kesimpulan & Panduan Memilih",
    ]
)

with tab_ringkas:
    st.subheader("Perbandingan Performa Ketiga Metode")
    st.dataframe(
        summary_df.round({"Silhouette (↑)": 3, "DBI (↓)": 3, "CHI (↑)": 1}),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Catatan: Pada DBSCAN, nilai Silhouette, DBI, dan CHI dihitung dari anggota kelompok saja (tidak termasuk Noise -1)."
    )

    fig_comp, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    bar_colors = [PALETTE[0], PALETTE[1], PALETTE[2]]
    for ax, (col_name, title) in zip(
        axes,
        [
            ("Silhouette (↑)", "Silhouette (Makin Tinggi Makin Baik)"),
            ("DBI (↓)", "DBI (Makin Rendah Makin Baik)"),
            ("CHI (↑)", "CHI (Makin Tinggi Makin Baik)"),
        ],
    ):
        vals = summary_df[col_name].fillna(0).values
        bars = ax.bar(summary_df["Metode"], vals, color=bar_colors, width=0.5)
        for bar, val in zip(bars, summary_df[col_name].values):
            txt = "N/A" if pd.isna(val) else (f"{val:.1f}" if "CHI" in col_name else f"{val:.3f}")
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.03, txt, ha="center", va="bottom", fontsize=9.5)
        ax.set_title(title)
        ax.set_ylim(0, max(vals) * 1.2 if max(vals) > 0 else 1)
        sns.despine(ax=ax)
    plt.tight_layout()
    st.pyplot(fig_comp)
    plt.close(fig_comp)

with tab_cek:
    st.subheader("Cek Satu Makanan di Ketiga Metode Sekaligus")
    food_names = sorted(combined_df["name"].astype(str).unique())
    default_idx = food_names.index("Abon") if "Abon" in food_names else 0
    selected_food = st.selectbox("Pilih makanan atau minuman:", options=food_names, index=default_idx)

    row = combined_df[combined_df["name"].astype(str) == selected_food].iloc[0]

    fc1, fc2, fc3, fc4 = st.columns(4)
    fc1.metric("Kalori", f"{row['calories']:.1f} kkal")
    fc2.metric("Protein", f"{row['proteins']:.1f} g")
    fc3.metric("Lemak", f"{row['fat']:.1f} g")
    fc4.metric("Karbohidrat", f"{row['carbohydrate']:.1f} g")

    km_c = int(row["Cluster_KMeans"])
    hac_c = int(row["Cluster_HAC"])
    db_c = int(row["Cluster_DBSCAN"])
    db_txt = "Makanan Unik / Noise (-1)" if db_c == -1 else f"Cluster {db_c}"

    mc1, mc2, mc3 = st.columns(3)
    with mc1:
        st.markdown(
            f"""
            <div class="clean-card">
                <h4>K-Means ({kmeans_k} Kelompok)</h4>
                <p><strong>Masuk: Cluster {km_c}</strong><br/>
                Bersama {(combined_df['Cluster_KMeans'] == km_c).sum()} makanan lain.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with mc2:
        st.markdown(
            f"""
            <div class="clean-card">
                <h4>HAC Ward ({hac_k} Kelompok)</h4>
                <p><strong>Masuk: Cluster {hac_c}</strong><br/>
                Bersama {(combined_df['Cluster_HAC'] == hac_c).sum()} makanan lain.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with mc3:
        st.markdown(
            f"""
            <div class="clean-card">
                <h4>DBSCAN (eps={db_eps:.2f}, min={db_ms})</h4>
                <p><strong>Masuk: {db_txt}</strong><br/>
                Bersama {(combined_df['Cluster_DBSCAN'] == db_c).sum()} makanan lain.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

with tab_peta:
    st.subheader("Perbandingan Peta Sebaran Kelompok (PCA 2D)")
    st.caption("Ketiga grafik menggunakan data yang sama persis sehingga perbedaan cara kerja tiap metode langsung terlihat.")
    fig_pca, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=km_labels, palette=PALETTE[:kmeans_k], s=26, alpha=0.72, ax=axes[0], legend=False)
    axes[0].set_title(f"K-Means ({kmeans_k} Kelompok)")
    axes[0].set_xlabel("Komponen 1")
    axes[0].set_ylabel("Komponen 2")
    sns.despine(ax=axes[0])

    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=hac_labels, palette=PALETTE[:hac_k], s=26, alpha=0.72, ax=axes[1], legend=False)
    axes[1].set_title(f"HAC Ward ({hac_k} Kelompok)")
    axes[1].set_xlabel("Komponen 1")
    axes[1].set_ylabel("")
    sns.despine(ax=axes[1])

    for lbl in np.unique(db_labels):
        mask = db_labels == lbl
        if lbl == -1:
            axes[2].scatter(X_pca[mask, 0], X_pca[mask, 1], marker="x", s=34, color="#374151", alpha=0.55)
        else:
            axes[2].scatter(X_pca[mask, 0], X_pca[mask, 1], s=26, alpha=0.78, color=PALETTE[int(lbl) % len(PALETTE)])
    axes[2].set_title(f"DBSCAN (eps={db_eps:.2f}, min={db_ms})")
    axes[2].set_xlabel("Komponen 1")
    axes[2].set_ylabel("")
    sns.despine(ax=axes[2])

    plt.tight_layout()
    st.pyplot(fig_pca)
    plt.close(fig_pca)

with tab_kesimpulan:
    st.subheader("Kapan Sebaiknya Memilih Tiap Metode?")
    guide_df = pd.DataFrame(
        [
            {
                "Metode": "K-Means",
                "Kelebihan Utama": "Sederhana, cepat, mudah dijelaskan, dan bisa memprediksi kelompok untuk makanan baru.",
                "Hal yang Perlu Diperhatikan": "Jumlah kelompok (K) harus ditentukan sendiri di awal.",
                "Paling Cocok Untuk": "Segmentasi umum yang ringkas (misalnya 3 kategori gizi utama).",
            },
            {
                "Metode": "HAC (Ward)",
                "Kelebihan Utama": "Menampilkan pohon hubungan antar makanan (dendrogram) dan mampu memisahkan kelompok khusus seperti minyak murni.",
                "Hal yang Perlu Diperhatikan": "Tidak punya fitur prediksi langsung untuk data baru.",
                "Paling Cocok Untuk": "Melihat struktur kemiripan makanan secara bertingkat dan detail.",
            },
            {
                "Metode": "DBSCAN",
                "Kelebihan Utama": "Jumlah kelompok ditemukan otomatis dan mampu menandai makanan bergizi ekstrem sebagai Noise (-1).",
                "Hal yang Perlu Diperhatikan": "Mayoritas makanan umum cenderung menyatu dalam satu kelompok besar.",
                "Paling Cocok Untuk": "Mendeteksi makanan unik/pencilan dan kelompok kepadatan khusus.",
            },
        ]
    )
    st.dataframe(guide_df, width="stretch", hide_index=True)

render_footer()
