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
    PALETTE,
    RANDOM_STATE,
    configure_plot_style,
    inject_custom_css,
    load_dataset,
    prepare_scaled_data,
    render_footer,
    render_hero,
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
    for params in ParameterGrid(DBSCAN_GRID):
        eps = params["eps"]
        ms = params["min_samples"]
        labels = DBSCAN(eps=eps, min_samples=ms).fit_predict(X_scaled)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = int(np.sum(labels == -1))
        pct_noise = n_noise / len(labels) * 100.0

        sil = dbi = chi = dbcv = np.nan
        mask = labels != -1
        if len(np.unique(labels[mask])) >= 2:
            sil = float(silhouette_score(X_scaled[mask], labels[mask]))
            dbi = float(davies_bouldin_score(X_scaled[mask], labels[mask]))
            chi = float(calinski_harabasz_score(X_scaled[mask], labels[mask]))
            if has_hdbscan_flag:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        dbcv = float(validity_index(X_scaled.astype(np.float64), labels.astype(int)))
                except Exception:
                    dbcv = np.nan

        rows.append(
            {
                "eps": float(eps),
                "min_samples": int(ms),
                "n_clusters": int(n_clusters),
                "n_noise": n_noise,
                "pct_noise": float(pct_noise),
                "silhouette": sil,
                "dbi": dbi,
                "chi": chi,
                "dbcv": dbcv,
            }
        )

    df_res = pd.DataFrame(rows)
    rank_col = "dbcv" if has_hdbscan_flag and df_res["dbcv"].notna().any() else "silhouette"
    best_row = df_res.sort_values(rank_col, ascending=False, na_position="last").dropna(subset=[rank_col]).iloc[0]
    return best_row.to_dict()


@st.cache_data
def compute_all_methods(X_scaled: np.ndarray, kmeans_k: int, hac_k: int, db_eps: float, db_ms: int, has_hdbscan_flag: bool):
    # 1. K-Means
    km_labels = KMeans(
        n_clusters=kmeans_k,
        init="k-means++",
        n_init=10,
        random_state=RANDOM_STATE,
    ).fit_predict(X_scaled)
    km_summary = {
        "Metode": "K-Means",
        "Konfigurasi": f"K = {kmeans_k} (k-means++)",
        "Jumlah Cluster": kmeans_k,
        "Jumlah Noise": 0,
        "% Noise": 0.0,
        "Silhouette Score ↑": float(silhouette_score(X_scaled, km_labels)),
        "Davies-Bouldin Index ↓": float(davies_bouldin_score(X_scaled, km_labels)),
        "Calinski-Harabasz Index ↑": float(calinski_harabasz_score(X_scaled, km_labels)),
        "DBCV ↑": np.nan,
    }

    # 2. HAC (Ward)
    hac_labels = AgglomerativeClustering(n_clusters=hac_k, linkage="ward").fit_predict(X_scaled)
    hac_summary = {
        "Metode": "HAC (Ward)",
        "Konfigurasi": f"K = {hac_k} (Ward linkage)",
        "Jumlah Cluster": hac_k,
        "Jumlah Noise": 0,
        "% Noise": 0.0,
        "Silhouette Score ↑": float(silhouette_score(X_scaled, hac_labels)),
        "Davies-Bouldin Index ↓": float(davies_bouldin_score(X_scaled, hac_labels)),
        "Calinski-Harabasz Index ↑": float(calinski_harabasz_score(X_scaled, hac_labels)),
        "DBCV ↑": np.nan,
    }

    # 3. DBSCAN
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

    db_summary = {
        "Metode": "DBSCAN + HPO",
        "Konfigurasi": f"eps={db_eps:.2f}, min_samples={db_ms}",
        "Jumlah Cluster": db_n_clusters,
        "Jumlah Noise": db_n_noise,
        "% Noise": db_pct_noise,
        "Silhouette Score ↑": db_sil,
        "Davies-Bouldin Index ↓": db_dbi,
        "Calinski-Harabasz Index ↑": db_chi,
        "DBCV ↑": db_dbcv,
    }

    summary_df = pd.DataFrame([km_summary, hac_summary, db_summary])
    return summary_df, km_labels, hac_labels, db_labels


# Load data & best HPO
df = load_dataset()
_, X_clean, X_scaled, _, X_pca, pca_var, _, _ = prepare_scaled_data(df)
best_db = get_best_dbscan_hpo(X_scaled, HAS_HDBSCAN)

# Sidebar controls
st.sidebar.header("⚙️ Konfigurasi Perbandingan")
mode = st.sidebar.radio(
    "Mode Perbandingan:",
    options=["Default Model Final Notebook", "Kustomisasi Parameter"],
    index=0,
)

if mode == "Default Model Final Notebook":
    kmeans_k = 3
    hac_k = 6
    db_eps = float(best_db["eps"])
    db_ms = int(best_db["min_samples"])
    st.sidebar.info(
        f"Menggunakan parameter final masing-masing notebook:\n"
        f"- **K-Means:** K = 3\n"
        f"- **HAC Ward:** K = 6\n"
        f"- **DBSCAN Best HPO:** eps = {db_eps:.2f}, min_samples = {db_ms}"
    )
else:
    kmeans_k = st.sidebar.slider("K-Means: Jumlah Cluster (K)", 2, 9, 3)
    hac_k = st.sidebar.slider("HAC Ward: Jumlah Cluster (K)", 2, 9, 6)
    db_eps = st.sidebar.slider("DBSCAN: eps", 0.15, 0.80, float(best_db["eps"]), 0.05)
    db_ms = st.sidebar.slider("DBSCAN: min_samples", 2, 12, int(best_db["min_samples"]), 1)

summary_df, km_labels, hac_labels, db_labels = compute_all_methods(
    X_scaled, kmeans_k, hac_k, db_eps, db_ms, HAS_HDBSCAN
)

# Gabungkan seluruh label pada 1 dataframe
combined_df = df[["id", "name"] + FEATURES].copy()
combined_df["Cluster_KMeans"] = km_labels
combined_df["Cluster_HAC"] = hac_labels
combined_df["Cluster_DBSCAN"] = db_labels

# Hero Banner
render_hero(
    title="🏆 Ringkasan & Perbandingan Seluruh Metode Clustering",
    subtitle=(
        "Gambaran menyeluruh hasil pengelompokan 1.346 makanan Indonesia dari ketiga metode "
        "(K-Means, HAC Ward Linkage, dan DBSCAN + HPO) dalam satu halaman terpadu."
    ),
    badges=[
        f"K-Means (K={kmeans_k})",
        f"HAC Ward (K={hac_k})",
        f"DBSCAN (eps={db_eps:.2f}, min={db_ms})",
        "Dataset: 1.346 Makanan · 4 Fitur Nutrisi",
    ],
)

# Highlight KPI Teratas
best_sil_row = summary_df.loc[summary_df["Silhouette Score ↑"].idxmax()]
best_dbi_row = summary_df.loc[summary_df["Davies-Bouldin Index ↓"].idxmin()]
best_chi_row = summary_df.loc[summary_df["Calinski-Harabasz Index ↑"].idxmax()]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Silhouette Tertinggi", best_sil_row["Metode"], f"{best_sil_row['Silhouette Score ↑']:.4f}")
c2.metric("DBI Terendah (Terbaik)", best_dbi_row["Metode"], f"{best_dbi_row['Davies-Bouldin Index ↓']:.4f}")
c3.metric("CHI Tertinggi", best_chi_row["Metode"], f"{best_chi_row['Calinski-Harabasz Index ↑']:.1f}")
c4.metric(
    "Deteksi Noise (DBSCAN)",
    f"{int(summary_df.loc[2, 'Jumlah Noise'])} makanan",
    f"{summary_df.loc[2, '% Noise']:.2f}% dari dataset",
)

# ---------------------------------------------------------
# 1. Tabel Perbandingan Metrik Evaluasi
# ---------------------------------------------------------
st.subheader("📋 Tabel Perbandingan Performa Ketiga Metode")
st.dataframe(
    summary_df.round(
        {
            "% Noise": 2,
            "Silhouette Score ↑": 4,
            "Davies-Bouldin Index ↓": 4,
            "Calinski-Harabasz Index ↑": 2,
            "DBCV ↑": 4,
        }
    ),
    width="stretch",
    hide_index=True,
)
st.caption(
    "Catatan metodologis: pada **DBSCAN**, metrik Silhouette, DBI, dan CHI dihitung pada titik non-noise saja "
    "(titik noise `-1` dikeluarkan), sedangkan **DBCV** mengevaluasi kepadatan dengan menyertakan seluruh data termasuk noise. "
    "Oleh karena itu, perbandingan antar metode sebaiknya memperhatikan jumlah cluster, proporsi noise, dan interpretabilitas profil nutrisi."
)

# ---------------------------------------------------------
# 2. Visualisasi Perbandingan Metrik & PCA Side-by-Side
# ---------------------------------------------------------
tab_metrics, tab_pca, tab_profiles, tab_inspector, tab_conclusion = st.tabs(
    [
        "📊 Grafik Perbandingan Metrik",
        "🗺️ Sebaran PCA 2D (3 Metode)",
        "🍽️ Profil Nutrisi Tiap Metode",
        "🔎 Cek Makanan Lintas Metode",
        "📝 Kesimpulan & Rekomendasi",
    ]
)

with tab_metrics:
    fig_comp, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    bar_colors = [PALETTE[0], PALETTE[1], PALETTE[2]]
    specs = [
        ("Silhouette Score ↑", "Silhouette Score (Lebih Tinggi Lebih Baik)"),
        ("Davies-Bouldin Index ↓", "Davies-Bouldin Index (Lebih Rendah Lebih Baik)"),
        ("Calinski-Harabasz Index ↑", "Calinski-Harabasz Index (Lebih Tinggi Lebih Baik)"),
    ]
    for ax, (col_name, title) in zip(axes, specs):
        vals = summary_df[col_name].fillna(0).values
        bars = ax.bar(summary_df["Metode"], vals, color=bar_colors, width=0.52)
        for bar, val in zip(bars, summary_df[col_name].values):
            label_txt = "N/A" if pd.isna(val) else (f"{val:.1f}" if "Calinski" in col_name else f"{val:.3f}")
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.02 if bar.get_height() > 0 else 0.02,
                label_txt,
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )
        ax.set_title(title)
        ax.set_ylabel(col_name)
        ax.set_ylim(0, max(vals) * 1.18 if max(vals) > 0 else 1)
        sns.despine(ax=ax)
    plt.tight_layout()
    st.pyplot(fig_comp)
    plt.close(fig_comp)

with tab_pca:
    st.write(
        f"Visualisasi proyeksi **PCA 2D** (menjelaskan **{(pca_var.sum() * 100):.2f}%** variansi dari 4 fitur nutrisi) "
        "untuk melihat perbedaan bentuk segmentasi ketiga algoritma pada data yang sama."
    )
    fig_pca, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    # Panel 1: K-Means
    sns.scatterplot(
        x=X_pca[:, 0],
        y=X_pca[:, 1],
        hue=km_labels,
        palette=PALETTE[:kmeans_k],
        s=28,
        alpha=0.76,
        ax=axes[0],
    )
    axes[0].set_title(f"K-Means (K={kmeans_k})")
    axes[0].set_xlabel(f"PC1 ({pca_var[0] * 100:.1f}%)")
    axes[0].set_ylabel(f"PC2 ({pca_var[1] * 100:.1f}%)")
    axes[0].legend(title="Cluster", fontsize=8)
    sns.despine(ax=axes[0])

    # Panel 2: HAC
    sns.scatterplot(
        x=X_pca[:, 0],
        y=X_pca[:, 1],
        hue=hac_labels,
        palette=PALETTE[:hac_k],
        s=28,
        alpha=0.76,
        ax=axes[1],
    )
    axes[1].set_title(f"HAC Ward (K={hac_k})")
    axes[1].set_xlabel(f"PC1 ({pca_var[0] * 100:.1f}%)")
    axes[1].set_ylabel(f"PC2 ({pca_var[1] * 100:.1f}%)")
    axes[1].legend(title="Cluster", fontsize=8)
    sns.despine(ax=axes[1])

    # Panel 3: DBSCAN
    for lbl in np.unique(db_labels):
        mask = db_labels == lbl
        if lbl == -1:
            axes[2].scatter(
                X_pca[mask, 0],
                X_pca[mask, 1],
                marker="x",
                s=38,
                color="#0F172A",
                alpha=0.6,
                label="Noise (-1)",
            )
        else:
            axes[2].scatter(
                X_pca[mask, 0],
                X_pca[mask, 1],
                s=28,
                alpha=0.8,
                color=PALETTE[int(lbl) % len(PALETTE)],
                label=f"Cluster {lbl}",
            )
    axes[2].set_title(f"DBSCAN (eps={db_eps:.2f}, min={db_ms})")
    axes[2].set_xlabel(f"PC1 ({pca_var[0] * 100:.1f}%)")
    axes[2].set_ylabel(f"PC2 ({pca_var[1] * 100:.1f}%)")
    if len(np.unique(db_labels)) <= 12:
        axes[2].legend(fontsize=8, ncol=2)
    sns.despine(ax=axes[2])

    plt.tight_layout()
    st.pyplot(fig_pca)
    plt.close(fig_pca)

with tab_profiles:
    p1, p2, p3 = st.columns(3)
    with p1:
        st.markdown(f"**K-Means (K={kmeans_k})**")
        prof_km = combined_df.groupby("Cluster_KMeans")[FEATURES].mean().round(2)
        prof_km["Jumlah"] = combined_df.groupby("Cluster_KMeans").size()
        st.dataframe(prof_km, width="stretch")

    with p2:
        st.markdown(f"**HAC Ward (K={hac_k})**")
        prof_hac = combined_df.groupby("Cluster_HAC")[FEATURES].mean().round(2)
        prof_hac["Jumlah"] = combined_df.groupby("Cluster_HAC").size()
        st.dataframe(prof_hac, width="stretch")

    with p3:
        st.markdown(f"**DBSCAN (eps={db_eps:.2f}, min={db_ms})**")
        prof_db = combined_df.groupby("Cluster_DBSCAN")[FEATURES].mean().round(2)
        prof_db["Jumlah"] = combined_df.groupby("Cluster_DBSCAN").size()
        st.dataframe(prof_db, width="stretch")

with tab_inspector:
    st.subheader("Inspektor Makanan Lintas Metode")
    st.write(
        "Pilih satu makanan Indonesia untuk melihat perbandingan hasil pengelompokannya di **K-Means**, "
        "**HAC Ward**, dan **DBSCAN** secara bersamaan."
    )

    food_names = sorted(combined_df["name"].astype(str).unique())
    default_idx = food_names.index("Abon") if "Abon" in food_names else 0
    selected_food = st.selectbox("Pilih Nama Makanan / Minuman:", options=food_names, index=default_idx)

    row = combined_df[combined_df["name"].astype(str) == selected_food].iloc[0]

    fc1, fc2, fc3, fc4 = st.columns(4)
    fc1.metric("Kalori", f"{row['calories']:.1f} kkal")
    fc2.metric("Protein", f"{row['proteins']:.1f} g")
    fc3.metric("Lemak", f"{row['fat']:.1f} g")
    fc4.metric("Karbohidrat", f"{row['carbohydrate']:.1f} g")

    km_c = int(row["Cluster_KMeans"])
    hac_c = int(row["Cluster_HAC"])
    db_c = int(row["Cluster_DBSCAN"])
    db_label_txt = "Noise (-1)" if db_c == -1 else f"Cluster {db_c}"

    mc1, mc2, mc3 = st.columns(3)
    with mc1:
        st.markdown(
            f"""
            <div class="method-card">
                <h4>K-Means (K={kmeans_k})</h4>
                <p><strong>Masuk: Cluster {km_c}</strong><br/>
                Anggota cluster ini: {(combined_df['Cluster_KMeans'] == km_c).sum()} makanan.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with mc2:
        st.markdown(
            f"""
            <div class="method-card indigo">
                <h4>HAC Ward (K={hac_k})</h4>
                <p><strong>Masuk: Cluster {hac_c}</strong><br/>
                Anggota cluster ini: {(combined_df['Cluster_HAC'] == hac_c).sum()} makanan.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with mc3:
        st.markdown(
            f"""
            <div class="method-card amber">
                <h4>DBSCAN (eps={db_eps:.2f}, min={db_ms})</h4>
                <p><strong>Masuk: {db_label_txt}</strong><br/>
                Anggota label ini: {(combined_df['Cluster_DBSCAN'] == db_c).sum()} makanan.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("**Perbandingan Nutrisi Makanan Ini vs Rata-Rata Dataset**")
    fig_food, ax = plt.subplots(figsize=(9, 3.8))
    x_pos = np.arange(len(FEATURES))
    width = 0.35
    food_vals = [row[f] for f in FEATURES]
    mean_vals = [X_clean[f].mean() for f in FEATURES]
    ax.bar(x_pos - width / 2, food_vals, width, label=selected_food, color=PALETTE[0])
    ax.bar(x_pos + width / 2, mean_vals, width, label="Rata-rata Dataset", color="#94A3B8")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(FEATURES)
    ax.set_ylabel("Nilai Nutrisi (per 100 g)")
    ax.set_title(f"Profil Nutrisi: {selected_food} vs Rata-rata 1.346 Makanan")
    ax.legend()
    sns.despine(ax=ax)
    plt.tight_layout()
    st.pyplot(fig_food)
    plt.close(fig_food)

with tab_conclusion:
    st.subheader("Sintesis & Karakteristik Masing-Masing Algoritma")
    synthesis_df = pd.DataFrame(
        [
            {
                "Algoritma": "K-Means",
                "Pendekatan": "Partisional berbasis jarak Euclidean ke centroid",
                "Kelebihan Utama": "Cepat, mudah diinterpretasi, mendukung prediksi langsung untuk data baru; K=3 memberi segmentasi makro gizi yang ringkas (rendah kalori, tinggi karbohidrat, tinggi protein/lemak).",
                "Keterbatasan": "Harus menentukan jumlah cluster K terlebih dahulu dan sensitif terhadap outlier ekstrem.",
                "Cocok Digunakan Saat": "Ingin membagi seluruh makanan ke beberapa segmen umum yang rapi tanpa membuang observasi.",
            },
            {
                "Algoritma": "HAC (Ward Linkage)",
                "Pendekatan": "Hierarkis bottom-up meminimalkan variansi intra-cluster",
                "Kelebihan Utama": "Menghasilkan dendrogram yang transparan untuk melihat struktur penggabungan; pada K=6 mampu memisahkan kelompok bahan ekstrem (mis. minyak/lemak murni) ke cluster khusus.",
                "Keterbatasan": "Komputasi linkage lebih berat untuk dataset sangat besar dan tidak memiliki metode predict() bawaan.",
                "Cocok Digunakan Saat": "Ingin mengeksplorasi struktur hierarki gizi secara visual dan memisahkan kelompok bahan pangan spesifik.",
            },
            {
                "Algoritma": "DBSCAN + HPO",
                "Pendekatan": "Berbasis kepadatan (density-based) dengan radius eps & min_samples",
                "Kelebihan Utama": "Jumlah cluster ditemukan otomatis dan mampu mendeteksi makanan berprofil gizi sangat unik/ekstrem sebagai Noise (-1).",
                "Keterbatasan": "Sensitif terhadap pemilihan eps & min_samples dan kurang cocok jika kepadatan antar kelompok sangat bervariasi.",
                "Cocok Digunakan Saat": "Ingin menemukan kelompok inti makanan yang padat sekaligus mengisolasi outlier nutrisi ekstrem.",
            },
        ]
    )
    st.dataframe(synthesis_df, width="stretch", hide_index=True)

    st.markdown(
        """
        <div class="insight-banner">
            <strong>Kesimpulan Utama:</strong> Ketiga algoritma saling melengkapi pada dataset nutrisi makanan Indonesia.
            <strong>K-Means (K=3)</strong> paling praktis untuk segmentasi ringkas dan prediksi makanan baru,
            <strong>HAC Ward (K=6)</strong> unggul dalam memperlihatkan hierarki gizi dan memisahkan bahan pangan ekstrem seperti minyak/lemak murni,
            sedangkan <strong>DBSCAN + HPO</strong> efektif memetakan area kepadatan tinggi sambil menandai makanan bernutrisi ekstrem sebagai <em>noise</em>.
        </div>
        """,
        unsafe_allow_html=True,
    )

render_footer()
