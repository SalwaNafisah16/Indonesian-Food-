import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from utils.ui import (
    FEATURES,
    FEATURE_LABELS,
    PALETTE,
    configure_plot_style,
    inject_custom_css,
    load_dataset,
    prepare_scaled_data,
    render_footer,
    render_hero,
    render_note,
)

st.set_page_config(
    page_title="HAC (Hierarki) — Pengelompokan Nutrisi",
    page_icon="🌳",
    layout="wide",
)

configure_plot_style()
inject_custom_css()


@st.cache_data
def compute_ward_linkage(X_scaled: np.ndarray) -> np.ndarray:
    return linkage(X_scaled, method="ward")


def get_cut_distance(linkage_matrix: np.ndarray, n_clusters: int) -> float:
    distances = linkage_matrix[:, 2]
    return float((distances[-(n_clusters - 1)] + distances[-n_clusters]) / 2.0)


@st.cache_data
def evaluate_hac_range(X_scaled: np.ndarray) -> pd.DataFrame:
    evaluation = []
    for n_cluster in range(2, 10):
        labels = AgglomerativeClustering(n_clusters=n_cluster, linkage="ward").fit_predict(X_scaled)
        evaluation.append(
            {
                "Jumlah Kelompok": n_cluster,
                "Silhouette Score": float(silhouette_score(X_scaled, labels)),
                "Davies-Bouldin Index": float(davies_bouldin_score(X_scaled, labels)),
                "Calinski-Harabasz Index": float(calinski_harabasz_score(X_scaled, labels)),
            }
        )
    return pd.DataFrame(evaluation)


@st.cache_data
def run_hac(X_scaled: np.ndarray, n_clusters: int):
    labels = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward").fit_predict(X_scaled)
    scores = {
        "silhouette": float(silhouette_score(X_scaled, labels)),
        "dbi": float(davies_bouldin_score(X_scaled, labels)),
        "chi": float(calinski_harabasz_score(X_scaled, labels)),
    }
    return labels, scores


df = load_dataset()
X_raw, X_clean, X_scaled, X_scaled_df, X_pca, pca_var, _, _ = prepare_scaled_data(df)
Z = compute_ward_linkage(X_scaled)
metrics_df = evaluate_hac_range(X_scaled)

best_sil_k = int(metrics_df.loc[metrics_df["Silhouette Score"].idxmax(), "Jumlah Kelompok"])

st.sidebar.header("Pengaturan HAC")
n_clusters = st.sidebar.slider(
    "Jumlah Kelompok (Pemotongan Pohon)",
    min_value=2,
    max_value=9,
    value=best_sil_k,
    step=1,
    help=f"Default = {best_sil_k} kelompok (memiliki skor pemisahan Silhouette tertinggi).",
)

cut_distance = get_cut_distance(Z, n_clusters)
labels, selected_scores = run_hac(X_scaled, n_clusters)

df_cluster = df.copy()
df_cluster["Cluster"] = labels

cluster_profile = df_cluster.groupby("Cluster")[FEATURES].mean().round(2)
cluster_profile["Jumlah Makanan"] = df_cluster["Cluster"].value_counts().sort_index()

render_hero(
    title="🌳 Metode HAC (Pengelompokan Hierarki / Pohon)",
    subtitle=(
        "HAC menggabungkan makanan yang paling mirip secara bertahap dari bawah ke atas hingga membentuk "
        "pohon pengelompokan (dendrogram) dengan metode Ward linkage."
    ),
    badges=[
        f"Jumlah Kelompok: {n_clusters}",
        f"Tinggi Garis Potong: {cut_distance:.2f}",
        "Metode: Ward Linkage",
    ],
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Jumlah Kelompok", n_clusters)
m2.metric(
    "Garis Potong (Cut Distance)",
    f"{cut_distance:.2f}",
    help="Semakin rendah garis potong, semakin banyak kelompok yang terbentuk.",
)
m3.metric(
    "Kualitas Pemisahan (Silhouette)",
    f"{selected_scores['silhouette']:.3f}",
    help="Rentang -1 sampai 1. Semakin mendekati 1, kelompok semakin terpisah rapi.",
)
m4.metric(
    "Kemiripan Antar Kelompok (DBI)",
    f"{selected_scores['dbi']:.3f}",
    help="Semakin kecil nilainya, semakin baik.",
)

render_note(
    f"<strong>Ringkasan singkat:</strong> Pada pilihan default <strong>{best_sil_k} kelompok</strong>, "
    "HAC mampu memisahkan kelompok makanan umum, makanan tinggi karbohidrat, makanan tinggi protein, "
    "hingga kelompok bahan khusus seperti <em>minyak/lemak murni</em> secara sangat jelas."
)

tab_dendro, tab_profil, tab_makanan, tab_eval = st.tabs(
    [
        "1. Pohon Pengelompokan (Dendrogram)",
        "2. Profil Gizi Tiap Kelompok",
        "3. Daftar Makanan per Kelompok",
        "4. Evaluasi & Data Awal",
    ]
)

# ---------------------------------------------------------
# TAB 1: Dendrogram Interaktif
# ---------------------------------------------------------
with tab_dendro:
    st.subheader(f"Dendrogram Ward Linkage — Dipotong Menjadi {n_clusters} Kelompok")
    st.caption(
        "Garis merah putus-putus menunjukkan batas pemotongan pohon. Jumlah cabang vertikal yang terpotong "
        "sama dengan jumlah kelompok yang Anda pilih di sebelah kiri."
    )

    fig_den, ax = plt.subplots(figsize=(12.5, 5.4))
    dendrogram(
        Z,
        truncate_mode="lastp",
        p=30,
        show_leaf_counts=True,
        leaf_rotation=60,
        leaf_font_size=8.5,
        color_threshold=cut_distance,
        ax=ax,
    )
    ax.axhline(
        y=cut_distance,
        color="#E11D48",
        linestyle="--",
        linewidth=2,
        label=f"Garis Potong = {cut_distance:.2f} ({n_clusters} kelompok)",
    )
    ax.set_xlabel("Cabang Kelompok (angka dalam kurung = jumlah makanan)")
    ax.set_ylabel("Jarak Penggabungan (Ward)")
    ax.set_title(f"Dendrogram Ringkas (30 Cabang Terakhir) — {n_clusters} Kelompok")
    ax.legend(loc="upper right")
    sns.despine(ax=ax)
    plt.tight_layout()
    st.pyplot(fig_den)
    plt.close(fig_den)

    with st.expander("Lihat Tabel Tinggi Garis Potong (K = 2 sampai 9)"):
        cut_table = pd.DataFrame(
            [{"Jumlah Kelompok": k, "Tinggi Garis Potong (Ward)": round(get_cut_distance(Z, k), 3)} for k in range(2, 10)]
        )
        st.dataframe(cut_table, width="stretch", hide_index=True)

# ---------------------------------------------------------
# TAB 2: Profil Gizi Tiap Kelompok
# ---------------------------------------------------------
with tab_profil:
    st.subheader(f"Rata-rata Kandungan Gizi Tiap Kelompok ({n_clusters} Kelompok)")
    st.dataframe(cluster_profile.rename(columns=FEATURE_LABELS), width="stretch")

    g1, g2 = st.columns([3, 2])
    with g1:
        st.markdown("**Peta Sebaran Kelompok (PCA 2D)**")
        pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
        pca_df["Kelompok"] = [f"Cluster {c}" for c in labels]
        fig_pca, ax = plt.subplots(figsize=(7.5, 4.8))
        sns.scatterplot(
            data=pca_df,
            x="PC1",
            y="PC2",
            hue="Kelompok",
            palette=PALETTE[:n_clusters],
            alpha=0.75,
            s=36,
            ax=ax,
        )
        ax.set_xlabel(f"Komponen Utama 1 ({pca_var[0] * 100:.1f}%)")
        ax.set_ylabel(f"Komponen Utama 2 ({pca_var[1] * 100:.1f}%)")
        ax.set_title(f"Sebaran {n_clusters} Kelompok HAC")
        ax.legend(title="", frameon=True)
        sns.despine(ax=ax)
        plt.tight_layout()
        st.pyplot(fig_pca)
        plt.close(fig_pca)

    with g2:
        st.markdown("**Jumlah Makanan per Kelompok**")
        fig_cnt, ax = plt.subplots(figsize=(5.5, 4.8))
        bars = ax.bar(
            [f"C{i}" for i in cluster_profile.index],
            cluster_profile["Jumlah Makanan"].values,
            color=PALETTE[:n_clusters],
            width=0.55,
        )
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 10, f"{int(h)}", ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("Jumlah Makanan")
        ax.set_title("Anggota per Kelompok")
        sns.despine(ax=ax)
        plt.tight_layout()
        st.pyplot(fig_cnt)
        plt.close(fig_cnt)

# ---------------------------------------------------------
# TAB 3: Daftar Makanan per Kelompok
# ---------------------------------------------------------
with tab_makanan:
    st.subheader("Contoh Daftar Makanan di Tiap Kelompok")

    fc1, fc2 = st.columns([1, 2])
    selected_cluster = fc1.selectbox(
        "Filter Kelompok",
        options=["Semua (Ringkas per Kelompok)"] + [f"Cluster {c}" for c in sorted(df_cluster["Cluster"].unique())],
    )
    search_food = fc2.text_input("Cari nama makanan:", placeholder="Contoh: ayam, minyak, ikan, nasi...")

    if selected_cluster == "Semua (Ringkas per Kelompok)" and not search_food:
        for cid in sorted(df_cluster["Cluster"].unique()):
            subset = df_cluster.loc[df_cluster["Cluster"] == cid, ["name"] + FEATURES].rename(
                columns={"name": "Nama Makanan", **FEATURE_LABELS}
            )
            with st.expander(f"Cluster {cid} — {len(subset)} makanan (10 contoh pertama)", expanded=(cid == 0)):
                st.dataframe(subset.head(10), width="stretch", hide_index=True)
    else:
        filtered = df_cluster[["name"] + FEATURES + ["Cluster"]].copy()
        if selected_cluster != "Semua (Ringkas per Kelompok)":
            cid = int(selected_cluster.replace("Cluster ", ""))
            filtered = filtered[filtered["Cluster"] == cid]
        if search_food:
            filtered = filtered[filtered["name"].astype(str).str.contains(search_food, case=False, na=False)]
        filtered = filtered.rename(columns={"name": "Nama Makanan", **FEATURE_LABELS})
        st.caption(f"Menampilkan {len(filtered)} makanan:")
        st.dataframe(filtered, width="stretch", hide_index=True)

# ---------------------------------------------------------
# TAB 4: Evaluasi & Data Awal
# ---------------------------------------------------------
with tab_eval:
    st.subheader("Evaluasi Jumlah Kelompok (2 sampai 9)")
    st.dataframe(metrics_df.round(4), width="stretch", hide_index=True)

    fig_ev, axes = plt.subplots(1, 3, figsize=(15, 4.0))
    specs = [
        ("Silhouette Score", "Makin Tinggi Makin Baik", PALETTE[0]),
        ("Davies-Bouldin Index", "Makin Rendah Makin Baik", PALETTE[2]),
        ("Calinski-Harabasz Index", "Makin Tinggi Makin Baik", PALETTE[1]),
    ]
    for ax, (col_name, desc, color) in zip(axes, specs):
        ax.plot(metrics_df["Jumlah Kelompok"], metrics_df[col_name], marker="o", linewidth=2.2, color=color)
        ax.axvline(n_clusters, color="#E11D48", linestyle="--", alpha=0.8)
        ax.set_title(f"{col_name}\n({desc})")
        ax.set_xlabel("Jumlah Kelompok")
        ax.set_xticks(metrics_df["Jumlah Kelompok"])
        sns.despine(ax=ax)
    plt.tight_layout()
    st.pyplot(fig_ev)
    plt.close(fig_ev)

    with st.expander("Lihat Detail Preprocessing & StandardScaler"):
        st.write(
            f"Data kosong pada 4 fitur gizi: **{int(X_raw.isna().sum().sum())}** | "
            f"Duplikasi nilai gizi: **{int(X_raw.duplicated().sum())}** baris."
        )
        st.dataframe(X_scaled_df.head().round(4), width="stretch")

render_footer()
