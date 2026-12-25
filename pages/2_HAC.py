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
    PALETTE,
    configure_plot_style,
    inject_custom_css,
    load_dataset,
    prepare_scaled_data,
    render_footer,
    render_hero,
)

st.set_page_config(
    page_title="HAC (Ward Linkage) — Nutrisi Indonesia",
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
        model = AgglomerativeClustering(n_clusters=n_cluster, linkage="ward")
        labels = model.fit_predict(X_scaled)
        evaluation.append(
            {
                "Jumlah Cluster": n_cluster,
                "Silhouette Score": float(silhouette_score(X_scaled, labels)),
                "Davies-Bouldin Index": float(davies_bouldin_score(X_scaled, labels)),
                "Calinski-Harabasz Index": float(calinski_harabasz_score(X_scaled, labels)),
            }
        )
    return pd.DataFrame(evaluation)


@st.cache_data
def run_hac(X_scaled: np.ndarray, n_clusters: int):
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
    labels = model.fit_predict(X_scaled)
    scores = {
        "silhouette": float(silhouette_score(X_scaled, labels)),
        "dbi": float(davies_bouldin_score(X_scaled, labels)),
        "chi": float(calinski_harabasz_score(X_scaled, labels)),
    }
    return labels, scores


# Muat data & komputasi cached
df = load_dataset()
X_raw, X_clean, X_scaled, X_scaled_df, X_pca, pca_var, _, _ = prepare_scaled_data(df)
Z = compute_ward_linkage(X_scaled)
metrics_df = evaluate_hac_range(X_scaled)

best_sil_k = int(metrics_df.loc[metrics_df["Silhouette Score"].idxmax(), "Jumlah Cluster"])
best_dbi_k = int(metrics_df.loc[metrics_df["Davies-Bouldin Index"].idxmin(), "Jumlah Cluster"])
best_chi_k = int(metrics_df.loc[metrics_df["Calinski-Harabasz Index"].idxmax(), "Jumlah Cluster"])

# Sidebar control
st.sidebar.header("⚙️ Pengaturan HAC")
n_clusters = st.sidebar.slider(
    "Jumlah Cluster (Pemotongan Dendrogram)",
    min_value=2,
    max_value=9,
    value=best_sil_k,
    step=1,
    help=f"Nilai default = {best_sil_k} (Silhouette Score tertinggi pada notebook HAC).",
)

cut_distance = get_cut_distance(Z, n_clusters)
labels, selected_scores = run_hac(X_scaled, n_clusters)

df_cluster = df.copy()
df_cluster["Cluster"] = labels

cluster_profile = df_cluster.groupby("Cluster")[FEATURES].mean().round(2)
cluster_profile["Jumlah Data"] = df_cluster["Cluster"].value_counts().sort_index()

# Hero Banner
render_hero(
    title="🌳 Hierarchical Agglomerative Clustering (HAC)",
    subtitle=(
        "Pengelompokan hierarkis bottom-up dengan metode Ward linkage untuk meminimalkan "
        "peningkatan variansi di dalam setiap cluster nutrisi makanan Indonesia."
    ),
    badges=[
        f"Target Cluster: {n_clusters}",
        f"Cut Distance: {cut_distance:.3f}",
        "Ward Linkage · Truncated Dendrogram (p=30)",
    ],
)

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Jumlah Cluster", n_clusters)
m2.metric("Cut Distance (Ward)", f"{cut_distance:.3f}")
m3.metric("Silhouette Score ↑", f"{selected_scores['silhouette']:.4f}")
m4.metric("Davies-Bouldin Index ↓", f"{selected_scores['dbi']:.4f}")
m5.metric("Calinski-Harabasz Index ↑", f"{selected_scores['chi']:.2f}")

tab_prep, tab_dendro, tab_eval, tab_profile, tab_foods = st.tabs(
    [
        "1. Preprocessing & Scaling",
        "2. Dendrogram Ward Interaktif",
        "3. Evaluasi Metrik (2–9)",
        "4. Profil Nutrisi per Cluster",
        "5. Contoh Daftar Makanan",
    ]
)

# ---------------------------------------------------------
# TAB 1: Preprocessing & StandardScaler
# ---------------------------------------------------------
with tab_prep:
    st.subheader("Pemeriksaan Data & StandardScaler")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Pemeriksaan Missing Value & Tipe Data**")
        check_df = pd.DataFrame(
            {
                "Fitur": FEATURES,
                "Tipe Data": X_raw.dtypes.astype(str).values,
                "Missing Sebelum Imputasi": X_raw.isna().sum().values,
                "Missing Setelah Imputasi Median": X_clean.isna().sum().values,
            }
        )
        st.dataframe(check_df, width="stretch", hide_index=True)
        st.write(f"Jumlah baris duplikat pada 4 fitur nutrisi: **{int(X_raw.duplicated().sum())}** baris.")

    with c2:
        st.markdown("**5 Baris Pertama Setelah StandardScaler**")
        st.dataframe(X_scaled_df.head().round(4), width="stretch")

    st.info(
        "StandardScaler menyetarakan skala keempat fitur (mean ≈ 0, std ≈ 1) sehingga perhitungan "
        "jarak Ward linkage tidak didominasi oleh fitur dengan rentang nilai besar seperti `calories`."
    )

# ---------------------------------------------------------
# TAB 2: Dendrogram Ward Interaktif
# ---------------------------------------------------------
with tab_dendro:
    st.subheader(f"Dendrogram Ward Linkage — Pemotongan untuk {n_clusters} Cluster")
    st.write(
        "Dendrogram ditampilkan secara ringkas (`truncate_mode='lastp'`, `p=30`, `show_leaf_counts=True`). "
        "Geser slider **Jumlah Cluster (2–9)** di sidebar untuk mengubah posisi garis potong secara interaktif."
    )

    fig_den, ax = plt.subplots(figsize=(14, 6))
    dendrogram(
        Z,
        truncate_mode="lastp",
        p=30,
        show_leaf_counts=True,
        leaf_rotation=60,
        leaf_font_size=9,
        color_threshold=cut_distance,
        ax=ax,
    )
    ax.axhline(
        y=cut_distance,
        color="#E11D48",
        linestyle="--",
        linewidth=2.2,
        label=f"Cut distance = {cut_distance:.3f} ({n_clusters} cluster)",
    )
    ax.set_title(f"Dendrogram Agglomerative Clustering (Ward) — Target = {n_clusters} Cluster")
    ax.set_xlabel("Cluster / Observasi (angka dalam kurung = jumlah observasi)")
    ax.set_ylabel("Jarak (Ward)")
    ax.legend(loc="upper right")
    sns.despine(ax=ax)
    plt.tight_layout()
    st.pyplot(fig_den)
    plt.close(fig_den)

    st.markdown("**Referensi Jarak Potong (Cut Distance) untuk K=2 sampai K=9:**")
    cut_table = pd.DataFrame(
        [
            {"Jumlah Cluster": k, "Cut Distance (Ward)": round(get_cut_distance(Z, k), 3)}
            for k in range(2, 10)
        ]
    )
    st.dataframe(cut_table, width="stretch", hide_index=True)

# ---------------------------------------------------------
# TAB 3: Evaluasi Metrik (2..9)
# ---------------------------------------------------------
with tab_eval:
    st.subheader("Evaluasi Internal HAC (Jumlah Cluster 2 sampai 9)")

    r1, r2, r3 = st.columns(3)
    r1.metric("Terbaik — Silhouette (↑)", f"K = {best_sil_k}", f"{metrics_df['Silhouette Score'].max():.4f}")
    r2.metric("Terbaik — DBI (↓)", f"K = {best_dbi_k}", f"{metrics_df['Davies-Bouldin Index'].min():.4f}")
    r3.metric("Terbaik — CHI (↑)", f"K = {best_chi_k}", f"{metrics_df['Calinski-Harabasz Index'].max():.2f}")

    st.dataframe(metrics_df.round(4), width="stretch", hide_index=True)

    fig_ev, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    specs = [
        ("Silhouette Score", "Semakin tinggi semakin baik", PALETTE[0]),
        ("Davies-Bouldin Index", "Semakin rendah semakin baik", PALETTE[2]),
        ("Calinski-Harabasz Index", "Semakin tinggi semakin baik", PALETTE[1]),
    ]
    for ax, (col_name, desc, color) in zip(axes, specs):
        ax.plot(metrics_df["Jumlah Cluster"], metrics_df[col_name], marker="o", linewidth=2.3, color=color)
        ax.axvline(n_clusters, color="#E11D48", linestyle="--", alpha=0.8)
        ax.set_title(f"{col_name}\n({desc})")
        ax.set_xlabel("Jumlah Cluster")
        ax.set_ylabel(col_name)
        ax.set_xticks(metrics_df["Jumlah Cluster"])
        sns.despine(ax=ax)
    plt.tight_layout()
    st.pyplot(fig_ev)
    plt.close(fig_ev)

# ---------------------------------------------------------
# TAB 4: Profil Nutrisi per Cluster
# ---------------------------------------------------------
with tab_profile:
    st.subheader(f"Profil Rata-Rata Nutrisi per Cluster (K = {n_clusters})")
    st.dataframe(cluster_profile, width="stretch")

    g1, g2 = st.columns([3, 2])
    with g1:
        st.markdown("**Visualisasi PCA 2D Hasil HAC**")
        pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
        pca_df["Cluster"] = labels
        fig_pca, ax = plt.subplots(figsize=(8, 5))
        sns.scatterplot(
            data=pca_df,
            x="PC1",
            y="PC2",
            hue="Cluster",
            palette=PALETTE[:n_clusters],
            alpha=0.78,
            s=38,
            ax=ax,
        )
        ax.set_title(f"Sebaran Cluster HAC (K={n_clusters}) pada Ruang PCA 2D")
        ax.set_xlabel(f"PC1 ({pca_var[0] * 100:.2f}% variansi)")
        ax.set_ylabel(f"PC2 ({pca_var[1] * 100:.2f}% variansi)")
        ax.legend(title="Cluster")
        sns.despine(ax=ax)
        plt.tight_layout()
        st.pyplot(fig_pca)
        plt.close(fig_pca)

    with g2:
        st.markdown("**Jumlah Makanan per Cluster**")
        fig_cnt, ax = plt.subplots(figsize=(6, 5))
        bars = ax.bar(
            cluster_profile.index.astype(str),
            cluster_profile["Jumlah Data"].values,
            color=PALETTE[:n_clusters],
            width=0.58,
        )
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 10, f"{int(h)}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_title("Distribusi Anggota Cluster")
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Jumlah Data")
        sns.despine(ax=ax)
        plt.tight_layout()
        st.pyplot(fig_cnt)
        plt.close(fig_cnt)

    st.markdown("**Perbandingan Rata-Rata Nutrisi Antar Cluster (Z-score Relatif)**")
    profile_z = (cluster_profile[FEATURES] - X_clean[FEATURES].mean()) / X_clean[FEATURES].std(ddof=0)
    fig_hm, ax = plt.subplots(figsize=(9, 4.5))
    sns.heatmap(profile_z, annot=True, cmap="RdBu_r", center=0, fmt=".2f", linewidths=0.5, ax=ax)
    ax.set_title("Heatmap Profil Nutrisi HAC (Z-score Relatif)")
    ax.set_xlabel("Fitur Nutrisi")
    ax.set_ylabel("Cluster")
    plt.tight_layout()
    st.pyplot(fig_hm)
    plt.close(fig_hm)

# ---------------------------------------------------------
# TAB 5: Contoh Daftar Makanan per Cluster
# ---------------------------------------------------------
with tab_foods:
    st.subheader(f"Contoh Daftar Makanan/Minuman per Cluster (K = {n_clusters})")

    fc1, fc2, fc3 = st.columns([1, 2, 1])
    with fc1:
        selected_cluster = st.selectbox(
            "Pilih Cluster",
            options=["Semua Cluster"] + list(sorted(df_cluster["Cluster"].unique())),
        )
    with fc2:
        search_food = st.text_input("Cari nama makanan/minuman:", placeholder="Contoh: ayam, minyak, ikan, nasi...")
    with fc3:
        n_examples = st.number_input("Contoh per cluster (mode ringkas)", min_value=5, max_value=50, value=10, step=5)

    if selected_cluster == "Semua Cluster" and not search_food:
        for cid in sorted(df_cluster["Cluster"].unique()):
            subset = df_cluster.loc[df_cluster["Cluster"] == cid, ["name"] + FEATURES]
            with st.expander(
                f"Cluster {cid} — {len(subset)} makanan (menampilkan {min(len(subset), n_examples)} contoh)",
                expanded=(cid < 2),
            ):
                st.dataframe(subset.head(int(n_examples)), width="stretch", hide_index=True)
    else:
        filtered = df_cluster[["id", "name"] + FEATURES + ["Cluster"]].copy()
        if selected_cluster != "Semua Cluster":
            filtered = filtered[filtered["Cluster"] == selected_cluster]
        if search_food:
            filtered = filtered[filtered["name"].astype(str).str.contains(search_food, case=False, na=False)]
        st.write(f"Menampilkan **{len(filtered)}** makanan:")
        st.dataframe(filtered, width="stretch", hide_index=True)

render_footer()
