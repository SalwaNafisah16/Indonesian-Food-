from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="K-Means Clustering — Nutrisi Indonesia",
    page_icon="📊",
    layout="wide",
)

FEATURES = ["calories", "proteins", "fat", "carbohydrate"]
RANDOM_STATE = 42
sns.set_theme(style="whitegrid")


def resolve_data_path() -> Path:
    relative_path = Path("data/nutrition.csv")
    if relative_path.exists():
        return relative_path
    return Path(__file__).resolve().parent.parent / "data" / "nutrition.csv"


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(resolve_data_path())
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


@st.cache_data
def preprocess_and_scale(df: pd.DataFrame):
    X_raw = df[FEATURES].copy()
    X_clean = X_raw.fillna(X_raw.median())
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)
    X_scaled_df = pd.DataFrame(X_scaled, columns=FEATURES, index=X_clean.index)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    pca_var = pca.explained_variance_ratio_
    return X_raw, X_clean, X_scaled, X_scaled_df, X_pca, pca_var, scaler.mean_, scaler.scale_


@st.cache_data
def compute_experiments(X_scaled: np.ndarray) -> dict:
    exp_labels = {}
    for k in [2, 3, 5]:
        model = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=10,
            random_state=RANDOM_STATE,
        )
        exp_labels[k] = model.fit_predict(X_scaled)
    return exp_labels


@st.cache_data
def compute_elbow_and_metrics(X_scaled: np.ndarray):
    elbow_rows = []
    metric_rows = []
    for k in range(1, 11):
        model = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=10,
            random_state=RANDOM_STATE,
        )
        labels = model.fit_predict(X_scaled)
        elbow_rows.append({"K": k, "Inertia": float(model.inertia_)})
        if 2 <= k <= 9:
            metric_rows.append(
                {
                    "K": k,
                    "Inertia": float(model.inertia_),
                    "Silhouette Score": float(silhouette_score(X_scaled, labels)),
                    "Davies-Bouldin Index": float(davies_bouldin_score(X_scaled, labels)),
                    "Calinski-Harabasz Index": float(calinski_harabasz_score(X_scaled, labels)),
                }
            )
    return pd.DataFrame(elbow_rows), pd.DataFrame(metric_rows)


@st.cache_data
def run_kmeans(X_scaled: np.ndarray, n_clusters: int):
    model = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=10,
        random_state=RANDOM_STATE,
    )
    labels = model.fit_predict(X_scaled)
    scores = {
        "inertia": float(model.inertia_),
        "silhouette": float(silhouette_score(X_scaled, labels)),
        "dbi": float(davies_bouldin_score(X_scaled, labels)),
        "chi": float(calinski_harabasz_score(X_scaled, labels)),
    }
    return labels, scores, model.cluster_centers_


# Muat data & komputasi dasar
df = load_data()
X_raw, X_clean, X_scaled, X_scaled_df, X_pca, pca_var, scaler_mean, scaler_scale = preprocess_and_scale(df)
exp_labels = compute_experiments(X_scaled)
elbow_df, metrics_df = compute_elbow_and_metrics(X_scaled)

# Sidebar controls
st.sidebar.header("⚙️ Pengaturan K-Means")
selected_k = st.sidebar.slider(
    "Pilih Jumlah Cluster (K)",
    min_value=2,
    max_value=9,
    value=3,
    step=1,
    help="Nilai default K=3 sesuai pilihan model final pada notebook K-Means.",
)
scatter_x = st.sidebar.selectbox("Sumbu X Scatter Fitur", FEATURES, index=0)
scatter_y = st.sidebar.selectbox("Sumbu Y Scatter Fitur", FEATURES, index=3)

final_labels, final_scores, cluster_centers = run_kmeans(X_scaled, selected_k)

results = df.copy()
results["Cluster"] = final_labels

cluster_profile = results.groupby("Cluster")[FEATURES].mean()
cluster_profile["Jumlah Data"] = results.groupby("Cluster").size()

# Header
st.title("📊 K-Means Clustering — Nutrisi Makanan Indonesia")
st.caption(
    "Implementasi K-Means (`init='k-means++'`, `n_init=10`, `random_state=42`) "
    "menggunakan empat fitur nutrisi terstandarisasi."
)

# Ringkasan Metrik untuk K Terpilih
k1, k2, k3, k4 = st.columns(4)
k1.metric("Jumlah Cluster (K)", selected_k)
k2.metric("Silhouette Score", f"{final_scores['silhouette']:.4f}")
k3.metric("Davies-Bouldin Index", f"{final_scores['dbi']:.4f}")
k4.metric("Calinski-Harabasz Index", f"{final_scores['chi']:.2f}")

tab_eda, tab_exp, tab_eval, tab_final, tab_predict = st.tabs(
    [
        "1. Pemeriksaan Data & Scaling",
        "2. Eksperimen K=2/3/5 & Elbow",
        "3. Evaluasi Internal (K=2..9)",
        "4. Visualisasi & Profil Cluster",
        "5. Eksplorasi & Prediksi Nutrisi",
    ]
)

# ---------------------------------------------------------
# TAB 1: Pemeriksaan Data & StandardScaler
# ---------------------------------------------------------
with tab_eda:
    st.subheader("Pemeriksaan Kualitas Data")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Missing Value per Fitur**")
        mv_df = X_raw.isna().sum().to_frame("Jumlah Missing Value")
        st.dataframe(mv_df, width="stretch")
    with c2:
        st.markdown("**Pemeriksaan Duplikasi**")
        dup_df = pd.DataFrame(
            {
                "Pemeriksaan": ["Duplikasi pada 4 Fitur Nutrisi", "Duplikasi pada Seluruh Kolom"],
                "Jumlah Baris": [int(X_raw.duplicated().sum()), int(df.duplicated().sum())],
            }
        )
        st.dataframe(dup_df, width="stretch", hide_index=True)
    with c3:
        st.markdown("**Pemeriksaan Nilai Nol**")
        zero_df = (X_raw == 0).sum().to_frame("Jumlah Nilai Nol")
        zero_df["Persentase (%)"] = (zero_df["Jumlah Nilai Nol"] / len(X_raw) * 100).round(2)
        st.dataframe(zero_df, width="stretch")

    st.markdown("### Distribusi Fitur & Skewness")
    col_hist, col_skew = st.columns([3, 1])
    with col_hist:
        fig_hist, axes = plt.subplots(2, 2, figsize=(11, 7))
        for col, ax in zip(FEATURES, axes.flatten()):
            sns.histplot(X_raw[col].dropna(), kde=True, ax=ax, color="#1f77b4")
            ax.set_title(f"Distribusi {col}")
            ax.set_xlabel(col)
        plt.tight_layout()
        st.pyplot(fig_hist)
        plt.close(fig_hist)
    with col_skew:
        st.markdown("**Nilai Skewness**")
        skew_df = X_raw.skew().to_frame("Skewness").round(3)
        st.dataframe(skew_df, width="stretch")
        st.caption(
            "Distribusi menceng ke kanan (*right-skewed*) menunjukkan adanya bahan pangan "
            "dengan kandungan nutrisi jauh lebih tinggi dari mayoritas data."
        )

    st.markdown("### Analisis Outlier (Boxplot & IQR)")
    fig_box, axes = plt.subplots(2, 2, figsize=(12, 6))
    for col, ax in zip(FEATURES, axes.flatten()):
        sns.boxplot(x=X_raw[col], ax=ax, color="#ff7f0e")
        ax.set_title(f"Boxplot {col}")
    plt.tight_layout()
    st.pyplot(fig_box)
    plt.close(fig_box)

    outlier_rows = []
    for col in FEATURES:
        q1 = X_raw[col].quantile(0.25)
        q3 = X_raw[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = int(((X_raw[col] < lower) | (X_raw[col] > upper)).sum())
        outlier_rows.append(
            {
                "Fitur": col,
                "Q1": q1,
                "Q3": q3,
                "IQR": iqr,
                "Batas Bawah": lower,
                "Batas Atas": upper,
                "Jumlah Outlier": count,
                "Persentase Outlier (%)": count / len(X_raw) * 100,
            }
        )
    st.dataframe(pd.DataFrame(outlier_rows).round(3), width="stretch", hide_index=True)

    st.info(
        "**Keputusan Preprocessing:** Missing value (jika ada) diimputasi menggunakan median fitur. "
        "Nilai nol dan observasi outlier **dipertahankan** karena merepresentasikan bahan pangan nyata "
        "(seperti minyak/lemak murni, daging kering, atau camilan tinggi karbohidrat)."
    )

    st.markdown("### Standardisasi Fitur (`StandardScaler`)")
    sc1, sc2 = st.columns([2, 1])
    with sc1:
        st.markdown("**5 Baris Pertama Setelah Scaling**")
        st.dataframe(X_scaled_df.head().round(4), width="stretch")
    with sc2:
        st.markdown("**Verifikasi Scaling**")
        scaling_check = pd.DataFrame(
            {
                "Mean": X_scaled_df.mean(),
                "Std (ddof=0)": X_scaled_df.std(ddof=0),
            }
        ).round(4)
        st.dataframe(scaling_check, width="stretch")

# ---------------------------------------------------------
# TAB 2: Eksperimen K=2, 3, 5 & Elbow Method
# ---------------------------------------------------------
with tab_exp:
    st.subheader("Eksperimen Awal K-Means (K=2, K=3, K=5)")

    fig_exp, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, k in zip(axes, [2, 3, 5]):
        ax.scatter(
            X_clean["calories"],
            X_clean["carbohydrate"],
            c=exp_labels[k],
            cmap="viridis",
            alpha=0.65,
            s=22,
        )
        ax.set_title(f"K-Means (K={k})")
        ax.set_xlabel("Calories")
        ax.set_ylabel("Carbohydrate")
    plt.tight_layout()
    st.pyplot(fig_exp)
    plt.close(fig_exp)

    ec1, ec2, ec3 = st.columns(3)
    for col_box, k in zip([ec1, ec2, ec3], [2, 3, 5]):
        with col_box:
            st.markdown(f"**Jumlah Anggota (K={k})**")
            cnt_df = pd.Series(exp_labels[k], name="Cluster").value_counts().sort_index().to_frame("Jumlah Data")
            st.dataframe(cnt_df, width="stretch")

    st.divider()
    st.subheader("Elbow Method (K=1 sampai K=10)")

    el1, el2 = st.columns([2, 1])
    with el1:
        fig_elbow, ax = plt.subplots(figsize=(9, 4.8))
        ax.plot(elbow_df["K"], elbow_df["Inertia"], marker="o", linewidth=2)
        ax.axvline(selected_k, color="red", linestyle="--", alpha=0.8, label=f"K terpilih = {selected_k}")
        ax.set_xticks(list(range(1, 11)))
        ax.set_xlabel("Jumlah Cluster (K)")
        ax.set_ylabel("Inertia (WCSS)")
        ax.set_title("Elbow Method — K-Means Nutrisi")
        ax.legend()
        ax.grid(True, alpha=0.35)
        plt.tight_layout()
        st.pyplot(fig_elbow)
        plt.close(fig_elbow)
    with el2:
        st.dataframe(elbow_df.round(2), width="stretch", hide_index=True)

# ---------------------------------------------------------
# TAB 3: Evaluasi Internal (K=2..9)
# ---------------------------------------------------------
with tab_eval:
    st.subheader("Evaluasi Internal Clustering (K=2 sampai K=9)")

    best_sil_k = int(metrics_df.loc[metrics_df["Silhouette Score"].idxmax(), "K"])
    best_dbi_k = int(metrics_df.loc[metrics_df["Davies-Bouldin Index"].idxmin(), "K"])
    best_chi_k = int(metrics_df.loc[metrics_df["Calinski-Harabasz Index"].idxmax(), "K"])

    r1, r2, r3 = st.columns(3)
    r1.metric("K Terbaik (Silhouette ↑)", f"K = {best_sil_k}", f"{metrics_df['Silhouette Score'].max():.4f}")
    r2.metric("K Terbaik (DBI ↓)", f"K = {best_dbi_k}", f"{metrics_df['Davies-Bouldin Index'].min():.4f}")
    r3.metric("K Terbaik (CHI ↑)", f"K = {best_chi_k}", f"{metrics_df['Calinski-Harabasz Index'].max():.2f}")

    st.dataframe(metrics_df.round(4), width="stretch", hide_index=True)

    fig_met, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    metric_specs = [
        ("Silhouette Score", "Semakin tinggi semakin baik"),
        ("Davies-Bouldin Index", "Semakin rendah semakin baik"),
        ("Calinski-Harabasz Index", "Semakin tinggi semakin baik"),
    ]
    for ax, (col_name, subtitle) in zip(axes, metric_specs):
        ax.plot(metrics_df["K"], metrics_df[col_name], marker="o", linewidth=2)
        ax.axvline(selected_k, color="red", linestyle="--", alpha=0.75)
        ax.set_title(f"{col_name}\n({subtitle})")
        ax.set_xlabel("K")
        ax.set_ylabel(col_name)
        ax.set_xticks(metrics_df["K"])
        ax.grid(True, alpha=0.35)
    plt.tight_layout()
    st.pyplot(fig_met)
    plt.close(fig_met)

    st.caption(
        "Pada notebook sumber, **K=3** dipilih sebagai pilihan default karena menyeimbangkan "
        "kesederhanaan segmentasi, keterbacaan profil nutrisi, dan menghindari pembentukan cluster yang sangat kecil "
        "akibat observasi ekstrem. Anda dapat mengubah nilai **K** melalui slider di sidebar untuk mengeksplorasi seluruh rentang K=2..9."
    )

# ---------------------------------------------------------
# TAB 4: Visualisasi & Profil Cluster (K Terpilih)
# ---------------------------------------------------------
with tab_final:
    st.subheader(f"Visualisasi Hasil Clustering (K = {selected_k})")

    v1, v2 = st.columns(2)
    with v1:
        st.markdown(f"**Scatter Plot 2 Fitur ({scatter_x} vs {scatter_y})**")
        fig_sc, ax = plt.subplots(figsize=(7.5, 5.5))
        sns.scatterplot(
            data=results,
            x=scatter_x,
            y=scatter_y,
            hue="Cluster",
            palette="viridis",
            alpha=0.72,
            s=38,
            ax=ax,
        )
        ax.set_title(f"K-Means (K={selected_k}): {scatter_x} vs {scatter_y}")
        ax.legend(title="Cluster")
        plt.tight_layout()
        st.pyplot(fig_sc)
        plt.close(fig_sc)

    with v2:
        st.markdown("**Visualisasi PCA 2 Dimensi**")
        pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
        pca_df["Cluster"] = final_labels
        fig_pca, ax = plt.subplots(figsize=(7.5, 5.5))
        sns.scatterplot(
            data=pca_df,
            x="PC1",
            y="PC2",
            hue="Cluster",
            palette="viridis",
            alpha=0.72,
            s=38,
            ax=ax,
        )
        ax.set_title(f"Visualisasi PCA K-Means (K={selected_k})")
        ax.set_xlabel(f"PC1 ({pca_var[0] * 100:.2f}% variansi)")
        ax.set_ylabel(f"PC2 ({pca_var[1] * 100:.2f}% variansi)")
        ax.legend(title="Cluster")
        plt.tight_layout()
        st.pyplot(fig_pca)
        plt.close(fig_pca)
        st.caption(
            f"Total variansi yang dijelaskan dua komponen PCA: **{(pca_var.sum() * 100):.2f}%**. "
            "PCA hanya digunakan untuk visualisasi; clustering tetap menggunakan seluruh 4 fitur terstandarisasi."
        )

    st.divider()
    st.subheader(f"Profil Rata-Rata Nutrisi per Cluster (K = {selected_k})")
    st.dataframe(cluster_profile.round(2), width="stretch")

    with st.expander("Lihat Peringkat Dominansi Fitur per Cluster"):
        rank_df = cluster_profile[FEATURES].copy()
        for feat in FEATURES:
            rank_df[f"{feat}_rank"] = rank_df[feat].rank(ascending=False, method="min").astype(int)
        st.dataframe(rank_df.round(2), width="stretch")

    p1, p2 = st.columns([3, 2])
    with p1:
        st.markdown("**Heatmap Profil Nutrisi per Cluster (Z-score Relatif)**")
        profile_z = (cluster_profile[FEATURES] - X_clean[FEATURES].mean()) / X_clean[FEATURES].std(ddof=0)
        fig_hm, ax = plt.subplots(figsize=(8, 4.5))
        sns.heatmap(profile_z, annot=True, cmap="coolwarm", center=0, fmt=".2f", ax=ax)
        ax.set_title("Heatmap Profil Nutrisi (Z-score Relatif)")
        ax.set_xlabel("Fitur Nutrisi")
        ax.set_ylabel("Cluster")
        plt.tight_layout()
        st.pyplot(fig_hm)
        plt.close(fig_hm)

    with p2:
        st.markdown("**Jumlah Anggota per Cluster**")
        fig_bar, ax = plt.subplots(figsize=(6, 4.5))
        counts = results["Cluster"].value_counts().sort_index()
        counts.plot(kind="bar", ax=ax, color="#2a9d8f")
        ax.set_title("Jumlah Makanan/Minuman per Cluster")
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Jumlah Data")
        ax.set_xticklabels(counts.index, rotation=0)
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig_bar)
        plt.close(fig_bar)

# ---------------------------------------------------------
# TAB 5: Eksplorasi Anggota & Prediksi Nutrisi
# ---------------------------------------------------------
with tab_predict:
    st.subheader("Daftar Makanan/Minuman per Cluster")

    f1, f2 = st.columns([1, 2])
    with f1:
        chosen_cluster = st.selectbox(
            "Filter Cluster",
            options=["Semua"] + list(sorted(results["Cluster"].unique())),
            index=0,
        )
    with f2:
        search_name = st.text_input("Cari nama makanan/minuman", placeholder="Ketik kata kunci nama makanan...")

    view_df = results[["id", "name"] + FEATURES + ["Cluster"]].copy()
    if chosen_cluster != "Semua":
        view_df = view_df[view_df["Cluster"] == chosen_cluster]
    if search_name:
        view_df = view_df[view_df["name"].astype(str).str.contains(search_name, case=False, na=False)]

    st.write(f"Menampilkan **{len(view_df)}** data:")
    st.dataframe(view_df, width="stretch", hide_index=True)

    st.divider()
    st.subheader(f"Prediksi Cluster dari Input Nutrisi (Model K = {selected_k})")
    with st.form("kmeans_prediction_form"):
        ic1, ic2, ic3, ic4 = st.columns(4)
        in_cal = ic1.number_input("Kalori (kkal)", min_value=0.0, value=150.0, step=10.0)
        in_pro = ic2.number_input("Protein (g)", min_value=0.0, value=8.0, step=1.0)
        in_fat = ic3.number_input("Lemak (g)", min_value=0.0, value=5.0, step=1.0)
        in_carb = ic4.number_input("Karbohidrat (g)", min_value=0.0, value=20.0, step=1.0)
        submitted = st.form_submit_button("Prediksi Cluster", type="primary")

    if submitted:
        input_vec = np.array([in_cal, in_pro, in_fat, in_carb], dtype=float)
        input_scaled = (input_vec - scaler_mean) / scaler_scale
        distances = np.linalg.norm(cluster_centers - input_scaled, axis=1)
        pred_cluster = int(np.argmin(distances))
        st.success(f"Makanan/minuman dengan komposisi tersebut diprediksi masuk ke **Cluster {pred_cluster}**.")
        st.markdown("**Profil rata-rata cluster tujuan:**")
        st.dataframe(cluster_profile.loc[[pred_cluster]].round(2), width="stretch")
        st.caption(
            "Hasil prediksi merupakan pengelompokan berdasarkan jarak Euclidean ke centroid K-Means, "
            "bukan penilaian medis atau rekomendasi diet."
        )
