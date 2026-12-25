import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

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

st.set_page_config(
    page_title="K-Means — Pengelompokan Nutrisi",
    page_icon="📊",
    layout="wide",
)

configure_plot_style()
inject_custom_css()


@st.cache_data
def compute_experiments(X_scaled: np.ndarray) -> dict:
    exp_labels = {}
    for k in [2, 3, 5]:
        model = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=RANDOM_STATE)
        exp_labels[k] = model.fit_predict(X_scaled)
    return exp_labels


@st.cache_data
def compute_elbow_and_metrics(X_scaled: np.ndarray):
    elbow_rows = []
    metric_rows = []
    for k in range(1, 11):
        model = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(X_scaled)
        elbow_rows.append({"Jumlah Kelompok (K)": k, "Inertia": float(model.inertia_)})
        if 2 <= k <= 9:
            metric_rows.append(
                {
                    "Jumlah Kelompok (K)": k,
                    "Inertia": float(model.inertia_),
                    "Silhouette Score": float(silhouette_score(X_scaled, labels)),
                    "Davies-Bouldin Index": float(davies_bouldin_score(X_scaled, labels)),
                    "Calinski-Harabasz Index": float(calinski_harabasz_score(X_scaled, labels)),
                }
            )
    return pd.DataFrame(elbow_rows), pd.DataFrame(metric_rows)


@st.cache_data
def run_kmeans(X_scaled: np.ndarray, n_clusters: int):
    model = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=RANDOM_STATE)
    labels = model.fit_predict(X_scaled)
    scores = {
        "inertia": float(model.inertia_),
        "silhouette": float(silhouette_score(X_scaled, labels)),
        "dbi": float(davies_bouldin_score(X_scaled, labels)),
        "chi": float(calinski_harabasz_score(X_scaled, labels)),
    }
    return labels, scores, model.cluster_centers_


df = load_dataset()
X_raw, X_clean, X_scaled, X_scaled_df, X_pca, pca_var, scaler_mean, scaler_scale = prepare_scaled_data(df)
exp_labels = compute_experiments(X_scaled)
elbow_df, metrics_df = compute_elbow_and_metrics(X_scaled)

# Sidebar yang ringkas & ramah pengguna
st.sidebar.header("Pengaturan K-Means")
selected_k = st.sidebar.slider(
    "Jumlah Kelompok (K)",
    min_value=2,
    max_value=9,
    value=3,
    step=1,
    help="Default K = 3 karena paling seimbang dan mudah dipahami.",
)

final_labels, final_scores, cluster_centers = run_kmeans(X_scaled, selected_k)

results = df.copy()
results["Cluster"] = final_labels

cluster_profile = results.groupby("Cluster")[FEATURES].mean().round(2)
cluster_profile["Jumlah Makanan"] = results.groupby("Cluster").size()

render_hero(
    title="📊 Metode K-Means",
    subtitle=(
        "K-Means membagi 1.346 makanan ke dalam sejumlah kelompok (K) berdasarkan kemiripan "
        "kalori, protein, lemak, dan karbohidrat. Geser pilihan Jumlah Kelompok di sebelah kiri untuk melihat perubahannya."
    ),
    badges=[f"Jumlah Kelompok: {selected_k}", "Standarisasi: StandardScaler", "Model Utama: K = 3"],
)

# 4 KPI Utama (lega & mudah dimengerti)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Jumlah Kelompok (K)", selected_k)
m2.metric(
    "Kualitas Pemisahan (Silhouette)",
    f"{final_scores['silhouette']:.3f}",
    help="Rentang -1 sampai 1. Semakin mendekati 1, kelompok semakin terpisah rapi.",
)
m3.metric(
    "Kemiripan Antar Kelompok (DBI)",
    f"{final_scores['dbi']:.3f}",
    help="Semakin kecil nilainya, semakin baik karena kelompok tidak saling tumpang tindih.",
)
m4.metric(
    "Kepadatan Kelompok (CHI)",
    f"{final_scores['chi']:.1f}",
    help="Semakin tinggi nilainya, semakin kompak anggota di dalam tiap kelompok.",
)

render_note(
    f"<strong>Ringkasan singkat:</strong> Dengan <strong>K = {selected_k}</strong>, seluruh 1.346 makanan dibagi "
    "ke dalam kelompok berdasarkan rata-rata kandungan gizinya. Pada pilihan default <strong>K = 3</strong>, "
    "makanan terbagi jelas menjadi kelompok <em>rendah kalori</em>, <em>tinggi karbohidrat</em>, dan "
    "<em>tinggi protein &amp; lemak</em>."
)

tab_hasil, tab_prediksi, tab_evaluasi, tab_data = st.tabs(
    [
        "1. Hasil & Profil Kelompok",
        "2. Cari & Prediksi Makanan",
        "3. Evaluasi Jumlah Kelompok (K)",
        "4. Pemeriksaan Data Awal",
    ]
)

# ---------------------------------------------------------
# TAB 1: Hasil & Profil Kelompok (paling penting untuk user)
# ---------------------------------------------------------
with tab_hasil:
    st.subheader(f"Rata-rata Kandungan Gizi Tiap Kelompok (K = {selected_k})")
    st.dataframe(
        cluster_profile.rename(columns=FEATURE_LABELS),
        width="stretch",
    )

    col_left, col_right = st.columns([3, 2])
    with col_left:
        st.markdown("**Peta Sebaran Kelompok (PCA 2D)**")
        pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
        pca_df["Kelompok"] = [f"Cluster {c}" for c in final_labels]
        fig_pca, ax = plt.subplots(figsize=(7.5, 4.8))
        sns.scatterplot(
            data=pca_df,
            x="PC1",
            y="PC2",
            hue="Kelompok",
            palette=PALETTE[:selected_k],
            alpha=0.72,
            s=36,
            ax=ax,
        )
        ax.set_xlabel(f"Komponen Utama 1 ({pca_var[0] * 100:.1f}%)")
        ax.set_ylabel(f"Komponen Utama 2 ({pca_var[1] * 100:.1f}%)")
        ax.set_title(f"Sebaran {selected_k} Kelompok Makanan")
        ax.legend(title="", frameon=True)
        sns.despine(ax=ax)
        plt.tight_layout()
        st.pyplot(fig_pca)
        plt.close(fig_pca)

    with col_right:
        st.markdown("**Jumlah Makanan di Tiap Kelompok**")
        counts = results["Cluster"].value_counts().sort_index()
        fig_bar, ax = plt.subplots(figsize=(5.5, 4.8))
        bars = ax.bar([f"Cluster {i}" for i in counts.index], counts.values, color=PALETTE[: len(counts)], width=0.55)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 12, f"{int(h)}", ha="center", va="bottom", fontsize=9.5)
        ax.set_ylabel("Jumlah Makanan")
        ax.set_title("Anggota per Kelompok")
        sns.despine(ax=ax)
        plt.tight_layout()
        st.pyplot(fig_bar)
        plt.close(fig_bar)

    with st.expander("Lihat Grafik Scatter 2 Fitur & Heatmap Perbandingan Gizi"):
        sc_x, sc_y = st.columns(2)
        feat_x = sc_x.selectbox("Sumbu Mendatar (X)", FEATURES, index=0, format_func=lambda f: FEATURE_LABELS[f])
        feat_y = sc_y.selectbox("Sumbu Tegak (Y)", FEATURES, index=3, format_func=lambda f: FEATURE_LABELS[f])

        g1, g2 = st.columns(2)
        with g1:
            fig_sc, ax = plt.subplots(figsize=(6.8, 4.5))
            sns.scatterplot(
                data=results,
                x=feat_x,
                y=feat_y,
                hue="Cluster",
                palette=PALETTE[:selected_k],
                alpha=0.72,
                s=34,
                ax=ax,
            )
            ax.set_xlabel(FEATURE_LABELS[feat_x])
            ax.set_ylabel(FEATURE_LABELS[feat_y])
            ax.set_title(f"{FEATURE_LABELS[feat_x]} vs {FEATURE_LABELS[feat_y]}")
            sns.despine(ax=ax)
            plt.tight_layout()
            st.pyplot(fig_sc)
            plt.close(fig_sc)

        with g2:
            profile_z = (cluster_profile[FEATURES] - X_clean[FEATURES].mean()) / X_clean[FEATURES].std(ddof=0)
            profile_z = profile_z.rename(columns=FEATURE_LABELS)
            fig_hm, ax = plt.subplots(figsize=(6.8, 4.5))
            sns.heatmap(profile_z, annot=True, cmap="RdBu_r", center=0, fmt=".2f", linewidths=0.5, ax=ax)
            ax.set_title("Perbandingan Relatif (Merah = Lebih Tinggi)")
            ax.set_ylabel("Cluster")
            plt.tight_layout()
            st.pyplot(fig_hm)
            plt.close(fig_hm)

# ---------------------------------------------------------
# TAB 2: Cari & Prediksi Makanan
# ---------------------------------------------------------
with tab_prediksi:
    st.subheader(f"Coba Prediksi Kelompok Makanan Baru (K = {selected_k})")
    st.caption("Masukkan nilai gizi per 100 gram untuk mengetahui makanan tersebut paling mirip dengan kelompok mana.")

    with st.form("kmeans_prediction_form"):
        ic1, ic2, ic3, ic4 = st.columns(4)
        in_cal = ic1.number_input("Kalori (kkal)", min_value=0.0, value=150.0, step=10.0)
        in_pro = ic2.number_input("Protein (g)", min_value=0.0, value=8.0, step=1.0)
        in_fat = ic3.number_input("Lemak (g)", min_value=0.0, value=5.0, step=1.0)
        in_carb = ic4.number_input("Karbohidrat (g)", min_value=0.0, value=20.0, step=1.0)
        submitted = st.form_submit_button("Cek Kelompok", type="primary")

    if submitted:
        input_vec = np.array([in_cal, in_pro, in_fat, in_carb], dtype=float)
        input_scaled = (input_vec - scaler_mean) / scaler_scale
        pred_cluster = int(np.argmin(np.linalg.norm(cluster_centers - input_scaled, axis=1)))
        st.success(f"Makanan dengan kandungan gizi tersebut masuk ke **Cluster {pred_cluster}**.")
        st.dataframe(cluster_profile.loc[[pred_cluster]].rename(columns=FEATURE_LABELS), width="stretch")

    st.divider()
    st.subheader("Daftar Makanan di Tiap Kelompok")
    f1, f2 = st.columns([1, 2])
    chosen_cluster = f1.selectbox("Filter Kelompok", ["Semua"] + [f"Cluster {c}" for c in sorted(results["Cluster"].unique())])
    search_name = f2.text_input("Cari nama makanan:", placeholder="Contoh: ayam, nasi, tempe...")

    view_df = results[["name"] + FEATURES + ["Cluster"]].copy()
    if chosen_cluster != "Semua":
        cid = int(chosen_cluster.replace("Cluster ", ""))
        view_df = view_df[view_df["Cluster"] == cid]
    if search_name:
        view_df = view_df[view_df["name"].astype(str).str.contains(search_name, case=False, na=False)]

    view_df = view_df.rename(columns={"name": "Nama Makanan", **FEATURE_LABELS})
    st.caption(f"Menampilkan {len(view_df)} makanan:")
    st.dataframe(view_df, width="stretch", hide_index=True)

# ---------------------------------------------------------
# TAB 3: Evaluasi Jumlah Kelompok (Elbow, K=2/3/5, Metrik 2..9)
# ---------------------------------------------------------
with tab_evaluasi:
    st.subheader("Menentukan Jumlah Kelompok Terbaik (K = 2 sampai 9)")
    st.caption(
        "Grafik Elbow membantu melihat titik siku saat penambahan kelompok tidak lagi memberi penurunan error yang besar. "
        "Garis putus-putus merah menandai nilai K yang sedang Anda pilih."
    )

    ev1, ev2 = st.columns(2)
    with ev1:
        fig_elbow, ax = plt.subplots(figsize=(6.8, 4.2))
        ax.plot(elbow_df["Jumlah Kelompok (K)"], elbow_df["Inertia"], marker="o", linewidth=2.2, color=PALETTE[0])
        ax.axvline(selected_k, color="#E11D48", linestyle="--", label=f"K terpilih = {selected_k}")
        ax.set_xticks(list(range(1, 11)))
        ax.set_xlabel("Jumlah Kelompok (K)")
        ax.set_ylabel("Inertia (Total Jarak Kuadrat)")
        ax.set_title("Metode Elbow")
        ax.legend()
        sns.despine(ax=ax)
        plt.tight_layout()
        st.pyplot(fig_elbow)
        plt.close(fig_elbow)

    with ev2:
        fig_sil, ax = plt.subplots(figsize=(6.8, 4.2))
        ax.plot(metrics_df["Jumlah Kelompok (K)"], metrics_df["Silhouette Score"], marker="o", linewidth=2.2, color=PALETTE[1])
        ax.axvline(selected_k, color="#E11D48", linestyle="--", label=f"K terpilih = {selected_k}")
        ax.set_xticks(metrics_df["Jumlah Kelompok (K)"])
        ax.set_xlabel("Jumlah Kelompok (K)")
        ax.set_ylabel("Silhouette Score")
        ax.set_title("Skor Pemisahan (Silhouette — Makin Tinggi Makin Baik)")
        ax.legend()
        sns.despine(ax=ax)
        plt.tight_layout()
        st.pyplot(fig_sil)
        plt.close(fig_sil)

    with st.expander("Lihat Tabel Lengkap Evaluasi (Silhouette, DBI, CHI) & Eksperimen K=2, 3, 5"):
        st.dataframe(metrics_df.round(4), width="stretch", hide_index=True)

        fig_exp, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        for ax, k in zip(axes, [2, 3, 5]):
            sns.scatterplot(
                x=X_clean["calories"],
                y=X_clean["carbohydrate"],
                hue=exp_labels[k],
                palette=PALETTE[:k],
                alpha=0.7,
                s=24,
                ax=ax,
                legend=False,
            )
            ax.set_title(f"Eksperimen K = {k}")
            ax.set_xlabel("Kalori (kkal)")
            ax.set_ylabel("Karbohidrat (g)")
            sns.despine(ax=ax)
        plt.tight_layout()
        st.pyplot(fig_exp)
        plt.close(fig_exp)

# ---------------------------------------------------------
# TAB 4: Pemeriksaan Data Awal (rapi dalam expander)
# ---------------------------------------------------------
with tab_data:
    st.subheader("Ringkasan Pemeriksaan Data & Standarisasi")
    d1, d2, d3 = st.columns(3)
    d1.metric("Data Kosong", int(X_raw.isna().sum().sum()))
    d2.metric("Duplikasi Nilai Gizi", int(X_raw.duplicated().sum()))
    d3.metric("Data Digunakan", f"{len(X_clean):,} makanan")

    render_note(
        "<strong>Keputusan Pengolahan Data:</strong> Tidak ada data kosong pada fitur gizi. "
        "Nilai nol (misalnya minyak tidak mengandung karbohidrat) dan nilai ekstrem tetap dipertahankan "
        "karena mencerminkan bahan makanan asli. Sebelum dihitung, keempat fitur disetarakan skalanya dengan <code>StandardScaler</code>."
    )

    with st.expander("Lihat Detail Nilai Nol, Skewness, & Outlier (IQR)"):
        t1, t2 = st.columns(2)
        with t1:
            zero_df = (X_raw == 0).sum().to_frame("Jumlah Nilai Nol")
            zero_df["Persentase (%)"] = (zero_df["Jumlah Nilai Nol"] / len(X_raw) * 100).round(2)
            zero_df["Skewness"] = X_raw.skew().round(3)
            st.dataframe(zero_df.rename(index=FEATURE_LABELS), width="stretch")
        with t2:
            outlier_rows = []
            for col in FEATURES:
                q1, q3 = X_raw[col].quantile(0.25), X_raw[col].quantile(0.75)
                iqr = q3 - q1
                cnt = int(((X_raw[col] < q1 - 1.5 * iqr) | (X_raw[col] > q3 + 1.5 * iqr)).sum())
                outlier_rows.append(
                    {
                        "Fitur": FEATURE_LABELS[col],
                        "Batas Atas IQR": round(q3 + 1.5 * iqr, 2),
                        "Jumlah Outlier": cnt,
                        "Persentase (%)": round(cnt / len(X_raw) * 100, 2),
                    }
                )
            st.dataframe(pd.DataFrame(outlier_rows), width="stretch", hide_index=True)

    with st.expander("Lihat Contoh Data Setelah StandardScaler"):
        st.dataframe(X_scaled_df.head().round(4), width="stretch")

render_footer()
