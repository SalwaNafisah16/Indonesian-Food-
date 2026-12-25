from pathlib import Path
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.cluster import DBSCAN
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.model_selection import ParameterGrid, ParameterSampler
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

try:
    from hdbscan.validity import validity_index
    HAS_HDBSCAN = True
except ImportError:
    validity_index = None
    HAS_HDBSCAN = False

st.set_page_config(
    page_title="DBSCAN + HPO — Nutrisi Indonesia",
    page_icon="🔍",
    layout="wide",
)

FEATURES = ["calories", "proteins", "fat", "carbohydrate"]
PARAM_SPACE = {
    "eps": [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50],
    "min_samples": [4, 5, 6],
}
N_ITER_RANDOM = 8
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
    X = df[FEATURES].copy()
    X_clean = X.fillna(X.median(numeric_only=True))
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)
    X_scaled_df = pd.DataFrame(X_scaled, columns=FEATURES, index=X_clean.index)
    return X_clean, X_scaled, X_scaled_df


@st.cache_data
def compute_k_distances(X_scaled: np.ndarray, min_samples: int) -> np.ndarray:
    neighbors = NearestNeighbors(n_neighbors=min_samples)
    neighbors_fit = neighbors.fit(X_scaled)
    distances, _ = neighbors_fit.kneighbors(X_scaled)
    return np.sort(distances[:, -1])


def evaluate_dbscan_single(X_scaled: np.ndarray, eps: float, min_samples: int):
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X_scaled)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int(np.sum(labels == -1))
    pct_noise = float(n_noise / len(labels) * 100.0)

    silhouette = np.nan
    dbi = np.nan
    chi = np.nan
    dbcv = np.nan

    mask = labels != -1
    X_non_noise = X_scaled[mask]
    labels_non_noise = labels[mask]

    if len(np.unique(labels_non_noise)) >= 2:
        silhouette = float(silhouette_score(X_non_noise, labels_non_noise))
        dbi = float(davies_bouldin_score(X_non_noise, labels_non_noise))
        chi = float(calinski_harabasz_score(X_non_noise, labels_non_noise))

        if HAS_HDBSCAN:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    dbcv = float(
                        validity_index(
                            X_scaled.astype(np.float64),
                            labels.astype(int),
                        )
                    )
            except Exception:
                dbcv = np.nan

    metrics = {
        "eps": float(eps),
        "min_samples": int(min_samples),
        "Jumlah Cluster": int(n_clusters),
        "Jumlah Noise": n_noise,
        "% Noise": pct_noise,
        "Silhouette": silhouette,
        "DBI": dbi,
        "CHI": chi,
        "DBCV": dbcv,
    }
    return labels, metrics


@st.cache_data
def run_dbscan_cached(X_scaled: np.ndarray, eps: float, min_samples: int):
    return evaluate_dbscan_single(X_scaled, eps, min_samples)


@st.cache_data
def run_hpo_experiments(X_scaled: np.ndarray, has_hdbscan_flag: bool):
    # Manual tuning (nested loop seperti di notebook)
    manual_rows = []
    start_manual = time.perf_counter()
    for eps in PARAM_SPACE["eps"]:
        for ms in PARAM_SPACE["min_samples"]:
            _, res = evaluate_dbscan_single(X_scaled, eps=eps, min_samples=ms)
            manual_rows.append(res)
    manual_time = time.perf_counter() - start_manual
    manual_df = pd.DataFrame(manual_rows)

    # Grid Search menggunakan ParameterGrid
    grid_rows = []
    start_grid = time.perf_counter()
    for params in ParameterGrid(PARAM_SPACE):
        _, res = evaluate_dbscan_single(
            X_scaled,
            eps=params["eps"],
            min_samples=params["min_samples"],
        )
        grid_rows.append(res)
    grid_time = time.perf_counter() - start_grid
    grid_df = pd.DataFrame(grid_rows)

    # Random Search menggunakan ParameterSampler
    random_combos = list(
        ParameterSampler(
            PARAM_SPACE,
            n_iter=N_ITER_RANDOM,
            random_state=RANDOM_STATE,
        )
    )
    random_rows = []
    start_random = time.perf_counter()
    for params in random_combos:
        _, res = evaluate_dbscan_single(
            X_scaled,
            eps=params["eps"],
            min_samples=params["min_samples"],
        )
        random_rows.append(res)
    random_time = time.perf_counter() - start_random
    random_df = pd.DataFrame(random_rows)

    rank_col = "DBCV" if has_hdbscan_flag and grid_df["DBCV"].notna().any() else "Silhouette"
    manual_ranked = manual_df.sort_values(rank_col, ascending=False, na_position="last").reset_index(drop=True)
    grid_ranked = grid_df.sort_values(rank_col, ascending=False, na_position="last").reset_index(drop=True)
    random_ranked = random_df.sort_values(rank_col, ascending=False, na_position="last").reset_index(drop=True)

    return {
        "rank_col": rank_col,
        "manual_df": manual_df,
        "manual_ranked": manual_ranked,
        "manual_time": manual_time,
        "grid_df": grid_df,
        "grid_ranked": grid_ranked,
        "grid_time": grid_time,
        "random_df": random_df,
        "random_ranked": random_ranked,
        "random_time": random_time,
    }


def fmt_metric(val: float, decimals: int = 3) -> str:
    if pd.isna(val):
        return "N/A"
    return f"{val:.{decimals}f}"


# Load data & jalankan HPO cached
df = load_data()
X_clean, X_scaled, X_scaled_df = preprocess_and_scale(df)
hpo = run_hpo_experiments(X_scaled, HAS_HDBSCAN)

rank_col = hpo["rank_col"]
best_manual = hpo["manual_ranked"].dropna(subset=[rank_col]).iloc[0]
best_grid = hpo["grid_ranked"].dropna(subset=[rank_col]).iloc[0]
best_random = hpo["random_ranked"].dropna(subset=[rank_col]).iloc[0]

# Sidebar Controls
st.sidebar.header("⚙️ Pengaturan DBSCAN")
eps_slider = st.sidebar.slider(
    "Nilai eps (radius ketetanggaan)",
    min_value=0.10,
    max_value=1.00,
    value=0.30,
    step=0.05,
    help="Percobaan awal pada notebook menggunakan eps=0.30.",
)
min_samples_slider = st.sidebar.slider(
    "Nilai min_samples (jumlah titik minimum)",
    min_value=2,
    max_value=15,
    value=5,
    step=1,
    help="Percobaan awal pada notebook menggunakan min_samples=5.",
)

final_source = st.sidebar.radio(
    "Parameter untuk Tab Hasil Final & Profil:",
    options=["Best Grid Search (HPO)", "Parameter Slider Interaktif"],
    index=0,
)

# Jalankan DBSCAN untuk parameter slider
slider_labels, slider_metrics = run_dbscan_cached(X_scaled, eps_slider, min_samples_slider)

# Tentukan parameter final
if final_source == "Best Grid Search (HPO)":
    final_eps = float(best_grid["eps"])
    final_ms = int(best_grid["min_samples"])
else:
    final_eps = float(eps_slider)
    final_ms = int(min_samples_slider)

final_labels, final_metrics = run_dbscan_cached(X_scaled, final_eps, final_ms)

# Header
st.title("🔍 DBSCAN Clustering + Hyperparameter Optimization (HPO)")
st.caption(
    "Density-Based Spatial Clustering of Applications with Noise pada empat fitur nutrisi terstandarisasi. "
    "Silhouette, DBI, dan CHI dihitung tanpa noise (`-1`), sedangkan DBCV dihitung dengan seluruh label termasuk noise."
)

if not HAS_HDBSCAN:
    st.warning(
        "Pustaka `hdbscan` belum terpasang pada lingkungan Python ini sehingga metrik **DBCV** tidak dapat dihitung "
        "(peringkat HPO sementara menggunakan **Silhouette Score**). Pada Streamlit Community Cloud (Linux), "
        "`hdbscan` akan terpasang otomatis dari `requirements.txt` untuk menghitung DBCV."
    )

# KPI ringkas dari parameter slider interaktif
st.markdown(f"**Ringkasan Hasil Slider Interaktif (`eps={eps_slider:.2f}`, `min_samples={min_samples_slider}`):**")
s1, s2, s3, s4, s5, s6, s7 = st.columns(7)
s1.metric("Cluster", slider_metrics["Jumlah Cluster"])
s2.metric("Noise (-1)", slider_metrics["Jumlah Noise"])
s3.metric("% Noise", f"{slider_metrics['% Noise']:.2f}%")
s4.metric("Silhouette ↑", fmt_metric(slider_metrics["Silhouette"]))
s5.metric("DBI ↓", fmt_metric(slider_metrics["DBI"]))
s6.metric("CHI ↑", fmt_metric(slider_metrics["CHI"], 1))
s7.metric("DBCV ↑", fmt_metric(slider_metrics["DBCV"]))

tab_prep, tab_kdist, tab_hpo, tab_final, tab_profile = st.tabs(
    [
        "1. Preprocessing & Scaling",
        "2. K-Distance & Eksplorasi Slider",
        "3. Evaluasi & HPO (Manual vs Grid vs Random)",
        "4. Visualisasi Hasil Final",
        "5. Profil Cluster & Daftar Makanan",
    ]
)

# ---------------------------------------------------------
# TAB 1: Preprocessing & StandardScaler
# ---------------------------------------------------------
with tab_prep:
    st.subheader("Pemilihan Fitur & StandardScaler")
    p1, p2 = st.columns(2)
    with p1:
        st.markdown("**Statistik Deskriptif Fitur Nutrisi**")
        st.dataframe(X_clean.describe().round(2), width="stretch")
        st.markdown("**5 Baris Pertama Setelah StandardScaler**")
        st.dataframe(X_scaled_df.head().round(4), width="stretch")
    with p2:
        st.markdown("**Sebaran Data Sebelum Clustering (`calories` vs `proteins`)**")
        fig_raw, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(X_clean["calories"], X_clean["proteins"], alpha=0.65, s=28)
        ax.set_xlabel("calories")
        ax.set_ylabel("proteins")
        ax.set_title("Data Makanan Sebelum Clustering")
        ax.grid(alpha=0.25)
        plt.tight_layout()
        st.pyplot(fig_raw)
        plt.close(fig_raw)
        st.caption(
            "Scatter plot menampilkan dua dari empat fitur untuk memudahkan visualisasi. "
            "Proses clustering DBSCAN tetap menggunakan seluruh 4 fitur terstandarisasi."
        )

# ---------------------------------------------------------
# TAB 2: K-Distance Plot & Eksplorasi Interaktif
# ---------------------------------------------------------
with tab_kdist:
    st.subheader(f"K-Distance Plot (`min_samples = {min_samples_slider}`)")
    k_distances = compute_k_distances(X_scaled, min_samples_slider)

    kd1, kd2 = st.columns(2)
    with kd1:
        fig_kd, ax = plt.subplots(figsize=(7.5, 4.8))
        ax.plot(k_distances, linewidth=2, label=f"Jarak ke tetangga ke-{min_samples_slider}")
        ax.axhline(
            y=eps_slider,
            color="red",
            linestyle="--",
            label=f"eps slider = {eps_slider:.2f}",
        )
        ax.set_xlabel("Data yang Diurutkan")
        ax.set_ylabel(f"Jarak ke Tetangga ke-{min_samples_slider}")
        ax.set_title("K-Distance Plot untuk Menentukan Kandidat eps")
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig_kd)
        plt.close(fig_kd)

    with kd2:
        fig_sl, ax = plt.subplots(figsize=(7.5, 4.8))
        for lbl in np.unique(slider_labels):
            mask = slider_labels == lbl
            if lbl == -1:
                ax.scatter(
                    X_scaled[mask, 0],
                    X_scaled[mask, 1],
                    marker="x",
                    s=45,
                    color="black",
                    alpha=0.65,
                    label="Noise (-1)",
                )
            else:
                ax.scatter(
                    X_scaled[mask, 0],
                    X_scaled[mask, 1],
                    s=32,
                    alpha=0.75,
                    label=f"Cluster {lbl}",
                )
        ax.set_xlabel("calories (scaled)")
        ax.set_ylabel("proteins (scaled)")
        ax.set_title(
            f"DBSCAN Slider: eps={eps_slider:.2f}, min_samples={min_samples_slider}\n"
            f"Cluster={slider_metrics['Jumlah Cluster']}, Noise={slider_metrics['Jumlah Noise']}"
        )
        if len(np.unique(slider_labels)) <= 12:
            ax.legend(fontsize=8, ncol=2)
        ax.grid(alpha=0.25)
        plt.tight_layout()
        st.pyplot(fig_sl)
        plt.close(fig_sl)

    st.divider()
    st.subheader(f"Eksperimen Pengaruh Nilai `eps` (`min_samples = {min_samples_slider}`)")
    eps_candidates = [0.15, 0.30, 0.50]
    fig_eps, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, eps_val in zip(axes, eps_candidates):
        lbls, met = run_dbscan_cached(X_scaled, eps_val, min_samples_slider)
        ax.scatter(X_scaled[:, 0], X_scaled[:, 1], c=lbls, cmap="tab20", s=26, alpha=0.8)
        ax.set_title(f"eps={eps_val}\nCluster={met['Jumlah Cluster']}, Noise={met['Jumlah Noise']}")
        ax.set_xlabel("calories (scaled)")
        ax.set_ylabel("proteins (scaled)")
        ax.grid(alpha=0.2)
    plt.tight_layout()
    st.pyplot(fig_eps)
    plt.close(fig_eps)

# ---------------------------------------------------------
# TAB 3: Evaluasi & HPO (Manual Tuning vs Grid Search vs Random Search)
# ---------------------------------------------------------
with tab_hpo:
    st.subheader("Perbandingan Manual Tuning vs Grid Search vs Random Search")
    st.write(
        f"Search space: `eps = {PARAM_SPACE['eps']}` dan `min_samples = {PARAM_SPACE['min_samples']}` "
        f"(total **21 kombinasi**). Random Search mengambil **{N_ITER_RANDOM} kombinasi acak** (`random_state=42`). "
        f"Objective utama pemeringkatan: **{rank_col} tertinggi**."
    )

    comp_df = pd.DataFrame(
        [
            {
                "Metode": "Manual Tuning",
                "Kombinasi Dievaluasi": len(hpo["manual_df"]),
                "eps": best_manual["eps"],
                "min_samples": int(best_manual["min_samples"]),
                "Jumlah Cluster": int(best_manual["Jumlah Cluster"]),
                "% Noise": best_manual["% Noise"],
                "Silhouette": best_manual["Silhouette"],
                "DBI": best_manual["DBI"],
                "CHI": best_manual["CHI"],
                "DBCV": best_manual["DBCV"],
                "Waktu (detik)": hpo["manual_time"],
            },
            {
                "Metode": "Grid Search (HPO)",
                "Kombinasi Dievaluasi": len(hpo["grid_df"]),
                "eps": best_grid["eps"],
                "min_samples": int(best_grid["min_samples"]),
                "Jumlah Cluster": int(best_grid["Jumlah Cluster"]),
                "% Noise": best_grid["% Noise"],
                "Silhouette": best_grid["Silhouette"],
                "DBI": best_grid["DBI"],
                "CHI": best_grid["CHI"],
                "DBCV": best_grid["DBCV"],
                "Waktu (detik)": hpo["grid_time"],
            },
            {
                "Metode": "Random Search (HPO)",
                "Kombinasi Dievaluasi": len(hpo["random_df"]),
                "eps": best_random["eps"],
                "min_samples": int(best_random["min_samples"]),
                "Jumlah Cluster": int(best_random["Jumlah Cluster"]),
                "% Noise": best_random["% Noise"],
                "Silhouette": best_random["Silhouette"],
                "DBI": best_random["DBI"],
                "CHI": best_random["CHI"],
                "DBCV": best_random["DBCV"],
                "Waktu (detik)": hpo["random_time"],
            },
        ]
    )
    st.dataframe(comp_df.round(3), width="stretch", hide_index=True)

    st.markdown("### Grafik Metrik Evaluasi pada Berbagai Parameter")
    manual_df = hpo["manual_df"]
    plot_metrics = [
        ("Silhouette", "Silhouette Score (↑)"),
        ("DBI", "Davies-Bouldin Index (↓)"),
        ("CHI", "Calinski-Harabasz Index (↑)"),
        ("DBCV", "DBCV (↑)"),
        ("% Noise", "Persentase Noise (%)"),
    ]
    fig_m, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    axes_flat = axes.flatten()
    for ax, (col_name, title) in zip(axes_flat, plot_metrics):
        for ms in PARAM_SPACE["min_samples"]:
            sub = manual_df[manual_df["min_samples"] == ms]
            ax.plot(sub["eps"], sub[col_name], marker="o", label=f"min_samples={ms}")
        ax.set_xlabel("eps")
        ax.set_ylabel(col_name)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    axes_flat[-1].axis("off")
    plt.tight_layout()
    st.pyplot(fig_m)
    plt.close(fig_m)

    st.divider()
    g_col, r_col = st.columns(2)
    with g_col:
        st.markdown(f"**Hasil Grid Search (21 Kombinasi — Diurutkan berdasarkan {rank_col})**")
        st.dataframe(hpo["grid_ranked"].round(3), width="stretch", hide_index=True)

        grid_valid = hpo["grid_ranked"].dropna(subset=[rank_col]).copy()
        if not grid_valid.empty:
            grid_valid["Kombinasi"] = (
                "eps=" + grid_valid["eps"].astype(str) + ", min=" + grid_valid["min_samples"].astype(int).astype(str)
            )
            fig_gbar, ax = plt.subplots(figsize=(8, 6))
            ax.barh(grid_valid["Kombinasi"][::-1], grid_valid[rank_col][::-1], color="#1f77b4")
            ax.set_xlabel(rank_col)
            ax.set_ylabel("Kombinasi Hyperparameter")
            ax.set_title(f"Hasil Grid Search DBSCAN — Objective: {rank_col}")
            ax.grid(axis="x", alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig_gbar)
            plt.close(fig_gbar)

    with r_col:
        st.markdown(f"**Hasil Random Search ({N_ITER_RANDOM} Kombinasi Acak)**")
        st.dataframe(hpo["random_ranked"].round(3), width="stretch", hide_index=True)

# ---------------------------------------------------------
# TAB 4: Visualisasi Hasil Final (termasuk Noise -1)
# ---------------------------------------------------------
with tab_final:
    st.subheader(
        f"Visualisasi Hasil Final DBSCAN — {final_source} "
        f"(`eps={final_eps:.2f}`, `min_samples={final_ms}`)"
    )

    f1, f2, f3, f4, f5, f6 = st.columns(6)
    f1.metric("Jumlah Cluster", final_metrics["Jumlah Cluster"])
    f2.metric("Jumlah Noise (-1)", final_metrics["Jumlah Noise"])
    f3.metric("% Noise", f"{final_metrics['% Noise']:.2f}%")
    f4.metric("Silhouette ↑", fmt_metric(final_metrics["Silhouette"]))
    f5.metric("DBI ↓", fmt_metric(final_metrics["DBI"]))
    f6.metric("DBCV ↑", fmt_metric(final_metrics["DBCV"]))

    fig_fin, ax = plt.subplots(figsize=(9.5, 6.2))
    unique_labels = np.unique(final_labels)
    for label in unique_labels:
        mask = final_labels == label
        if label == -1:
            ax.scatter(
                X_scaled[mask, 0],
                X_scaled[mask, 1],
                marker="x",
                s=55,
                color="black",
                alpha=0.7,
                label="Noise (-1)",
            )
        else:
            ax.scatter(
                X_scaled[mask, 0],
                X_scaled[mask, 1],
                s=45,
                alpha=0.8,
                label=f"Cluster {label}",
            )
    ax.set_xlabel("calories (scaled)")
    ax.set_ylabel("proteins (scaled)")
    ax.set_title(f"Hasil Final DBSCAN Makanan (eps={final_eps:.2f}, min_samples={final_ms})")
    if len(unique_labels) <= 15:
        ax.legend(ncol=2, fontsize=9)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    st.pyplot(fig_fin)
    plt.close(fig_fin)

    st.caption(
        "Warna menunjukkan masing-masing cluster hasil DBSCAN, sedangkan tanda silang (`x`) menunjukkan "
        "data **Noise (`-1`)** yang berada di area kepadatan rendah. Noise tidak otomatis berarti data salah."
    )

# ---------------------------------------------------------
# TAB 5: Profil Cluster (Tabel + Bar Chart Tanpa Noise) & Daftar Makanan
# ---------------------------------------------------------
with tab_profile:
    st.subheader(f"Profil Rata-Rata Nutrisi per Cluster (`eps={final_eps:.2f}`, `min_samples={final_ms}`)")

    df_final = df[["name"] + FEATURES].copy()
    df_final["Cluster"] = final_labels

    cluster_profile = df_final.groupby("Cluster")[FEATURES].mean().round(2)
    cluster_profile["Jumlah Data"] = df_final.groupby("Cluster").size()

    st.markdown("**Tabel Profil Seluruh Label (termasuk Noise `-1`)**")
    st.dataframe(cluster_profile, width="stretch")

    profile_no_noise = cluster_profile.drop(index=-1, errors="ignore")

    st.markdown("**Tabel & Grafik Batang Profil Cluster Tanpa Noise**")
    if profile_no_noise.empty:
        st.warning("Tidak ada cluster non-noise yang terbentuk pada kombinasi parameter ini.")
    else:
        st.dataframe(profile_no_noise, width="stretch")

        fig_bar, ax = plt.subplots(figsize=(10.5, 5))
        profile_no_noise[FEATURES].plot(kind="bar", ax=ax)
        ax.set_xlabel("Cluster (Tanpa Noise)")
        ax.set_ylabel("Rata-rata Nilai Nutrisi")
        ax.set_title("Profil Rata-Rata Nutrisi Setiap Cluster (Tanpa Noise)")
        ax.set_xticklabels(profile_no_noise.index, rotation=0)
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig_bar)
        plt.close(fig_bar)

    st.divider()
    st.subheader("Daftar Makanan Berdasarkan Cluster")
    cf1, cf2 = st.columns([1, 2])
    with cf1:
        label_options = ["Semua"] + [
            "Noise (-1)" if lbl == -1 else f"Cluster {lbl}"
            for lbl in sorted(df_final["Cluster"].unique())
        ]
        chosen_lbl = st.selectbox("Filter Label", options=label_options, index=0)
    with cf2:
        q_food = st.text_input("Cari nama makanan:", placeholder="Contoh: abon, nasi, minyak, tahu...")

    shown = df_final.sort_values(by=["Cluster", "name"]).copy()
    if chosen_lbl == "Noise (-1)":
        shown = shown[shown["Cluster"] == -1]
    elif chosen_lbl != "Semua":
        cid = int(chosen_lbl.replace("Cluster ", ""))
        shown = shown[shown["Cluster"] == cid]

    if q_food:
        shown = shown[shown["name"].astype(str).str.contains(q_food, case=False, na=False)]

    st.write(f"Menampilkan **{len(shown)}** data:")
    st.dataframe(shown, width="stretch", hide_index=True)
