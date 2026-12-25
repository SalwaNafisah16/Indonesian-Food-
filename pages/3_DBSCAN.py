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
    page_title="DBSCAN — Pengelompokan Nutrisi",
    page_icon="🔍",
    layout="wide",
)

configure_plot_style()
inject_custom_css()

PARAM_SPACE = {
    "eps": [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50],
    "min_samples": [4, 5, 6],
}
N_ITER_RANDOM = 8


@st.cache_data
def compute_k_distances(X_scaled: np.ndarray, min_samples: int) -> np.ndarray:
    neighbors = NearestNeighbors(n_neighbors=min_samples).fit(X_scaled)
    distances, _ = neighbors.kneighbors(X_scaled)
    return np.sort(distances[:, -1])


def evaluate_dbscan_single(X_scaled: np.ndarray, eps: float, min_samples: int):
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X_scaled)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int(np.sum(labels == -1))
    pct_noise = float(n_noise / len(labels) * 100.0)

    silhouette = dbi = chi = dbcv = np.nan
    mask = labels != -1
    if len(np.unique(labels[mask])) >= 2:
        silhouette = float(silhouette_score(X_scaled[mask], labels[mask]))
        dbi = float(davies_bouldin_score(X_scaled[mask], labels[mask]))
        chi = float(calinski_harabasz_score(X_scaled[mask], labels[mask]))
        if HAS_HDBSCAN:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    dbcv = float(validity_index(X_scaled.astype(np.float64), labels.astype(int)))
            except Exception:
                dbcv = np.nan

    return labels, {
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


@st.cache_data
def run_dbscan_cached(X_scaled: np.ndarray, eps: float, min_samples: int):
    return evaluate_dbscan_single(X_scaled, eps, min_samples)


@st.cache_data
def run_hpo_experiments(X_scaled: np.ndarray, has_hdbscan_flag: bool):
    manual_rows = []
    t0 = time.perf_counter()
    for eps in PARAM_SPACE["eps"]:
        for ms in PARAM_SPACE["min_samples"]:
            _, res = evaluate_dbscan_single(X_scaled, eps=eps, min_samples=ms)
            manual_rows.append(res)
    manual_time = time.perf_counter() - t0
    manual_df = pd.DataFrame(manual_rows)

    grid_rows = []
    t0 = time.perf_counter()
    for p in ParameterGrid(PARAM_SPACE):
        _, res = evaluate_dbscan_single(X_scaled, eps=p["eps"], min_samples=p["min_samples"])
        grid_rows.append(res)
    grid_time = time.perf_counter() - t0
    grid_df = pd.DataFrame(grid_rows)

    random_combos = list(ParameterSampler(PARAM_SPACE, n_iter=N_ITER_RANDOM, random_state=RANDOM_STATE))
    random_rows = []
    t0 = time.perf_counter()
    for p in random_combos:
        _, res = evaluate_dbscan_single(X_scaled, eps=p["eps"], min_samples=p["min_samples"])
        random_rows.append(res)
    random_time = time.perf_counter() - t0
    random_df = pd.DataFrame(random_rows)

    rank_col = "DBCV" if has_hdbscan_flag and grid_df["DBCV"].notna().any() else "Silhouette"
    return {
        "rank_col": rank_col,
        "manual_df": manual_df,
        "manual_ranked": manual_df.sort_values(rank_col, ascending=False, na_position="last").reset_index(drop=True),
        "manual_time": manual_time,
        "grid_df": grid_df,
        "grid_ranked": grid_df.sort_values(rank_col, ascending=False, na_position="last").reset_index(drop=True),
        "grid_time": grid_time,
        "random_df": random_df,
        "random_ranked": random_df.sort_values(rank_col, ascending=False, na_position="last").reset_index(drop=True),
        "random_time": random_time,
    }


def fmt(val: float, dec: int = 3) -> str:
    return "N/A" if pd.isna(val) else f"{val:.{dec}f}"


df = load_dataset()
_, X_clean, X_scaled, X_scaled_df, _, _, _, _ = prepare_scaled_data(df)
hpo = run_hpo_experiments(X_scaled, HAS_HDBSCAN)

rank_col = hpo["rank_col"]
best_manual = hpo["manual_ranked"].dropna(subset=[rank_col]).iloc[0]
best_grid = hpo["grid_ranked"].dropna(subset=[rank_col]).iloc[0]
best_random = hpo["random_ranked"].dropna(subset=[rank_col]).iloc[0]

# Sidebar ramah pengguna
st.sidebar.header("Pengaturan DBSCAN")
mode = st.sidebar.radio(
    "Pilih Parameter yang Ditampilkan:",
    options=["Hasil Terbaik Otomatis (Grid Search)", "Atur Manual (Slider)"],
    index=0,
)

if mode == "Hasil Terbaik Otomatis (Grid Search)":
    active_eps = float(best_grid["eps"])
    active_ms = int(best_grid["min_samples"])
    st.sidebar.caption(
        f"Menggunakan parameter terbaik otomatis: **eps = {active_eps:.2f}** dan **min_samples = {active_ms}**."
    )
else:
    active_eps = st.sidebar.slider(
        "Jarak Kedekatan (eps)",
        min_value=0.10,
        max_value=1.00,
        value=0.30,
        step=0.05,
        help="Makin besar nilainya, makin mudah makanan bergabung ke satu kelompok.",
    )
    active_ms = st.sidebar.slider(
        "Minimal Tetangga (min_samples)",
        min_value=2,
        max_value=15,
        value=5,
        step=1,
        help="Jumlah minimal makanan berdekatan agar bisa membentuk sebuah kelompok.",
    )

active_labels, active_metrics = run_dbscan_cached(X_scaled, active_eps, active_ms)

render_hero(
    title="🔍 Metode DBSCAN (Berbasis Kepadatan)",
    subtitle=(
        "DBSCAN menemukan kelompok makanan secara otomatis tanpa perlu menentukan jumlah kelompok di awal, "
        "sekaligus menandai makanan yang gizinya sangat berbeda sebagai Makanan Unik / Pencilan (Noise -1)."
    ),
    badges=[
        f"eps = {active_eps:.2f}",
        f"min_samples = {active_ms}",
        f"Terbentuk: {active_metrics['Jumlah Cluster']} Kelompok + {active_metrics['Jumlah Noise']} Noise",
    ],
)

if not HAS_HDBSCAN:
    st.warning("Pustaka `hdbscan` belum terpasang di lingkungan ini sehingga nilai DBCV ditampilkan sebagai N/A.")

# 4 KPI Utama (lega & mudah dibaca)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Jumlah Kelompok", active_metrics["Jumlah Cluster"])
k2.metric(
    "Makanan Unik (Noise -1)",
    f"{active_metrics['Jumlah Noise']} ({active_metrics['% Noise']:.1f}%)",
    help="Makanan yang komposisi gizinya jauh dari kerumunan utama.",
)
k3.metric(
    "Kualitas Pemisahan (Silhouette)",
    fmt(active_metrics["Silhouette"]),
    help="Dihitung tanpa noise. Makin mendekati 1 makin baik.",
)
k4.metric(
    "Skor Kepadatan (DBCV)",
    fmt(active_metrics["DBCV"]),
    help="Mengevaluasi kualitas kepadatan dengan menyertakan noise. Makin tinggi makin baik.",
)

render_note(
    "<strong>Ringkasan singkat:</strong> Pada parameter terbaik Grid Search (<code>eps=0.50</code>, <code>min_samples=6</code>), "
    "DBSCAN menemukan <strong>3 kelompok</strong> (makanan umum, kacang goreng tinggi lemak-protein, dan minyak/lemak murni) "
    "serta memisahkan sekitar <strong>10% makanan unik sebagai Noise (-1)</strong>."
)

tab_hasil, tab_daftar, tab_hpo, tab_kdist = st.tabs(
    [
        "1. Hasil & Profil Kelompok",
        "2. Daftar Makanan & Noise",
        "3. Pencarian Parameter (HPO)",
        "4. K-Distance & Data Awal",
    ]
)

# ---------------------------------------------------------
# TAB 1: Hasil & Profil Kelompok
# ---------------------------------------------------------
with tab_hasil:
    st.subheader(f"Peta Hasil Pengelompokan (eps = {active_eps:.2f}, min_samples = {active_ms})")
    st.caption("Titik berwarna adalah anggota kelompok, sedangkan tanda silang (×) adalah makanan unik (Noise -1).")

    fig_fin, ax = plt.subplots(figsize=(9.5, 5.2))
    unique_labels = np.unique(active_labels)
    for label in unique_labels:
        mask = active_labels == label
        if label == -1:
            ax.scatter(
                X_scaled[mask, 0],
                X_scaled[mask, 1],
                marker="x",
                s=48,
                color="#374151",
                alpha=0.65,
                label="Makanan Unik / Noise (-1)",
            )
        else:
            ax.scatter(
                X_scaled[mask, 0],
                X_scaled[mask, 1],
                s=40,
                alpha=0.8,
                color=PALETTE[int(label) % len(PALETTE)],
                label=f"Cluster {label}",
            )
    ax.set_xlabel("Kalori (skala standar)")
    ax.set_ylabel("Protein (skala standar)")
    ax.set_title("Sebaran Kelompok Makanan & Noise (DBSCAN)")
    if len(unique_labels) <= 12:
        ax.legend(ncol=2, fontsize=9, frameon=True)
    sns.despine(ax=ax)
    plt.tight_layout()
    st.pyplot(fig_fin)
    plt.close(fig_fin)

    st.divider()
    st.subheader("Rata-rata Kandungan Gizi Tiap Kelompok")
    df_final = df[["name"] + FEATURES].copy()
    df_final["Cluster"] = active_labels
    cluster_profile = df_final.groupby("Cluster")[FEATURES].mean().round(2)
    cluster_profile["Jumlah Makanan"] = df_final.groupby("Cluster").size()

    st.dataframe(cluster_profile.rename(columns=FEATURE_LABELS), width="stretch")

    profile_no_noise = cluster_profile.drop(index=-1, errors="ignore")
    if not profile_no_noise.empty:
        st.markdown("**Perbandingan Rata-rata Gizi Antar Kelompok (Tanpa Noise)**")
        fig_bar, ax = plt.subplots(figsize=(9.5, 4.4))
        profile_no_noise[FEATURES].rename(columns=FEATURE_LABELS).plot(kind="bar", ax=ax, color=PALETTE[:4])
        ax.set_xlabel("Kelompok (Tanpa Noise)")
        ax.set_ylabel("Rata-rata Nilai Gizi")
        ax.set_xticklabels([f"Cluster {i}" for i in profile_no_noise.index], rotation=0)
        sns.despine(ax=ax)
        plt.tight_layout()
        st.pyplot(fig_bar)
        plt.close(fig_bar)

# ---------------------------------------------------------
# TAB 2: Daftar Makanan & Noise
# ---------------------------------------------------------
with tab_daftar:
    st.subheader("Telusuri Makanan per Kelompok atau Noise (-1)")
    cf1, cf2 = st.columns([1, 2])
    label_options = ["Semua"] + [
        "Noise (-1) — Makanan Unik" if lbl == -1 else f"Cluster {lbl}"
        for lbl in sorted(df_final["Cluster"].unique())
    ]
    chosen_lbl = cf1.selectbox("Filter Kelompok", options=label_options, index=0)
    q_food = cf2.text_input("Cari nama makanan:", placeholder="Contoh: minyak, kacang, abon, nasi...")

    shown = df_final.sort_values(by=["Cluster", "name"]).copy()
    if chosen_lbl.startswith("Noise"):
        shown = shown[shown["Cluster"] == -1]
    elif chosen_lbl != "Semua":
        cid = int(chosen_lbl.replace("Cluster ", ""))
        shown = shown[shown["Cluster"] == cid]
    if q_food:
        shown = shown[shown["name"].astype(str).str.contains(q_food, case=False, na=False)]

    shown = shown.rename(columns={"name": "Nama Makanan", **FEATURE_LABELS})
    st.caption(f"Menampilkan {len(shown)} makanan:")
    st.dataframe(shown, width="stretch", hide_index=True)

# ---------------------------------------------------------
# TAB 3: Hyperparameter Optimization (Manual vs Grid vs Random)
# ---------------------------------------------------------
with tab_hpo:
    st.subheader("Perbandingan Pencarian Parameter: Manual vs Grid Search vs Random Search")
    st.caption(
        "Grid Search mencoba seluruh 21 kombinasi parameter secara menyeluruh, sedangkan Random Search "
        "hanya menguji 8 kombinasi acak agar lebih cepat."
    )

    comp_df = pd.DataFrame(
        [
            {
                "Metode Pencarian": "Manual Tuning",
                "Kombinasi Diuji": len(hpo["manual_df"]),
                "eps Terbaik": best_manual["eps"],
                "min_samples Terbaik": int(best_manual["min_samples"]),
                "Cluster": int(best_manual["Jumlah Cluster"]),
                "% Noise": best_manual["% Noise"],
                "Silhouette": best_manual["Silhouette"],
                "DBI": best_manual["DBI"],
                "DBCV": best_manual["DBCV"],
                "Waktu (dtk)": hpo["manual_time"],
            },
            {
                "Metode Pencarian": "Grid Search",
                "Kombinasi Diuji": len(hpo["grid_df"]),
                "eps Terbaik": best_grid["eps"],
                "min_samples Terbaik": int(best_grid["min_samples"]),
                "Cluster": int(best_grid["Jumlah Cluster"]),
                "% Noise": best_grid["% Noise"],
                "Silhouette": best_grid["Silhouette"],
                "DBI": best_grid["DBI"],
                "DBCV": best_grid["DBCV"],
                "Waktu (dtk)": hpo["grid_time"],
            },
            {
                "Metode Pencarian": "Random Search",
                "Kombinasi Diuji": len(hpo["random_df"]),
                "eps Terbaik": best_random["eps"],
                "min_samples Terbaik": int(best_random["min_samples"]),
                "Cluster": int(best_random["Jumlah Cluster"]),
                "% Noise": best_random["% Noise"],
                "Silhouette": best_random["Silhouette"],
                "DBI": best_random["DBI"],
                "DBCV": best_random["DBCV"],
                "Waktu (dtk)": hpo["random_time"],
            },
        ]
    )
    st.dataframe(comp_df.round(3), width="stretch", hide_index=True)

    with st.expander("Lihat Grafik Tren Metrik & Tabel Lengkap 21 Kombinasi Grid Search"):
        manual_df = hpo["manual_df"]
        fig_m, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        for ax, (col_name, title) in zip(
            axes,
            [("Silhouette", "Silhouette (↑)"), ("DBCV", "DBCV (↑)"), ("% Noise", "Persentase Noise (%)")],
        ):
            for idx, ms in enumerate(PARAM_SPACE["min_samples"]):
                sub = manual_df[manual_df["min_samples"] == ms]
                ax.plot(sub["eps"], sub[col_name], marker="o", color=PALETTE[idx], label=f"min={ms}")
            ax.set_xlabel("eps")
            ax.set_title(title)
            ax.legend(fontsize=8)
            sns.despine(ax=ax)
        plt.tight_layout()
        st.pyplot(fig_m)
        plt.close(fig_m)

        st.markdown("**Seluruh Hasil Grid Search (21 Kombinasi)**")
        st.dataframe(hpo["grid_ranked"].round(3), width="stretch", hide_index=True)

# ---------------------------------------------------------
# TAB 4: K-Distance & Data Awal
# ---------------------------------------------------------
with tab_kdist:
    st.subheader(f"Grafik K-Distance (min_samples = {active_ms})")
    st.caption(
        "Grafik ini membantu memilih nilai `eps`: carilah bagian kurva yang mulai naik tajam (siku). "
        "Garis merah menunjukkan nilai `eps` yang sedang aktif."
    )
    k_distances = compute_k_distances(X_scaled, active_ms)
    fig_kd, ax = plt.subplots(figsize=(9, 4.3))
    ax.plot(k_distances, linewidth=2, color=PALETTE[1], label=f"Jarak tetangga ke-{active_ms}")
    ax.axhline(y=active_eps, color="#E11D48", linestyle="--", label=f"eps aktif = {active_eps:.2f}")
    ax.set_xlabel("Urutan Makanan")
    ax.set_ylabel("Jarak")
    ax.set_title("K-Distance Plot")
    ax.legend()
    sns.despine(ax=ax)
    plt.tight_layout()
    st.pyplot(fig_kd)
    plt.close(fig_kd)

    with st.expander("Lihat Contoh Data Setelah StandardScaler"):
        st.dataframe(X_scaled_df.head().round(4), width="stretch")

render_footer()
