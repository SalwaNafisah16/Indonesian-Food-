from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Clustering Nutrisi Makanan Indonesia",
    page_icon="🍽️",
    layout="wide",
)

FEATURES = ["calories", "proteins", "fat", "carbohydrate"]


def resolve_data_path() -> Path:
    relative_path = Path("data/nutrition.csv")
    if relative_path.exists():
        return relative_path
    return Path(__file__).resolve().parent / "data" / "nutrition.csv"


@st.cache_data
def load_dataset() -> pd.DataFrame:
    data_path = resolve_data_path()
    df = pd.read_csv(data_path)
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


df = load_dataset()

st.title("🍽️ Clustering Nutrisi Makanan dan Minuman Indonesia")
st.caption(
    "Aplikasi Web Multipage Tugas Besar Ilmu Data Lanjut — "
    "Perbandingan K-Means, Hierarchical Agglomerative Clustering (HAC), dan DBSCAN"
)

st.markdown(
    """
    ### Deskripsi Proyek
    Aplikasi ini menggabungkan tiga implementasi algoritma *unsupervised learning* (**clustering**)
    untuk mengelompokkan makanan dan minuman Indonesia berdasarkan kemiripan kandungan gizi per 100 gram.
    Empat fitur numerik yang digunakan sebagai pembentuk cluster adalah:
    - **`calories`** (Kalori / kkal)
    - **`proteins`** (Protein / gram)
    - **`fat`** (Lemak / gram)
    - **`carbohydrate`** (Karbohidrat / gram)

    Kolom identitas (`id`), nama makanan/minuman (`name`), dan URL gambar (`image`) dipertahankan sebagai
    informasi deskriptif dan **tidak** digunakan dalam perhitungan jarak clustering.
    """
)

st.info(
    "Catatan: Hasil pengelompokan merepresentasikan kemiripan komposisi gizi pada dataset, "
    "bukan penilaian kesehatan medis ataupun rekomendasi diet personal."
)

st.divider()

# Panduan Navigasi ke 3 Halaman Metode
st.subheader("🧭 Panduan Navigasi Halaman Metode")
st.write(
    "Gunakan menu sidebar di sebelah kiri atau tautan cepat di bawah ini untuk berpindah ke masing-masing metode clustering:"
)

nav_col1, nav_col2, nav_col3 = st.columns(3)

with nav_col1:
    with st.container(border=True):
        st.markdown("#### 1️⃣ K-Means Clustering")
        st.write(
            "Pemeriksaan data (missing value, duplikasi, nilai nol, skewness, outlier IQR), "
            "StandardScaler, eksperimen K=2/3/5, Elbow Method, slider interaktif K, evaluasi "
            "(Silhouette, DBI, CHI), visualisasi scatter/PCA, profil cluster, dan prediksi nutrisi."
        )
        st.page_link("pages/1_K-Means.py", label="Buka Halaman K-Means →", width="stretch")

with nav_col2:
    with st.container(border=True):
        st.markdown("#### 2️⃣ HAC (Ward Linkage)")
        st.write(
            "Preprocessing & StandardScaler, dendrogram Ward linkage (`truncate_mode='lastp'`, `p=30`) "
            "dengan garis potong interaktif berdasarkan slider jumlah cluster (2–9), evaluasi metrik, "
            "profil rata-rata nutrisi, dan contoh daftar makanan tiap cluster."
        )
        st.page_link("pages/2_HAC.py", label="Buka Halaman HAC →", width="stretch")

with nav_col3:
    with st.container(border=True):
        st.markdown("#### 3️⃣ DBSCAN + HPO")
        st.write(
            "Preprocessing & StandardScaler, K-Distance Plot, slider interaktif `eps` dan `min_samples`, "
            "evaluasi metrik (Silhouette, DBI, CHI tanpa noise + DBCV dengan noise), perbandingan "
            "Manual Tuning vs Grid Search vs Random Search, serta profil cluster & noise (`-1`)."
        )
        st.page_link("pages/3_DBSCAN.py", label="Buka Halaman DBSCAN →", width="stretch")

st.divider()

# Profil Dataset
st.subheader("📊 Profil Dataset (`data/nutrition.csv`)")

total_rows, total_cols = df.shape
total_missing = int(df[FEATURES].isna().sum().sum())
dup_features = int(df[FEATURES].duplicated().sum())
dup_all = int(df.duplicated().sum())

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Jumlah Observasi", f"{total_rows:,}")
m2.metric("Jumlah Kolom", total_cols)
m3.metric("Fitur Clustering", len(FEATURES))
m4.metric("Missing Value (Fitur)", total_missing)
m5.metric("Duplikasi Nilai Nutrisi", dup_features)

tab_preview, tab_stats, tab_info, tab_search = st.tabs(
    ["Pratinjau Data", "Statistik Deskriptif", "Struktur Kolom", "Cari Makanan"]
)

with tab_preview:
    col_head, col_tail = st.columns(2)
    with col_head:
        st.markdown("**5 Baris Pertama**")
        st.dataframe(df[["id", "name"] + FEATURES].head(5), width="stretch")
    with col_tail:
        st.markdown("**5 Baris Terakhir**")
        st.dataframe(df[["id", "name"] + FEATURES].tail(5), width="stretch")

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
                "Identitas (non-fitur)" if c == "id"
                else "Fitur Clustering" if c in FEATURES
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
    query = st.text_input("Cari nama makanan/minuman pada dataset:", placeholder="Contoh: ayam, nasi, tempe, ikan...")
    if query:
        filtered = df[df["name"].astype(str).str.contains(query, case=False, na=False)]
        st.write(f"Ditemukan **{len(filtered)}** data yang cocok:")
        st.dataframe(filtered[["id", "name"] + FEATURES], width="stretch", hide_index=True)
    else:
        st.dataframe(df[["id", "name"] + FEATURES].head(20), width="stretch", hide_index=True)
