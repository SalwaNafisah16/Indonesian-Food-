from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

FEATURES = ["calories", "proteins", "fat", "carbohydrate"]
FEATURE_LABELS = {
    "calories": "Kalori (kkal)",
    "proteins": "Protein (g)",
    "fat": "Lemak (g)",
    "carbohydrate": "Karbohidrat (g)",
}
# Palet warna lembut & nyaman di mata (soft muted tones)
PALETTE = [
    "#2D6A4F",  # Soft Forest Green
    "#3B82F6",  # Calm Blue
    "#D97706",  # Warm Amber
    "#8B5CF6",  # Soft Violet
    "#E11D48",  # Muted Rose
    "#0D9488",  # Soft Teal
    "#64748B",  # Slate
    "#EA580C",  # Terracotta
    "#4F46E5",  # Soft Indigo
]
RANDOM_STATE = 42


def configure_plot_style() -> None:
    sns.set_theme(
        style="whitegrid",
        rc={
            "axes.edgecolor": "#E2E8F0",
            "axes.linewidth": 0.8,
            "grid.color": "#EDF2F7",
            "grid.linestyle": "-",
            "grid.alpha": 0.85,
            "axes.titleweight": "semibold",
            "axes.titlesize": 11.5,
            "axes.titlepad": 10,
            "axes.labelsize": 10,
            "axes.labelcolor": "#374151",
            "xtick.color": "#4B5563",
            "ytick.color": "#4B5563",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
        },
    )


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        /* Ruang bernapas yang lega */
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1180px;
        }

        /* Header lembut & bersih (tidak menyilaukan) */
        .soft-header {
            background: #F0F7F4;
            border: 1px solid #D8ECE3;
            border-radius: 16px;
            padding: 1.5rem 1.8rem;
            margin-bottom: 1.5rem;
        }
        .soft-header h1 {
            color: #1B4332 !important;
            font-size: 1.75rem !important;
            font-weight: 700 !important;
            margin: 0 0 0.45rem 0 !important;
            line-height: 1.3 !important;
        }
        .soft-header p {
            color: #374151 !important;
            font-size: 0.98rem !important;
            margin: 0 0 0.85rem 0 !important;
            line-height: 1.6 !important;
        }
        .soft-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
        }
        .soft-badge {
            background: #FFFFFF;
            border: 1px solid #CBE4D8;
            color: #2D6A4F;
            padding: 0.22rem 0.72rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
        }

        /* Kartu metrik bersih & rapi */
        div[data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 1px 4px rgba(0, 0, 0, 0.03);
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.84rem !important;
            font-weight: 600 !important;
            color: #6B7280 !important;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.45rem !important;
            font-weight: 700 !important;
            color: #111827 !important;
        }

        /* Kartu panduan / menu */
        .clean-card {
            background: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 14px;
            padding: 1.2rem 1.3rem;
            margin-bottom: 0.6rem;
            min-height: 152px;
        }
        .clean-card h4 {
            margin: 0 0 0.4rem 0;
            font-size: 1.05rem;
            font-weight: 700;
            color: #1F2937;
        }
        .clean-card p {
            margin: 0;
            font-size: 0.9rem;
            color: #4B5563;
            line-height: 1.55;
        }

        /* Kotak penjelasan ramah pengguna */
        .simple-note {
            background: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-left: 4px solid #2D6A4F;
            border-radius: 10px;
            padding: 0.95rem 1.15rem;
            margin: 0.8rem 0 1.2rem 0;
            color: #374151;
            font-size: 0.93rem;
            line-height: 1.6;
        }

        /* Tab rapi & tenang */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.35rem;
            background: #F1F5F2;
            padding: 0.3rem;
            border-radius: 10px;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            padding: 0.45rem 0.95rem;
            font-weight: 600;
            font-size: 0.9rem;
            color: #4B5563;
        }
        .stTabs [aria-selected="true"] {
            background: #FFFFFF !important;
            color: #2D6A4F !important;
            box-shadow: 0 1px 4px rgba(0, 0, 0, 0.06);
        }

        /* Footer */
        .app-footer {
            margin-top: 2.5rem;
            padding-top: 1rem;
            border-top: 1px solid #E5E7EB;
            color: #6B7280;
            font-size: 0.83rem;
            text-align: center;
            line-height: 1.6;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str, badges: Iterable[str] = ()) -> None:
    badges_html = "".join(f'<span class="soft-badge">{b}</span>' for b in badges)
    st.markdown(
        f"""
        <div class="soft-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
            <div class="soft-badges">{badges_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_note(text: str) -> None:
    st.markdown(f'<div class="simple-note">{text}</div>', unsafe_allow_html=True)


def render_footer() -> None:
    st.markdown(
        """
        <div class="app-footer">
            Aplikasi Pengelompokan Nutrisi Makanan &amp; Minuman Indonesia • Tugas Besar Ilmu Data Lanjut<br/>
            Pengelompokan ini didasarkan pada kemiripan kandungan gizi per 100 gram, bukan penilaian medis atau saran diet.
        </div>
        """,
        unsafe_allow_html=True,
    )


def resolve_data_path() -> Path:
    relative_path = Path("data/nutrition.csv")
    if relative_path.exists():
        return relative_path
    return Path(__file__).resolve().parent.parent / "data" / "nutrition.csv"


@st.cache_data
def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(resolve_data_path())
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


@st.cache_data
def prepare_scaled_data(df: pd.DataFrame):
    X_raw = df[FEATURES].copy()
    X_clean = X_raw.fillna(X_raw.median(numeric_only=True))
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)
    X_scaled_df = pd.DataFrame(X_scaled, columns=FEATURES, index=X_clean.index)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    pca_var = pca.explained_variance_ratio_
    return X_raw, X_clean, X_scaled, X_scaled_df, X_pca, pca_var, scaler.mean_, scaler.scale_
