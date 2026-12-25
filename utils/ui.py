from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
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
PALETTE = ["#0F766E", "#2563EB", "#D97706", "#7C3AED", "#E11D48", "#059669", "#0891B2", "#EA580C", "#4F46E5"]
RANDOM_STATE = 42


def configure_plot_style() -> None:
    sns.set_theme(
        style="whitegrid",
        rc={
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10.5,
            "axes.labelcolor": "#1E293B",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "figure.facecolor": "white",
            "axes.facecolor": "#FFFFFF",
        },
    )


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        /* Layout spacing */
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
        }

        /* Hero Banner */
        .hero-box {
            background: linear-gradient(135deg, #0F766E 0%, #115E59 50%, #1E3A8A 100%);
            color: #FFFFFF;
            padding: 1.75rem 2rem;
            border-radius: 18px;
            margin-bottom: 1.4rem;
            box-shadow: 0 12px 28px -12px rgba(15, 118, 110, 0.45);
        }
        .hero-box h1 {
            color: #FFFFFF !important;
            font-size: 1.95rem !important;
            font-weight: 800 !important;
            margin: 0 0 0.45rem 0 !important;
            line-height: 1.25 !important;
        }
        .hero-box p {
            color: rgba(255, 255, 255, 0.92) !important;
            font-size: 1rem !important;
            margin: 0 0 0.9rem 0 !important;
            line-height: 1.5 !important;
        }
        .hero-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
        }
        .hero-badge {
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.28);
            color: #FFFFFF;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            backdrop-filter: blur(4px);
        }

        /* Metric cards */
        div[data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 0.9rem 1.05rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        div[data-testid="stMetric"]:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 18px rgba(15, 23, 42, 0.08);
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.84rem !important;
            font-weight: 600 !important;
            color: #475569 !important;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.55rem !important;
            font-weight: 800 !important;
            color: #0F172A !important;
        }

        /* Method / Summary Cards */
        .method-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #0F766E;
            border-radius: 14px;
            padding: 1.15rem 1.2rem 0.9rem 1.2rem;
            margin-bottom: 0.55rem;
            min-height: 175px;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
        }
        .method-card.indigo { border-top-color: #2563EB; }
        .method-card.amber { border-top-color: #D97706; }
        .method-card.violet { border-top-color: #7C3AED; }
        .method-card h4 {
            margin: 0 0 0.45rem 0;
            font-size: 1.08rem;
            font-weight: 700;
            color: #0F172A;
        }
        .method-card p {
            margin: 0;
            font-size: 0.89rem;
            color: #475569;
            line-height: 1.5;
        }

        /* Pill Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.4rem;
            background: #EEF2F6;
            padding: 0.35rem;
            border-radius: 12px;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 9px;
            padding: 0.45rem 0.95rem;
            font-weight: 600;
            color: #334155;
        }
        .stTabs [aria-selected="true"] {
            background: #FFFFFF !important;
            color: #0F766E !important;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.08);
        }

        /* Section callout */
        .insight-banner {
            background: #F0FDFA;
            border-left: 4px solid #0F766E;
            padding: 0.9rem 1.1rem;
            border-radius: 0 12px 12px 0;
            color: #134E4A;
            margin: 0.75rem 0 1rem 0;
            font-size: 0.93rem;
        }

        /* Footer */
        .app-footer {
            margin-top: 2.2rem;
            padding-top: 1rem;
            border-top: 1px solid #E2E8F0;
            color: #64748B;
            font-size: 0.83rem;
            text-align: center;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str, badges: Iterable[str] = ()) -> None:
    badges_html = "".join(f'<span class="hero-badge">{b}</span>' for b in badges)
    st.markdown(
        f"""
        <div class="hero-box">
            <h1>{title}</h1>
            <p>{subtitle}</p>
            <div class="hero-badges">{badges_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    st.markdown(
        """
        <div class="app-footer">
            Tugas Besar Ilmu Data Lanjut • Clustering Nutrisi Makanan & Minuman Indonesia (K-Means, HAC Ward, DBSCAN + HPO)<br/>
            Catatan: Pengelompokan merepresentasikan kemiripan profil gizi per 100 gram, bukan penilaian medis atau rekomendasi diet.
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
