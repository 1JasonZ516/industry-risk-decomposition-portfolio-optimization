# ==========================================

# PCA Analysis for 10 Industry Portfolios

# 1) Explained Variance Ratio Plot

# 2) First Principal Component Loadings

# ==========================================



from pathlib import Path
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "la_project_mplconfig"))

import matplotlib

matplotlib.use("Agg")

import numpy as np

import pandas as pd

import matplotlib.pyplot as plt
from plot_style import (
    BAR_ACCENT,
    BAR_COLOR,
    add_light_grid,
    apply_academic_style,
    format_percent_axis,
    save_figure,
)



# =========================

# 0. Settings

# =========================

BASE_DIR = Path(__file__).resolve().parents[1]
RUN_DIR = BASE_DIR / "outputs" / Path(__file__).stem

DATA_FILE = BASE_DIR / "data" / "industry_10_2016_2025_clean.csv"
OUTPUT_DIR = RUN_DIR / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


plt.rcParams.update({

    "figure.dpi": 140,

    "savefig.dpi": 300,

    "font.size": 12,

    "axes.titlesize": 18,

    "axes.labelsize": 13,

    "xtick.labelsize": 11,

    "ytick.labelsize": 11,

    "axes.spines.top": False,

    "axes.spines.right": False,

    "axes.linewidth": 0.8,

    "axes.grid": False,

})
apply_academic_style()



industry_cols = [

    "NoDur", "Durbl", "Manuf", "Enrgy", "HiTec",

    "Telcm", "Shops", "Hlth", "Utils", "Other"

]



pretty_names = {

    "NoDur": "NoDur",

    "Durbl": "Durbl",

    "Manuf": "Manuf",

    "Enrgy": "Enrgy",

    "HiTec": "HiTec",

    "Telcm": "Telcm",

    "Shops": "Shops",

    "Hlth": "Hlth",

    "Utils": "Utils",

    "Other": "Other"

}



# =========================

# 1. Read data

# =========================

df = pd.read_csv(DATA_FILE)



# Convert Date

df["Date"] = pd.to_datetime(df["Date"].astype(str), format="%Y%m")



# Ensure numeric columns

for col in industry_cols:

    df[col] = pd.to_numeric(df[col], errors="coerce")



# Check missing values

if df[industry_cols].isna().any().any():

    missing_info = df[industry_cols].isna().sum()

    raise ValueError(f"数据中存在缺失值，请先检查：\n{missing_info}")



# Kenneth French returns are usually in percent

returns = df[industry_cols] / 100.0

returns.index = df["Date"]



# =========================

# 2. Covariance matrix

# =========================

cov_matrix = returns.cov()



print("Covariance Matrix:")

print(cov_matrix)

print()



# =========================

# 3. Eigen decomposition

# =========================

# Since covariance matrix is symmetric,

# use eigh instead of eig for numerical stability

eigvals, eigvecs = np.linalg.eigh(cov_matrix)



# Sort from largest to smallest

idx = np.argsort(eigvals)[::-1]

eigvals = eigvals[idx]

eigvecs = eigvecs[:, idx]



# Explained variance ratio

explained_variance_ratio = eigvals / eigvals.sum()

cumulative_explained_variance = np.cumsum(explained_variance_ratio)



# Print PCA summary

print("Explained Variance Ratio:")

for i, ratio in enumerate(explained_variance_ratio, start=1):

    print(f"PC{i}: {ratio:.4f}")



print()

print("Cumulative Explained Variance:")

for i, ratio in enumerate(cumulative_explained_variance, start=1):

    print(f"PC1~PC{i}: {ratio:.4f}")



# =========================

# 4. Plot 1: Explained variance ratio

# =========================

pc_labels = [f"PC{i}" for i in range(1, len(industry_cols) + 1)]



fig, ax = plt.subplots(figsize=(8.3, 5.3))



bars = ax.bar(

    pc_labels,

    explained_variance_ratio,

    width=0.65,

    color=BAR_COLOR,

    alpha=0.9

)



# cumulative line

ax.plot(

    pc_labels,

    cumulative_explained_variance,

    marker="o",

    color=BAR_ACCENT,

    linewidth=1.9,

    alpha=0.95,

    label="Cumulative explained variance"

)



# annotate bars

for bar, ratio in zip(bars, explained_variance_ratio):

    ax.text(

        bar.get_x() + bar.get_width() / 2,

        bar.get_height() + 0.01,

        f"{ratio:.0%}",

        ha="center",

        va="bottom",

        fontsize=8.2

    )



# annotate cumulative points

for i, ratio in enumerate(cumulative_explained_variance):

    ax.text(

        i,

        ratio + 0.02,

        f"{ratio:.0%}",

        ha="center",

        va="bottom",

        fontsize=8.2

    )



ax.set_title("Explained variance by principal components", pad=10)

ax.set_xlabel("Principal Components")

ax.set_ylabel("Explained Variance Ratio")

ax.set_ylim(0, 1.06)
format_percent_axis(ax, axis="y", decimals=0)



add_light_grid(ax, axis="y")

ax.legend(
    frameon=False,
    loc="center left",
    bbox_to_anchor=(1.01, 0.5),
    borderaxespad=0
)



explained_path = OUTPUT_DIR / "figure_3_pca_explained_variance.png"

save_figure(fig, explained_path)



# =========================

# 5. Plot 2: First principal component loadings

# =========================

pc1_loadings = eigvecs[:, 0].copy()

# The sign of an eigenvector is arbitrary.
# Flip PC1 loadings for easier interpretation if most values are negative.
if pc1_loadings.sum() < 0:
    pc1_loadings *= -1



fig, ax = plt.subplots(figsize=(8.3, 5.1))



bars = ax.bar(

    [pretty_names[c] for c in industry_cols],

    pc1_loadings,

    width=0.65,

    color=BAR_COLOR,

    alpha=0.9

)



# add zero line

ax.axhline(0, color="#4A5568", linewidth=0.8, alpha=0.8)



# annotate bars

for bar, value in zip(bars, pc1_loadings):

    ax.text(

        bar.get_x() + bar.get_width() / 2,

        value + (0.015 if value >= 0 else -0.04),

        f"{value:.2f}",

        ha="center",

        va="bottom" if value >= 0 else "top",

        fontsize=8.2

    )



ax.set_title("First principal component loadings", pad=10)

ax.set_xlabel("Industries")
ax.set_ylabel("PC1 Loading")
ax.set_ylim(min(0, pc1_loadings.min() - 0.08), max(pc1_loadings) + 0.08)


plt.xticks(rotation=30, ha="right")

add_light_grid(ax, axis="y")



loading_path = OUTPUT_DIR / "figure_4_pc1_loadings.png"

save_figure(fig, loading_path)
