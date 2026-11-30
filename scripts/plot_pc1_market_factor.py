# ==========================================
# PC1 and Market Factor Analysis
# 10 Industry Portfolios + Fama/French 3 Factors
#
# Purpose:
# - Compute PC1 scores from industry return covariance matrix
# - Compare PC1 scores with Fama-French Mkt-RF factor
#
# Outputs:
# - figure_11_pc1_market_factor.png
# - notes/pc1_market_factor_results.csv
# ==========================================

from pathlib import Path
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "la_project_mplconfig"))

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from plot_style import (
    METHOD_COLORS,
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

INDUSTRY_FILE = BASE_DIR / "data" / "industry_10_2016_2025_clean.csv"
from reproduction_paths import factor_input

FIGURE_DIR = RUN_DIR / "figures"
NOTES_DIR = RUN_DIR / "notes"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
NOTES_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 300,
    "font.size": 12,
    "axes.titlesize": 17,
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10,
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


# =========================
# 1. Read industry returns
# =========================
df = pd.read_csv(INDUSTRY_FILE)

df["Date"] = pd.to_datetime(df["Date"].astype(str), format="%Y%m")

for col in industry_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

if df[industry_cols].isna().any().any():
    missing_info = df[industry_cols].isna().sum()
    raise ValueError(f"Missing values detected in industry data:\n{missing_info}")

# Kenneth French industry returns are in percentage form.
returns = df[industry_cols] / 100.0
returns.index = df["Date"]


# =========================
# 2. Compute PC1 scores
# =========================
cov_matrix = returns.cov()

eigvals, eigvecs = np.linalg.eigh(cov_matrix)

# Sort eigenvalues and eigenvectors from largest to smallest
idx = np.argsort(eigvals)[::-1]
eigvals = eigvals[idx]
eigvecs = eigvecs[:, idx]

pc1_loading = eigvecs[:, 0].copy()

# The sign of an eigenvector is arbitrary.
# Flip PC1 so that the loadings are mostly positive.
if pc1_loading.sum() < 0:
    pc1_loading *= -1

# Center returns before projection
centered_returns = returns - returns.mean()

pc1_score = centered_returns @ pc1_loading

pc1_df = pd.DataFrame({
    "Date": pc1_score.index,
    "PC1_Score": pc1_score.values
})


# =========================
# 3. Read Fama/French 3 Factors
# =========================
def read_ff3_monthly_factors(file_path):
    """
    Robustly read the monthly Fama/French 3 Factors CSV file.

    Expected factor columns:
    Date, Mkt-RF, SMB, HML, RF

    The file usually contains text headers and annual data after the monthly block.
    This function extracts only the monthly data block.
    """
    if not file_path.exists():
        raise FileNotFoundError(
            f"Cannot find {file_path}. Please put F-F_Research_Data_Factors.csv in Project/data/."
        )

    lines = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()

    header_idx = None
    for i, line in enumerate(lines):
        if "Mkt-RF" in line and "SMB" in line and "HML" in line and "RF" in line:
            header_idx = i
            break

    if header_idx is None:
        raise ValueError("Cannot find the Fama/French factor header line.")

    header = [x.strip() for x in lines[header_idx].split(",")]
    if header[0] == "":
        header[0] = "Date"

    data_rows = []

    for line in lines[header_idx + 1:]:
        stripped = line.strip()

        if stripped == "":
            break

        first_field = stripped.split(",")[0].strip()

        # Monthly dates should look like 201601
        if len(first_field) == 6 and first_field.isdigit():
            data_rows.append([x.strip() for x in line.split(",")])
        else:
            break

    ff = pd.DataFrame(data_rows, columns=header)

    ff["Date"] = pd.to_datetime(ff["Date"].astype(str), format="%Y%m")

    for col in ["Mkt-RF", "SMB", "HML", "RF"]:
        ff[col] = pd.to_numeric(ff[col], errors="coerce") / 100.0

    ff = ff[["Date", "Mkt-RF", "SMB", "HML", "RF"]].dropna()

    return ff


ff3 = read_ff3_monthly_factors(factor_input())


# =========================
# 4. Merge PC1 score with Mkt-RF
# =========================
merged = pd.merge(pc1_df, ff3, on="Date", how="inner")

# Keep the same period as the industry data
merged = merged[(merged["Date"] >= returns.index.min()) & (merged["Date"] <= returns.index.max())]

if merged.empty:
    raise ValueError("Merged PC1 and Fama/French factor data is empty. Please check dates.")

corr_pc1_mktrf = merged["PC1_Score"].corr(merged["Mkt-RF"])

# Standardize for time-series visualization
merged["PC1_Standardized"] = (
    (merged["PC1_Score"] - merged["PC1_Score"].mean()) / merged["PC1_Score"].std(ddof=1)
)

merged["Mkt_RF_Standardized"] = (
    (merged["Mkt-RF"] - merged["Mkt-RF"].mean()) / merged["Mkt-RF"].std(ddof=1)
)


# =========================
# 5. Print results
# =========================
print("=" * 70)
print("PC1 and Market Factor Analysis")
print("=" * 70)
print(f"Number of merged monthly observations: {len(merged)}")
print(f"Correlation between PC1 score and Mkt-RF: {corr_pc1_mktrf:.4f}")
print()

print("PC1 loadings:")
for name, loading in zip(industry_cols, pc1_loading):
    print(f"{name:>5s}: {loading:.4f}")


# Save numerical results
result_path = NOTES_DIR / "pc1_market_factor_results.csv"
merged.to_csv(result_path, index=False)
print()
print(f"Saved: {result_path}")


# =========================
# 6. Figure 11: PC1 vs Mkt-RF
# =========================
fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8))

# Panel A: standardized time series
ax = axes[0]

ax.plot(
    merged["Date"],
    merged["PC1_Standardized"],
    linewidth=2.0,
    alpha=0.9,
    color=METHOD_COLORS["PC1 Score"],
    label="PC1 Score"
)

ax.plot(
    merged["Date"],
    merged["Mkt_RF_Standardized"],
    linewidth=2.0,
    alpha=0.9,
    color=METHOD_COLORS["Mkt-RF"],
    label="Mkt-RF"
)

ax.set_title("A. Standardized time series", pad=9)
ax.set_xlabel("Date")
ax.set_ylabel("Standardized Value")
ax.xaxis.set_major_locator(mdates.YearLocator(base=2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
add_light_grid(ax, axis="y")
ax.legend(frameon=False, loc="upper left")


# Panel B: scatter plot
ax = axes[1]

x = merged["Mkt-RF"]
y = merged["PC1_Score"]

ax.scatter(
    x,
    y,
    s=30,
    alpha=0.78,
    color=METHOD_COLORS["PC1 Score"],
    edgecolor="white",
    linewidth=0.4
)

# Regression line
coef = np.polyfit(x, y, deg=1)
x_line = np.linspace(x.min(), x.max(), 100)
y_line = coef[0] * x_line + coef[1]

ax.plot(
    x_line,
    y_line,
    linewidth=1.8,
    alpha=0.9,
    color=METHOD_COLORS["Mkt-RF"]
)

ax.set_title(f"B. PC1 score vs Mkt-RF (corr. = {corr_pc1_mktrf:.2f})", pad=9)
ax.set_xlabel("Mkt-RF monthly return")
ax.set_ylabel("PC1 Score")
format_percent_axis(ax, axis="x", decimals=0)
add_light_grid(ax, axis="both")

figure_path = FIGURE_DIR / "figure_11_pc1_market_factor.png"
save_figure(fig, figure_path)
