# ==========================================
# Minimum-Variance Portfolio Analysis
# 10 Industry Portfolios
#
# Outputs:
# 1) figure_5_risk_comparison.png
# 2) figure_6_min_variance_weights.png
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
from scipy.optimize import minimize
from plot_style import (
    BAR_ACCENT,
    BAR_COLOR,
    INDUSTRY_COLORS,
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
# 1. Read and prepare data
# =========================
df = pd.read_csv(DATA_FILE)

df["Date"] = pd.to_datetime(df["Date"].astype(str), format="%Y%m")

for col in industry_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

if df[industry_cols].isna().any().any():
    missing_info = df[industry_cols].isna().sum()
    raise ValueError(f"数据中存在缺失值，请先检查：\n{missing_info}")

# Kenneth French returns are in percentage form.
# Convert percentage returns into decimal returns.
returns = df[industry_cols] / 100.0
returns.index = df["Date"]


# =========================
# 2. Covariance matrix
# =========================
cov_matrix = returns.cov().values
n_assets = len(industry_cols)


# =========================
# 3. Equal-weight portfolio
# =========================
w_equal = np.ones(n_assets) / n_assets

var_equal = w_equal @ cov_matrix @ w_equal
vol_equal = np.sqrt(var_equal)


# =========================
# 4. Minimum-variance portfolio
# =========================
def portfolio_variance(weights, cov):
    return weights @ cov @ weights


# Constraint: sum of weights = 1
constraints = ({
    "type": "eq",
    "fun": lambda w: np.sum(w) - 1
},)

# Bounds: no short-selling
bounds = tuple((0, 1) for _ in range(n_assets))

# Initial guess: equal weights
w0 = np.ones(n_assets) / n_assets

result = minimize(
    portfolio_variance,
    w0,
    args=(cov_matrix,),
    method="SLSQP",
    bounds=bounds,
    constraints=constraints
)

if not result.success:
    raise RuntimeError(f"Minimum-variance optimization failed: {result.message}")

w_mvp = result.x

var_mvp = w_mvp @ cov_matrix @ w_mvp
vol_mvp = np.sqrt(var_mvp)

risk_reduction = (vol_equal - vol_mvp) / vol_equal


# =========================
# 5. Print numerical results
# =========================
print("=" * 60)
print("Equal-weight portfolio")
print("=" * 60)
print(f"Variance   = {var_equal:.8f}")
print(f"Volatility = {vol_equal:.8f}")
print()

print("=" * 60)
print("Minimum-variance portfolio")
print("=" * 60)
print(f"Variance   = {var_mvp:.8f}")
print(f"Volatility = {vol_mvp:.8f}")
print()

print("=" * 60)
print("Minimum-variance portfolio weights")
print("=" * 60)

for name, weight in zip(industry_cols, w_mvp):
    print(f"{name:>5s}: {weight:.4f}")

print()
print("=" * 60)
print("Risk reduction")
print("=" * 60)
print(f"Volatility reduction = {risk_reduction:.2%}")


# =========================
# 6. Figure 5: Risk comparison
# =========================
fig, ax = plt.subplots(figsize=(5.7, 4.4))

portfolio_names = ["Equal Weight", "Minimum Variance"]
vol_values = [vol_equal, vol_mvp]

bars = ax.bar(
    portfolio_names,
    vol_values,
    width=0.55,
    color=[BAR_COLOR, BAR_ACCENT],
    alpha=0.92
)

for bar, value in zip(bars, vol_values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.00035,
        f"{value:.2%}",
        ha="center",
        va="bottom",
        fontsize=8.6
    )

ax.set_title("Portfolio risk comparison", pad=10)
ax.set_ylabel("Monthly Volatility")
format_percent_axis(ax, axis="y", decimals=1)
ax.set_ylim(0, max(vol_values) * 1.22)
add_light_grid(ax, axis="y")

risk_path = OUTPUT_DIR / "figure_5_risk_comparison.png"
save_figure(fig, risk_path)


# =========================
# 7. Figure 6: Minimum-variance weights
# =========================
fig, ax = plt.subplots(figsize=(8.2, 5.0))

bars = ax.bar(
    [pretty_names[c] for c in industry_cols],
    w_mvp,
    width=0.65,
    color=INDUSTRY_COLORS,
    alpha=0.92
)

for bar, value in zip(bars, w_mvp):
    label_y = value + 0.006 if value > 0.001 else 0.006
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        label_y,
        f"{value:.0%}",
        ha="center",
        va="bottom",
        fontsize=8.2
    )

ax.set_title("Minimum-variance portfolio weights", pad=10)
ax.set_xlabel("Industries")
ax.set_ylabel("Portfolio Weight")
ax.set_ylim(0, max(w_mvp) + 0.08)
format_percent_axis(ax, axis="y", decimals=0)
add_light_grid(ax, axis="y")

plt.xticks(rotation=30, ha="right")

weight_path = OUTPUT_DIR / "figure_6_min_variance_weights.png"
save_figure(fig, weight_path)
