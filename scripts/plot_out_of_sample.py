# ==========================================
# Out-of-Sample Test for Minimum-Variance Portfolio
# 10 Industry Portfolios
#
# Train period: 2016.01–2023.12
# Test period:  2024.01–2025.12
#
# Outputs:
# 1) figure_7_oos_cumulative_returns.png
# 2) figure_8_oos_risk_comparison.png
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
from scipy.optimize import minimize
from plot_style import (
    BAR_ACCENT,
    BAR_COLOR,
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
    raise ValueError(f"Missing values detected:\n{missing_info}")

# Kenneth French returns are in percentage form.
# Convert percentage returns into decimal returns.
returns = df[industry_cols] / 100.0
returns.index = df["Date"]


# =========================
# 2. Split train and test periods
# =========================
train_returns = returns.loc["2016-01-01":"2023-12-31"]
test_returns = returns.loc["2024-01-01":"2025-12-31"]

if train_returns.empty:
    raise ValueError("Training period is empty. Please check the Date column.")

if test_returns.empty:
    raise ValueError("Testing period is empty. Please check the Date column.")


# =========================
# 3. Minimum-variance optimization using training data
# =========================
def portfolio_variance(weights, cov):
    return weights @ cov @ weights


n_assets = len(industry_cols)

train_cov = train_returns.cov().values

w_equal = np.ones(n_assets) / n_assets

constraints = ({
    "type": "eq",
    "fun": lambda w: np.sum(w) - 1
},)

bounds = tuple((0, 1) for _ in range(n_assets))

w0 = np.ones(n_assets) / n_assets

result = minimize(
    portfolio_variance,
    w0,
    args=(train_cov,),
    method="SLSQP",
    bounds=bounds,
    constraints=constraints
)

if not result.success:
    raise RuntimeError(f"Minimum-variance optimization failed: {result.message}")

w_oos_mvp = result.x


# =========================
# 4. Apply fixed weights to test period
# =========================
equal_test_returns = test_returns @ w_equal
mvp_test_returns = test_returns @ w_oos_mvp

equal_test_var = equal_test_returns.var(ddof=1)
equal_test_vol = np.sqrt(equal_test_var)

mvp_test_var = mvp_test_returns.var(ddof=1)
mvp_test_vol = np.sqrt(mvp_test_var)

risk_reduction = (equal_test_vol - mvp_test_vol) / equal_test_vol

equal_cum = (1 + equal_test_returns).cumprod()
mvp_cum = (1 + mvp_test_returns).cumprod()


# =========================
# 5. Print numerical results
# =========================
print("=" * 60)
print("Out-of-Sample Test")
print("=" * 60)
print("Train period: 2016.01–2023.12")
print("Test period:  2024.01–2025.12")
print()

print("=" * 60)
print("Equal-weight portfolio on test period")
print("=" * 60)
print(f"Variance   = {equal_test_var:.8f}")
print(f"Volatility = {equal_test_vol:.8f}")
print(f"Final cumulative wealth = {equal_cum.iloc[-1]:.6f}")
print()

print("=" * 60)
print("Minimum-variance portfolio on test period")
print("=" * 60)
print(f"Variance   = {mvp_test_var:.8f}")
print(f"Volatility = {mvp_test_vol:.8f}")
print(f"Final cumulative wealth = {mvp_cum.iloc[-1]:.6f}")
print()

print("=" * 60)
print("Training-period minimum-variance weights")
print("=" * 60)
for name, weight in zip(industry_cols, w_oos_mvp):
    print(f"{name:>5s}: {weight:.4f}")

print()
print("=" * 60)
print("Out-of-sample risk reduction")
print("=" * 60)
print(f"Volatility reduction = {risk_reduction:.2%}")


# =========================
# 6. Figure 7: OOS cumulative returns
# =========================
fig, ax = plt.subplots(figsize=(7.8, 4.9))

ax.plot(
    equal_cum.index,
    equal_cum,
    linewidth=2.4,
    alpha=0.9,
    label="Equal Weight"
)

ax.plot(
    mvp_cum.index,
    mvp_cum,
    linewidth=2.4,
    alpha=0.9,
    label="Minimum Variance"
)

ax.set_title("Out-of-Sample Cumulative Returns (2024–2025)", pad=14)
ax.set_xlabel("Date")
ax.set_ylabel("Cumulative Wealth")
ax.lines[0].set_color(METHOD_COLORS["Equal Weight"])
ax.lines[1].set_color(METHOD_COLORS["Minimum Variance"])
ax.set_title("Out-of-sample cumulative returns (2024-2025)", pad=10)
ax.set_ylabel("Cumulative wealth")
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
add_light_grid(ax, axis="y")

ax.legend(frameon=False, loc="upper left")

cum_path = OUTPUT_DIR / "figure_7_oos_cumulative_returns.png"
save_figure(fig, cum_path)


# =========================
# 7. Figure 8: OOS risk comparison
# =========================
fig, ax = plt.subplots(figsize=(5.7, 4.4))

portfolio_names = ["Equal Weight", "Minimum Variance"]
vol_values = [equal_test_vol, mvp_test_vol]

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

ax.set_title("Out-of-sample risk comparison", pad=10)
ax.set_ylabel("Monthly Volatility")
format_percent_axis(ax, axis="y", decimals=1)
ax.set_ylim(0, max(vol_values) * 1.22)
add_light_grid(ax, axis="y")

risk_path = OUTPUT_DIR / "figure_8_oos_risk_comparison.png"
save_figure(fig, risk_path)
