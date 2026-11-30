# ==========================================
# Rolling-Window Minimum-Variance Portfolio
# 10 Industry Portfolios
#
# Rolling window: 36 months
#
# Outputs:
# 1) notes/rolling_min_variance_returns.csv
# 2) notes/rolling_min_variance_weights.csv
# 3) notes/rolling_min_variance_summary.csv
# 4) figures/figure_14_rolling_cumulative_returns.png
# 5) figures/figure_15_rolling_risk_comparison.png
# 6) figures/figure_16_rolling_weights.png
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
    INDUSTRY_COLORS,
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

FIGURE_DIR = RUN_DIR / "figures"
NOTES_DIR = RUN_DIR / "notes"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
NOTES_DIR.mkdir(parents=True, exist_ok=True)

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
returns = df[industry_cols] / 100.0
returns.index = df["Date"]


# =========================
# 2. Helper functions
# =========================
def portfolio_variance(weights, cov):
    return weights @ cov @ weights


def solve_min_variance(cov_matrix, n_assets):
    constraints = ({
        "type": "eq",
        "fun": lambda w: np.sum(w) - 1
    },)

    bounds = tuple((0, 1) for _ in range(n_assets))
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
        raise RuntimeError(f"Optimization failed: {result.message}")

    return result.x


def max_drawdown(return_series):
    cumulative = (1 + return_series).cumprod()
    running_max = cumulative.cummax()
    drawdown = cumulative / running_max - 1
    return drawdown.min()


def performance_metrics(return_series):
    annualized_return = return_series.mean() * 12
    annualized_volatility = return_series.std(ddof=1) * np.sqrt(12)
    sharpe_ratio = (
        annualized_return / annualized_volatility
        if annualized_volatility != 0 else np.nan
    )
    mdd = max_drawdown(return_series)
    final_wealth = (1 + return_series).cumprod().iloc[-1]

    return {
        "Annualized Return": annualized_return,
        "Annualized Volatility": annualized_volatility,
        "Sharpe Ratio": sharpe_ratio,
        "Max Drawdown": mdd,
        "Final Cumulative Wealth": final_wealth
    }


# =========================
# 3. Rolling-window minimum-variance strategy
# =========================
window = 36
n_assets = len(industry_cols)

if len(returns) <= window:
    raise ValueError("Not enough observations for the selected rolling window.")

w_equal = np.ones(n_assets) / n_assets

rolling_dates = []
rolling_mvp_returns = []
equal_returns = []
rolling_weights = []

for i in range(window, len(returns)):
    estimation_window = returns.iloc[i - window:i]
    current_return = returns.iloc[i]

    cov_matrix = estimation_window.cov().values

    w_mvp = solve_min_variance(cov_matrix, n_assets)

    mvp_ret = current_return.values @ w_mvp
    eq_ret = current_return.values @ w_equal

    rolling_dates.append(returns.index[i])
    rolling_mvp_returns.append(mvp_ret)
    equal_returns.append(eq_ret)
    rolling_weights.append(w_mvp)


rolling_result = pd.DataFrame({
    "Date": rolling_dates,
    "Equal_Weight_Return": equal_returns,
    "Rolling_MinVar_Return": rolling_mvp_returns
})

rolling_result.set_index("Date", inplace=True)

weights_df = pd.DataFrame(
    rolling_weights,
    index=rolling_dates,
    columns=industry_cols
)

# =========================
# 4. Performance metrics
# =========================
equal_series = rolling_result["Equal_Weight_Return"]
rolling_mvp_series = rolling_result["Rolling_MinVar_Return"]

summary = pd.DataFrame({
    "Rolling Period Equal Weight": performance_metrics(equal_series),
    "Rolling Window Min Variance": performance_metrics(rolling_mvp_series)
}).T

monthly_vol_equal = equal_series.std(ddof=1)
monthly_vol_mvp = rolling_mvp_series.std(ddof=1)
monthly_risk_reduction = (monthly_vol_equal - monthly_vol_mvp) / monthly_vol_equal

# Save results
returns_path = NOTES_DIR / "rolling_min_variance_returns.csv"
weights_path = NOTES_DIR / "rolling_min_variance_weights.csv"
summary_path = NOTES_DIR / "rolling_min_variance_summary.csv"

rolling_result.to_csv(returns_path)
weights_df.to_csv(weights_path)
summary.to_csv(summary_path)

# =========================
# 5. Print results
# =========================
print("=" * 80)
print("Rolling-Window Minimum-Variance Portfolio")
print("=" * 80)
print(f"Rolling window length: {window} months")
print(f"Evaluation period: {rolling_result.index.min().strftime('%Y.%m')}–{rolling_result.index.max().strftime('%Y.%m')}")
print(f"Number of evaluation months: {len(rolling_result)}")
print()

print("=" * 80)
print("Performance Summary")
print("=" * 80)
print(summary.to_string())
print()

print("=" * 80)
print("Monthly Risk Comparison")
print("=" * 80)
print(f"Equal-weight monthly volatility        = {monthly_vol_equal:.8f}")
print(f"Rolling min-variance monthly volatility = {monthly_vol_mvp:.8f}")
print(f"Monthly volatility reduction            = {monthly_risk_reduction:.2%}")
print()

print("=" * 80)
print("Average Rolling Weights")
print("=" * 80)
avg_weights = weights_df.mean()
for name, weight in avg_weights.items():
    print(f"{name:>5s}: {weight:.4f}")

print()
print(f"Saved: {returns_path}")
print(f"Saved: {weights_path}")
print(f"Saved: {summary_path}")


# =========================
# 6. Figure 14: Rolling cumulative returns
# =========================
equal_cum = (1 + equal_series).cumprod()
rolling_mvp_cum = (1 + rolling_mvp_series).cumprod()

fig, ax = plt.subplots(figsize=(8.0, 5.0))

ax.plot(
    equal_cum.index,
    equal_cum,
    linewidth=2.4,
    alpha=0.9,
    color=METHOD_COLORS["Equal Weight"],
    label="Equal Weight"
)

ax.plot(
    rolling_mvp_cum.index,
    rolling_mvp_cum,
    linewidth=2.4,
    alpha=0.9,
    color=METHOD_COLORS["Rolling Min Variance"],
    label="Rolling Min Variance"
)

ax.set_title("Rolling-window strategy: cumulative returns", pad=10)
ax.set_xlabel("Date")
ax.set_ylabel("Cumulative wealth")
ax.xaxis.set_major_locator(mdates.YearLocator(base=1))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
add_light_grid(ax, axis="y")
ax.legend(frameon=False, loc="upper left")

cum_path = FIGURE_DIR / "figure_14_rolling_cumulative_returns.png"
save_figure(fig, cum_path)


# =========================
# 7. Figure 15: Rolling risk comparison
# =========================
fig, ax = plt.subplots(figsize=(5.9, 4.4))

portfolio_names = ["Equal Weight", "Rolling Min Variance"]
vol_values = [monthly_vol_equal, monthly_vol_mvp]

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

ax.set_title("Rolling-window monthly risk comparison", pad=10)
ax.set_ylabel("Monthly Volatility")
format_percent_axis(ax, axis="y", decimals=1)
ax.set_ylim(0, max(vol_values) * 1.22)
add_light_grid(ax, axis="y")

risk_path = FIGURE_DIR / "figure_15_rolling_risk_comparison.png"
save_figure(fig, risk_path)


# =========================
# 8. Figure 16: Rolling portfolio weights
# =========================
fig, ax = plt.subplots(figsize=(10.0, 5.6))

ax.stackplot(
    weights_df.index,
    [weights_df[col] for col in industry_cols],
    labels=[pretty_names[c] for c in industry_cols],
    colors=INDUSTRY_COLORS,
    alpha=0.85
)

ax.set_title("Time-varying weights of rolling minimum-variance portfolio", pad=10)
ax.set_xlabel("Date")
ax.set_ylabel("Portfolio Weight")
ax.set_ylim(0, 1)
ax.xaxis.set_major_locator(mdates.YearLocator(base=1))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
format_percent_axis(ax, axis="y", decimals=0)

ax.legend(
    ncol=2,
    frameon=False,
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    borderaxespad=0
)

weights_fig_path = FIGURE_DIR / "figure_16_rolling_weights.png"
save_figure(fig, weights_fig_path)
