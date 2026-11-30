# ==========================================
# Performance Summary and Sharpe Ratio
# 10 Industry Portfolios
#
# Outputs:
# 1) notes/performance_summary.csv
# 2) figure_9_risk_return_scatter.png
# 3) figure_10_performance_summary_table.png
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
    monthly_mean = return_series.mean()
    monthly_vol = return_series.std(ddof=1)

    annualized_return = monthly_mean * 12
    annualized_vol = monthly_vol * np.sqrt(12)

    sharpe_ratio = annualized_return / annualized_vol if annualized_vol != 0 else np.nan
    mdd = max_drawdown(return_series)

    final_cumulative_wealth = (1 + return_series).cumprod().iloc[-1]

    return {
        "Annualized Return": annualized_return,
        "Annualized Volatility": annualized_vol,
        "Sharpe Ratio": sharpe_ratio,
        "Max Drawdown": mdd,
        "Final Cumulative Wealth": final_cumulative_wealth
    }


# =========================
# 3. Construct portfolios
# =========================
n_assets = len(industry_cols)
w_equal = np.ones(n_assets) / n_assets

# Full-sample minimum-variance portfolio
full_cov = returns.cov().values
w_full_mvp = solve_min_variance(full_cov, n_assets)

full_equal_returns = returns @ w_equal
full_mvp_returns = returns @ w_full_mvp

# Out-of-sample portfolio
train_returns = returns.loc["2016-01-01":"2023-12-31"]
test_returns = returns.loc["2024-01-01":"2025-12-31"]

train_cov = train_returns.cov().values
w_oos_mvp = solve_min_variance(train_cov, n_assets)

oos_equal_returns = test_returns @ w_equal
oos_mvp_returns = test_returns @ w_oos_mvp


# =========================
# 4. Compute performance summary
# =========================
summary = pd.DataFrame({
    "Full Sample Equal Weight": performance_metrics(full_equal_returns),
    "Full Sample Min Variance": performance_metrics(full_mvp_returns),
    "OOS Equal Weight": performance_metrics(oos_equal_returns),
    "OOS Min Variance": performance_metrics(oos_mvp_returns),
}).T

summary_path = NOTES_DIR / "performance_summary.csv"
summary.to_csv(summary_path)

print("=" * 80)
print("Performance Summary")
print("=" * 80)
print(summary.to_string())
print()
print(f"Saved: {summary_path}")


# =========================
# 5. Figure 9: Risk-return scatter plot
# =========================
fig, ax = plt.subplots(figsize=(7.0, 5.0))

x = summary["Annualized Volatility"]
y = summary["Annualized Return"]

scatter_colors = [
    METHOD_COLORS["Equal Weight"],
    METHOD_COLORS["Minimum Variance"],
    METHOD_COLORS["Equal Weight"],
    METHOD_COLORS["Minimum Variance"],
]

ax.scatter(x, y, s=58, alpha=0.9, color=scatter_colors, edgecolor="white", linewidth=0.6)

label_offsets = {
    "Full Sample Equal Weight": (8, 7),
    "Full Sample Min Variance": (8, -13),
    "OOS Equal Weight": (8, 7),
    "OOS Min Variance": (8, -13),
}

for name in summary.index:
    ax.annotate(
        name,
        xy=(summary.loc[name, "Annualized Volatility"],
            summary.loc[name, "Annualized Return"]),
        xytext=label_offsets.get(name, (8, 6)),
        textcoords="offset points",
        fontsize=8
    )

ax.set_title("Risk-return comparison of portfolio strategies", pad=10)
ax.set_xlabel("Annualized Volatility")
ax.set_ylabel("Annualized Return")
format_percent_axis(ax, axis="x", decimals=0)
format_percent_axis(ax, axis="y", decimals=0)
ax.margins(x=0.18, y=0.22)

add_light_grid(ax, axis="both")

scatter_path = FIGURE_DIR / "figure_9_risk_return_scatter.png"
save_figure(fig, scatter_path)


# =========================
# 6. Figure 10: Performance summary table
# =========================
display_summary = summary.copy()

display_summary["Annualized Return"] = display_summary["Annualized Return"].map(lambda x: f"{x:.2%}")
display_summary["Annualized Volatility"] = display_summary["Annualized Volatility"].map(lambda x: f"{x:.2%}")
display_summary["Sharpe Ratio"] = display_summary["Sharpe Ratio"].map(lambda x: f"{x:.2f}")
display_summary["Max Drawdown"] = display_summary["Max Drawdown"].map(lambda x: f"{x:.2%}")
display_summary["Final Cumulative Wealth"] = display_summary["Final Cumulative Wealth"].map(lambda x: f"{x:.3f}")

fig, ax = plt.subplots(figsize=(10.8, 2.8))
ax.axis("off")

table = ax.table(
    cellText=display_summary.values,
    rowLabels=display_summary.index,
    colLabels=display_summary.columns,
    cellLoc="center",
    rowLoc="center",
    loc="center",
    bbox=[0.12, 0.04, 0.86, 0.72],
)

table.auto_set_font_size(False)
table.set_fontsize(8.2)
table.scale(1, 1.20)
table.auto_set_column_width(col=list(range(len(display_summary.columns))))

for (row, col), cell in table.get_celld().items():
    cell.set_edgecolor("#D8DEE8")
    cell.set_linewidth(0.45)
    if row == 0:
        cell.set_facecolor("#EEF2F7")
        cell.set_text_props(weight="semibold")
    elif col == -1:
        cell.set_facecolor("#F8FAFC")
        cell.set_text_props(weight="semibold")
    else:
        cell.set_facecolor("white")

ax.set_title("Performance summary of portfolio strategies", pad=7)

table_path = FIGURE_DIR / "figure_10_performance_summary_table.png"
save_figure(fig, table_path)
