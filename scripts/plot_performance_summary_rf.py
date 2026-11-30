# ==========================================
# RF-Corrected Performance Summary
# 10 Industry Portfolios + Fama/French RF
#
# Outputs:
# 1) notes/performance_summary_rf.csv
# 2) figures/figure_12_rf_corrected_risk_return_scatter.png
# 3) figures/figure_13_rf_corrected_performance_table.png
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
# 2. Read Fama/French 3 Factors
# =========================
def read_ff3_monthly_factors(file_path):
    """
    Read the monthly Fama/French 3 Factors CSV file.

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

        # Monthly dates should look like 201601.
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
rf = ff3.set_index("Date")["RF"]

# Match RF to the industry return period.
rf = rf.reindex(returns.index)

if rf.isna().any():
    missing_dates = rf[rf.isna()].index
    raise ValueError(f"RF has missing values for these dates:\n{missing_dates}")


# =========================
# 3. Helper functions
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


def performance_metrics(return_series, rf_series):
    """
    Compute RF-corrected performance metrics.

    Sharpe Ratio is calculated as:
    annualized excess return / annualized volatility of excess returns.
    """
    aligned = pd.concat([return_series, rf_series], axis=1).dropna()
    aligned.columns = ["Return", "RF"]

    raw_returns = aligned["Return"]
    excess_returns = aligned["Return"] - aligned["RF"]

    annualized_return = raw_returns.mean() * 12
    annualized_excess_return = excess_returns.mean() * 12

    annualized_vol = raw_returns.std(ddof=1) * np.sqrt(12)
    annualized_excess_vol = excess_returns.std(ddof=1) * np.sqrt(12)

    rf_corrected_sharpe = (
        annualized_excess_return / annualized_excess_vol
        if annualized_excess_vol != 0 else np.nan
    )

    mdd = max_drawdown(raw_returns)
    final_cumulative_wealth = (1 + raw_returns).cumprod().iloc[-1]

    return {
        "Annualized Return": annualized_return,
        "Annualized Excess Return": annualized_excess_return,
        "Annualized Volatility": annualized_vol,
        "RF-Corrected Sharpe": rf_corrected_sharpe,
        "Max Drawdown": mdd,
        "Final Cumulative Wealth": final_cumulative_wealth
    }


# =========================
# 4. Construct portfolio return series
# =========================
n_assets = len(industry_cols)
w_equal = np.ones(n_assets) / n_assets

# Full-sample minimum-variance portfolio
full_cov = returns.cov().values
w_full_mvp = solve_min_variance(full_cov, n_assets)

full_equal_returns = returns @ w_equal
full_mvp_returns = returns @ w_full_mvp

# Out-of-sample portfolios
train_returns = returns.loc["2016-01-01":"2023-12-31"]
test_returns = returns.loc["2024-01-01":"2025-12-31"]

train_cov = train_returns.cov().values
w_oos_mvp = solve_min_variance(train_cov, n_assets)

oos_equal_returns = test_returns @ w_equal
oos_mvp_returns = test_returns @ w_oos_mvp

rf_full = rf.loc[full_equal_returns.index]
rf_oos = rf.loc[oos_equal_returns.index]


# =========================
# 5. Compute RF-corrected performance summary
# =========================
summary = pd.DataFrame({
    "Full Sample Equal Weight": performance_metrics(full_equal_returns, rf_full),
    "Full Sample Min Variance": performance_metrics(full_mvp_returns, rf_full),
    "OOS Equal Weight": performance_metrics(oos_equal_returns, rf_oos),
    "OOS Min Variance": performance_metrics(oos_mvp_returns, rf_oos),
}).T

summary_path = NOTES_DIR / "performance_summary_rf.csv"
summary.to_csv(summary_path)

print("=" * 100)
print("RF-Corrected Performance Summary")
print("=" * 100)
print(summary.to_string())
print()
print(f"Saved: {summary_path}")


# =========================
# 6. Figure 12: RF-corrected risk-return scatter
# =========================
fig, ax = plt.subplots(figsize=(7.0, 5.0))

x = summary["Annualized Volatility"]
y = summary["Annualized Excess Return"]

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
        xy=(
            summary.loc[name, "Annualized Volatility"],
            summary.loc[name, "Annualized Excess Return"]
        ),
        xytext=label_offsets.get(name, (8, 6)),
        textcoords="offset points",
        fontsize=8
    )

ax.set_title("RF-corrected risk-return comparison", pad=10)
ax.set_xlabel("Annualized Volatility")
ax.set_ylabel("Annualized Excess Return")
format_percent_axis(ax, axis="x", decimals=0)
format_percent_axis(ax, axis="y", decimals=0)
ax.margins(x=0.18, y=0.22)
add_light_grid(ax, axis="both")

scatter_path = FIGURE_DIR / "figure_12_rf_corrected_risk_return_scatter.png"
save_figure(fig, scatter_path)


# =========================
# 7. Figure 13: RF-corrected performance summary table
# =========================
display_summary = summary.copy()

display_summary["Annualized Return"] = display_summary["Annualized Return"].map(lambda x: f"{x:.2%}")
display_summary["Annualized Excess Return"] = display_summary["Annualized Excess Return"].map(lambda x: f"{x:.2%}")
display_summary["Annualized Volatility"] = display_summary["Annualized Volatility"].map(lambda x: f"{x:.2%}")
display_summary["RF-Corrected Sharpe"] = display_summary["RF-Corrected Sharpe"].map(lambda x: f"{x:.2f}")
display_summary["Max Drawdown"] = display_summary["Max Drawdown"].map(lambda x: f"{x:.2%}")
display_summary["Final Cumulative Wealth"] = display_summary["Final Cumulative Wealth"].map(lambda x: f"{x:.3f}")

display_summary.index = [
    "Full sample\nEqual weight",
    "Full sample\nMin variance",
    "OOS\nEqual weight",
    "OOS\nMin variance",
]

column_labels = [
    "Ann.\nreturn",
    "Ann. excess\nreturn",
    "Ann.\nvolatility",
    "RF-corrected\nSharpe",
    "Max\ndrawdown",
    "Final\nwealth",
]

fig, ax = plt.subplots(figsize=(11.2, 3.0))
ax.axis("off")

table = ax.table(
    cellText=display_summary.values,
    rowLabels=display_summary.index,
    colLabels=column_labels,
    cellLoc="center",
    rowLoc="center",
    loc="center",
    bbox=[0.12, 0.04, 0.86, 0.72],
)

table.auto_set_font_size(False)
table.set_fontsize(8.0)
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

ax.set_title("RF-corrected performance summary", pad=7)

table_path = FIGURE_DIR / "figure_13_rf_corrected_performance_table.png"
save_figure(fig, table_path)
