# ==========================================
# Maximum Sharpe Portfolio and Efficient Frontier
# 10 Industry Portfolios + Fama/French RF
#
# Outputs:
# 1) notes/max_sharpe_portfolio_summary.csv
# 2) notes/max_sharpe_portfolio_weights.csv
# 3) figures/figure_17_efficient_frontier.png
# 4) figures/figure_18_max_sharpe_weights.png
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
    Read monthly Fama/French 3 Factors CSV file.

    Expected columns:
    Date, Mkt-RF, SMB, HML, RF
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
rf = ff3.set_index("Date")["RF"].reindex(returns.index)

if rf.isna().any():
    missing_dates = rf[rf.isna()].index
    raise ValueError(f"RF has missing values for these dates:\n{missing_dates}")


# =========================
# 3. Helper functions
# =========================
def portfolio_return(weights, mean_returns):
    return weights @ mean_returns


def portfolio_variance(weights, cov_matrix):
    return weights @ cov_matrix @ weights


def portfolio_volatility(weights, cov_matrix):
    return np.sqrt(portfolio_variance(weights, cov_matrix))


def max_drawdown(return_series):
    cumulative = (1 + return_series).cumprod()
    running_max = cumulative.cummax()
    drawdown = cumulative / running_max - 1
    return drawdown.min()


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
        raise RuntimeError(f"Minimum-variance optimization failed: {result.message}")

    return result.x


def negative_sharpe(weights, mean_returns, cov_matrix, mean_rf):
    """
    Negative monthly Sharpe ratio.

    Sharpe = (w^T mu - rf) / sqrt(w^T Sigma w)
    """
    ret = portfolio_return(weights, mean_returns)
    vol = portfolio_volatility(weights, cov_matrix)

    if vol == 0:
        return 1e6

    sharpe = (ret - mean_rf) / vol
    return -sharpe


def solve_max_sharpe(mean_returns, cov_matrix, mean_rf, n_assets):
    constraints = ({
        "type": "eq",
        "fun": lambda w: np.sum(w) - 1
    },)

    bounds = tuple((0, 1) for _ in range(n_assets))
    w0 = np.ones(n_assets) / n_assets

    result = minimize(
        negative_sharpe,
        w0,
        args=(mean_returns, cov_matrix, mean_rf),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints
    )

    if not result.success:
        raise RuntimeError(f"Maximum-Sharpe optimization failed: {result.message}")

    return result.x


def performance_metrics(return_series, rf_series):
    aligned = pd.concat([return_series, rf_series], axis=1).dropna()
    aligned.columns = ["Return", "RF"]

    raw_returns = aligned["Return"]
    excess_returns = aligned["Return"] - aligned["RF"]

    annualized_return = raw_returns.mean() * 12
    annualized_excess_return = excess_returns.mean() * 12
    annualized_volatility = raw_returns.std(ddof=1) * np.sqrt(12)

    # Use excess return volatility for consistency with RF-corrected performance script.
    annualized_excess_vol = excess_returns.std(ddof=1) * np.sqrt(12)

    rf_corrected_sharpe = (
        annualized_excess_return / annualized_excess_vol
        if annualized_excess_vol != 0 else np.nan
    )

    mdd = max_drawdown(raw_returns)
    final_wealth = (1 + raw_returns).cumprod().iloc[-1]

    return {
        "Annualized Return": annualized_return,
        "Annualized Excess Return": annualized_excess_return,
        "Annualized Volatility": annualized_volatility,
        "RF-Corrected Sharpe": rf_corrected_sharpe,
        "Max Drawdown": mdd,
        "Final Cumulative Wealth": final_wealth
    }


# =========================
# 4. Portfolio optimization
# =========================
n_assets = len(industry_cols)

mean_returns = returns.mean().values
cov_matrix = returns.cov().values
mean_rf = rf.mean()

w_equal = np.ones(n_assets) / n_assets
w_minvar = solve_min_variance(cov_matrix, n_assets)
w_maxsharpe = solve_max_sharpe(mean_returns, cov_matrix, mean_rf, n_assets)

equal_returns = returns @ w_equal
minvar_returns = returns @ w_minvar
maxsharpe_returns = returns @ w_maxsharpe


# =========================
# 5. Performance summary
# =========================
summary = pd.DataFrame({
    "Equal Weight": performance_metrics(equal_returns, rf),
    "Minimum Variance": performance_metrics(minvar_returns, rf),
    "Maximum Sharpe": performance_metrics(maxsharpe_returns, rf),
}).T

summary_path = NOTES_DIR / "max_sharpe_portfolio_summary.csv"
weights_path = NOTES_DIR / "max_sharpe_portfolio_weights.csv"

weights_df = pd.DataFrame({
    "Industry": industry_cols,
    "Equal Weight": w_equal,
    "Minimum Variance": w_minvar,
    "Maximum Sharpe": w_maxsharpe,
})

summary.to_csv(summary_path)
weights_df.to_csv(weights_path, index=False)

print("=" * 100)
print("Maximum Sharpe Portfolio and Efficient Frontier")
print("=" * 100)
print(summary.to_string())
print()

print("=" * 100)
print("Portfolio Weights")
print("=" * 100)
print(weights_df.to_string(index=False))
print()

print(f"Saved: {summary_path}")
print(f"Saved: {weights_path}")


# =========================
# 6. Efficient frontier
# =========================
def solve_min_variance_for_target_return(target_return, mean_returns, cov_matrix, n_assets):
    constraints = (
        {
            "type": "eq",
            "fun": lambda w: np.sum(w) - 1
        },
        {
            "type": "eq",
            "fun": lambda w: portfolio_return(w, mean_returns) - target_return
        }
    )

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

    return result


asset_monthly_means = mean_returns

target_returns = np.linspace(
    asset_monthly_means.min(),
    asset_monthly_means.max(),
    80
)

frontier_vols = []
frontier_rets = []

for target in target_returns:
    result = solve_min_variance_for_target_return(
        target,
        mean_returns,
        cov_matrix,
        n_assets
    )

    if result.success:
        w = result.x
        frontier_vols.append(portfolio_volatility(w, cov_matrix) * np.sqrt(12))
        frontier_rets.append(portfolio_return(w, mean_returns) * 12)

frontier_df = pd.DataFrame({
    "Annualized Volatility": frontier_vols,
    "Annualized Return": frontier_rets
})

frontier_path = NOTES_DIR / "efficient_frontier_points.csv"
frontier_df.to_csv(frontier_path, index=False)
print(f"Saved: {frontier_path}")


# =========================
# 7. Figure 17: Efficient frontier
# =========================
fig, ax = plt.subplots(figsize=(8.5, 5.8))

# Efficient frontier
ax.plot(
    frontier_df["Annualized Volatility"],
    frontier_df["Annualized Return"],
    linewidth=2.0,
    alpha=0.9,
    color=METHOD_COLORS["Efficient Frontier"],
    label="Minimum-variance frontier"
)

# Individual industries
asset_annual_returns = returns.mean() * 12
asset_annual_vols = returns.std(ddof=1) * np.sqrt(12)

ax.scatter(
    asset_annual_vols,
    asset_annual_returns,
    s=44,
    alpha=0.75,
    color=METHOD_COLORS["Industries"],
    edgecolor="white",
    linewidth=0.5,
    label="Industries"
)

industry_offsets = {
    "NoDur": (5, 5),
    "Durbl": (5, -11),
    "Manuf": (-8, 13),
    "Enrgy": (5, 5),
    "HiTec": (5, 5),
    "Telcm": (5, -11),
    "Shops": (5, 12),
    "Hlth": (5, -11),
    "Utils": (5, 5),
    "Other": (5, -13),
}

industry_align = {
    "Manuf": "right",
}

for col in industry_cols:
    ax.annotate(
        col,
        xy=(asset_annual_vols[col], asset_annual_returns[col]),
        xytext=industry_offsets.get(col, (5, 4)),
        textcoords="offset points",
        fontsize=7.7,
        ha=industry_align.get(col, "left")
    )


# Special portfolios
special_portfolios = {
    "Equal Weight": equal_returns,
    "Min Variance": minvar_returns,
    "Max Sharpe": maxsharpe_returns,
}

special_markers = {
    "Equal Weight": "o",
    "Min Variance": "s",
    "Max Sharpe": "*",
}

special_colors = {
    "Equal Weight": METHOD_COLORS["Equal Weight"],
    "Min Variance": METHOD_COLORS["Minimum Variance"],
    "Max Sharpe": METHOD_COLORS["Maximum Sharpe"],
}

special_offsets = {
    "Equal Weight": (-9, 9),
    "Min Variance": (8, -14),
    "Max Sharpe": (8, 8),
}

special_align = {
    "Equal Weight": "right",
}

special_sizes = {
    "Equal Weight": 90,
    "Min Variance": 100,
    "Max Sharpe": 170,
}

for name, ret_series in special_portfolios.items():
    ann_ret = ret_series.mean() * 12
    ann_vol = ret_series.std(ddof=1) * np.sqrt(12)

    ax.scatter(
        ann_vol,
        ann_ret,
        s=special_sizes[name],
        marker=special_markers[name],
        color=special_colors[name],
        edgecolor="white",
        linewidth=0.7,
        alpha=0.95,
        label=name
    )

    ax.annotate(
        name,
        xy=(ann_vol, ann_ret),
        xytext=special_offsets.get(name, (8, 8)),
        textcoords="offset points",
        fontsize=8.2,
        ha=special_align.get(name, "left")
    )

ax.set_title("Minimum-variance frontier and portfolio choices", pad=10)
ax.set_xlabel("Annualized Volatility")
ax.set_ylabel("Annualized Return")
format_percent_axis(ax, axis="x", decimals=0)
format_percent_axis(ax, axis="y", decimals=0)
ax.margins(x=0.12, y=0.16)

add_light_grid(ax, axis="both")
ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5), borderaxespad=0)

frontier_fig_path = FIGURE_DIR / "figure_17_efficient_frontier.png"
save_figure(fig, frontier_fig_path)


# =========================
# 8. Figure 18: Maximum Sharpe weights
# =========================
fig, ax = plt.subplots(figsize=(8.2, 5.0))

bars = ax.bar(
    [pretty_names[c] for c in industry_cols],
    w_maxsharpe,
    width=0.65,
    color=INDUSTRY_COLORS,
    alpha=0.92
)

for bar, value in zip(bars, w_maxsharpe):
    label_y = value + 0.006 if value > 0.001 else 0.006
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        label_y,
        f"{value:.0%}",
        ha="center",
        va="bottom",
        fontsize=8.2
    )

ax.set_title("Maximum-Sharpe portfolio weights", pad=10)
ax.set_xlabel("Industries")
ax.set_ylabel("Portfolio Weight")
ax.set_ylim(0, max(w_maxsharpe) + 0.08)
format_percent_axis(ax, axis="y", decimals=0)
add_light_grid(ax, axis="y")

plt.xticks(rotation=30, ha="right")

weights_fig_path = FIGURE_DIR / "figure_18_max_sharpe_weights.png"
save_figure(fig, weights_fig_path)
