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
from matplotlib import patches
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from scipy.optimize import minimize


BASE_DIR = Path(__file__).resolve().parents[1]
RUN_DIR = BASE_DIR / "outputs" / Path(__file__).stem
INDUSTRY_FILE = BASE_DIR / "data" / "industry_10_2016_2025_clean.csv"
from reproduction_paths import factor_input
OUTPUT_DIR = RUN_DIR / "figures"

DPI = 300

INDUSTRIES = [
    "NoDur", "Durbl", "Manuf", "Enrgy", "HiTec",
    "Telcm", "Shops", "Hlth", "Utils", "Other",
]

PRETTY = {
    "NoDur": "NoDur",
    "Durbl": "Durbl",
    "Manuf": "Manuf",
    "Enrgy": "Energy",
    "HiTec": "HiTec",
    "Telcm": "Telcm",
    "Shops": "Shops",
    "Hlth": "Hlth",
    "Utils": "Utils",
    "Other": "Other",
}

INK = "#1F2933"
MUTED = "#687382"
GRID = "#E7EBF1"
BASELINE = "#424B57"
TEAL = "#087E76"
TEAL_DARK = "#065D58"
TEAL_LIGHT = "#DDEFEA"
NAVY = "#243E5A"
BLUE = "#52708D"
WARM = "#B6603F"
GOLD = "#B18A4A"
PALE = "#D9E1E8"
ZERO = "#E6EAF0"


plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": DPI,
    "savefig.facecolor": "white",
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 9.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "semibold",
    "axes.labelsize": 9.5,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#4B5563",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "xtick.color": INK,
    "ytick.color": INK,
    "legend.fontsize": 8.4,
    "legend.frameon": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})
plt.rcParams["svg.fonttype"] = "none"


def save_figure(fig, stem, output_dir=None):
    output_dir = OUTPUT_DIR if output_dir is None else output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{stem}.png"
    svg_path = output_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {png_path}")
    print(f"Saved: {svg_path}")


def add_grid(ax, axis="both"):
    ax.grid(axis=axis, color=GRID, linewidth=0.65)
    ax.set_axisbelow(True)


def pct_axis(ax, axis="x", decimals=0):
    formatter = PercentFormatter(xmax=1.0, decimals=decimals)
    if axis == "x":
        ax.xaxis.set_major_formatter(formatter)
    else:
        ax.yaxis.set_major_formatter(formatter)


def read_returns():
    df = pd.read_csv(INDUSTRY_FILE)
    df["Date"] = pd.to_datetime(df["Date"].astype(str), format="%Y%m")
    for col in INDUSTRIES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df[INDUSTRIES].isna().any().any():
        raise ValueError(f"Missing industry values:\n{df[INDUSTRIES].isna().sum()}")
    returns = df[INDUSTRIES] / 100.0
    returns.index = df["Date"]
    return returns


def read_ff3_monthly_factors(path):
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    header_idx = None
    for i, line in enumerate(lines):
        if "Mkt-RF" in line and "SMB" in line and "HML" in line and "RF" in line:
            header_idx = i
            break
    if header_idx is None:
        raise ValueError("Cannot find Fama/French factor header.")

    header = [x.strip() for x in lines[header_idx].split(",")]
    if header[0] == "":
        header[0] = "Date"

    rows = []
    for line in lines[header_idx + 1:]:
        stripped = line.strip()
        if stripped == "":
            break
        first = stripped.split(",")[0].strip()
        if len(first) == 6 and first.isdigit():
            rows.append([x.strip() for x in line.split(",")])
        else:
            break

    ff = pd.DataFrame(rows, columns=header)
    ff["Date"] = pd.to_datetime(ff["Date"].astype(str), format="%Y%m")
    for col in ["Mkt-RF", "SMB", "HML", "RF"]:
        ff[col] = pd.to_numeric(ff[col], errors="coerce") / 100.0
    return ff[["Date", "Mkt-RF", "SMB", "HML", "RF"]].dropna()


def portfolio_variance(weights, cov):
    return weights @ cov @ weights


def portfolio_volatility(weights, cov):
    return np.sqrt(portfolio_variance(weights, cov))


def portfolio_return(weights, means):
    return weights @ means


def solve_min_variance(cov, n_assets):
    result = minimize(
        portfolio_variance,
        np.ones(n_assets) / n_assets,
        args=(cov,),
        method="SLSQP",
        bounds=tuple((0, 1) for _ in range(n_assets)),
        constraints=({"type": "eq", "fun": lambda w: np.sum(w) - 1},),
    )
    if not result.success:
        raise RuntimeError(f"Minimum-variance optimization failed: {result.message}")
    return result.x


def negative_sharpe(weights, mean_returns, cov, mean_rf):
    vol = portfolio_volatility(weights, cov)
    if vol == 0:
        return 1e6
    return -((portfolio_return(weights, mean_returns) - mean_rf) / vol)


def solve_max_sharpe(mean_returns, cov, mean_rf, n_assets):
    result = minimize(
        negative_sharpe,
        np.ones(n_assets) / n_assets,
        args=(mean_returns, cov, mean_rf),
        method="SLSQP",
        bounds=tuple((0, 1) for _ in range(n_assets)),
        constraints=({"type": "eq", "fun": lambda w: np.sum(w) - 1},),
    )
    if not result.success:
        raise RuntimeError(f"Maximum-Sharpe optimization failed: {result.message}")
    return result.x


def solve_frontier(mean_returns, cov, n_assets):
    targets = np.linspace(mean_returns.min(), mean_returns.max(), 80)
    rows = []
    for target in targets:
        constraints = (
            {"type": "eq", "fun": lambda w: np.sum(w) - 1},
            {"type": "eq", "fun": lambda w, t=target: portfolio_return(w, mean_returns) - t},
        )
        result = minimize(
            portfolio_variance,
            np.ones(n_assets) / n_assets,
            args=(cov,),
            method="SLSQP",
            bounds=tuple((0, 1) for _ in range(n_assets)),
            constraints=constraints,
        )
        if result.success:
            rows.append({
                "Annualized Volatility": portfolio_volatility(result.x, cov) * np.sqrt(12),
                "Annualized Return": portfolio_return(result.x, mean_returns) * 12,
            })
    return pd.DataFrame(rows)


def compute_strategy_returns(returns):
    n_assets = len(INDUSTRIES)
    w_equal = np.ones(n_assets) / n_assets
    full_cov = returns.cov().values
    w_minvar = solve_min_variance(full_cov, n_assets)

    full_equal = returns @ w_equal
    full_minvar = returns @ w_minvar
    full_vol_equal = np.sqrt(w_equal @ full_cov @ w_equal)
    full_vol_minvar = np.sqrt(w_minvar @ full_cov @ w_minvar)

    train = returns.loc["2016-01-01":"2023-12-31"]
    test = returns.loc["2024-01-01":"2025-12-31"]
    w_oos_minvar = solve_min_variance(train.cov().values, n_assets)
    oos_equal = test @ w_equal
    oos_minvar = test @ w_oos_minvar

    rolling_equal_values = []
    rolling_minvar_values = []
    window = 36
    for i in range(window, len(returns)):
        estimation_window = returns.iloc[i - window:i]
        current_return = returns.iloc[i]
        w_roll = solve_min_variance(estimation_window.cov().values, n_assets)
        rolling_equal_values.append(current_return.values @ w_equal)
        rolling_minvar_values.append(current_return.values @ w_roll)
    rolling_index = returns.index[window:]
    rolling_equal = pd.Series(rolling_equal_values, index=rolling_index)
    rolling_minvar = pd.Series(rolling_minvar_values, index=rolling_index)

    return {
        "w_equal": w_equal,
        "w_minvar": w_minvar,
        "full_equal": full_equal,
        "full_minvar": full_minvar,
        "full_vol_equal": full_vol_equal,
        "full_vol_minvar": full_vol_minvar,
        "oos_equal": oos_equal,
        "oos_minvar": oos_minvar,
        "rolling_equal": rolling_equal,
        "rolling_minvar": rolling_minvar,
    }


def plot_pca_explained_variance(returns, *, output_dir=None):
    cov = returns.cov()
    eigvals, _ = np.linalg.eigh(cov)
    eigvals = eigvals[np.argsort(eigvals)[::-1]]
    evr = eigvals / eigvals.sum()
    cumulative = np.cumsum(evr)
    x = np.arange(len(evr))
    labels = [f"PC{i}" for i in range(1, len(evr) + 1)]

    fig, ax = plt.subplots(figsize=(8.15, 4.85), constrained_layout=True)
    ax.axvspan(-0.48, 2.48, color="#EDF4F6", zorder=0)
    colors = ["#183A59", "#6487A2", "#91AFC2"] + ["#D6E0E8"] * 7
    bars = ax.bar(
        x, evr, width=0.60, color=colors, edgecolor="white", linewidth=0.9,
        zorder=3, label="Individual explained variance",
    )
    line = ax.plot(
        x, cumulative, color=WARM, linewidth=2.0, marker="o", markersize=4.2,
        zorder=4, label="Cumulative explained variance",
    )[0]

    ax.text(
        0.055, 0.865, f"PC1 dominates\n{evr[0]:.2%}",
        transform=ax.transAxes, ha="left", va="center", fontsize=9.2,
        color="#183A59", weight="semibold",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white",
              "edgecolor": "none", "alpha": 0.86},
        zorder=6,
    )
    ax.annotate(
        f"PC1-PC2\n{cumulative[1]:.2%}",
        xy=(x[1], cumulative[1]), xytext=(1.25, 0.71),
        ha="center", va="center", fontsize=8.8, color=WARM,
        arrowprops={"arrowstyle": "-", "lw": 0.8, "color": WARM,
                    "shrinkA": 2, "shrinkB": 5},
    )
    ax.annotate(
        f"PC1-PC3\n{cumulative[2]:.2%}",
        xy=(x[2], cumulative[2]), xytext=(2.65, 0.83),
        ha="left", va="center", fontsize=9.0, color=WARM, weight="semibold",
        arrowprops={"arrowstyle": "-", "lw": 0.8, "color": WARM,
                    "shrinkA": 2, "shrinkB": 5},
    )
    ax.text(x[-1], cumulative[-1] - 0.035, f"{cumulative[-1]:.2%}",
            ha="center", va="top", fontsize=7.6, color=MUTED)

    for idx in range(3, len(evr)):
        ax.text(
            x[idx], evr[idx] + 0.012, f"{evr[idx]:.2%}",
            ha="center", va="bottom", fontsize=7.4, color=MUTED,
        )

    ax.text(
        6.6, 0.145, "Later PCs each add only\nsmall marginal variance",
        ha="center", va="center", fontsize=8.1, color=MUTED,
    )
    ax.set_title("Explained variance is concentrated in the first components", pad=8)
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Share of total variance")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.08)
    pct_axis(ax, "y", decimals=0)
    add_grid(ax, "y")
    ax.legend(handles=[bars, line], loc="upper right", bbox_to_anchor=(0.985, 0.73),
              handlelength=1.6, labelspacing=0.45)
    save_figure(fig, "figure_3_pca_explained_variance", output_dir)


def plot_in_sample_risk(metrics, *, output_dir=None):
    baseline = metrics["full_vol_equal"]
    optimized = metrics["full_vol_minvar"]
    reduction = (baseline - optimized) / baseline

    fig, ax = plt.subplots(figsize=(6.65, 3.15), constrained_layout=True)
    y = np.array([1, 0])
    values = [baseline, optimized]
    labels = ["Equal weight", "Minimum variance"]
    colors = [BASELINE, TEAL]

    ax.barh(y, values, height=0.42, color=colors, edgecolor="white", linewidth=0.8)
    ax.barh(0, baseline - optimized, left=optimized, height=0.42,
            color=TEAL_LIGHT, edgecolor="white", linewidth=0.8)
    ax.text(optimized + (baseline - optimized) * 0.54, 0, "risk reduced",
            ha="center", va="center", fontsize=7.4, color=TEAL_DARK)

    for yi, value, label, color in zip(y, values, labels, colors):
        ax.text(-0.00035, yi, label, ha="right", va="center",
                fontsize=9.1, color=INK, weight="semibold")
        ax.text(value - 0.00042, yi, f"{value:.2%}", ha="right", va="center",
                fontsize=9.0, color="white", weight="semibold")

    bracket_y = 0.48
    ax.plot([optimized, baseline], [bracket_y, bracket_y], color=TEAL_DARK, linewidth=1.15)
    ax.plot([optimized, optimized], [bracket_y - 0.055, bracket_y + 0.055],
            color=TEAL_DARK, linewidth=1.15)
    ax.plot([baseline, baseline], [bracket_y - 0.055, bracket_y + 0.055],
            color=TEAL_DARK, linewidth=1.15)
    ax.text((optimized + baseline) / 2, bracket_y + 0.13, f"{reduction:.2%} lower volatility",
            ha="center", va="bottom", fontsize=10.2, color=TEAL_DARK, weight="semibold")
    ax.set_title("In-sample risk reduction", loc="left", pad=8)
    ax.set_xlabel("Monthly volatility")
    ax.set_yticks([])
    ax.set_ylim(-0.45, 1.48)
    ax.set_xlim(0, baseline * 1.24)
    pct_axis(ax, "x", decimals=1)
    add_grid(ax, "x")
    for spine in ["left", "right", "top"]:
        ax.spines[spine].set_visible(False)
    save_figure(fig, "figure_5_risk_comparison", output_dir)


def plot_oos_risk(metrics, *, output_dir=None):
    baseline = metrics["oos_equal"].std(ddof=1)
    optimized = metrics["oos_minvar"].std(ddof=1)
    reduction = (baseline - optimized) / baseline

    fig, ax = plt.subplots(figsize=(5.35, 4.2), constrained_layout=True)
    x = np.array([0, 1])
    y = np.array([baseline, optimized])
    ax.plot(x, y, color="#A7B0BA", linewidth=2.1, zorder=1)
    ax.scatter([x[0]], [y[0]], s=120, color=BASELINE, edgecolor="white", linewidth=0.9, zorder=3)
    ax.scatter([x[1]], [y[1]], s=135, color=TEAL, edgecolor="white", linewidth=0.9, zorder=3)

    label_box = {"boxstyle": "round,pad=0.24", "fc": "white", "ec": "none", "alpha": 0.92}
    ax.annotate(
        f"Equal weight\n{baseline:.2%}",
        xy=(x[0], y[0]), xytext=(0.18, baseline + 0.00035),
        textcoords="data", ha="left", va="bottom",
        fontsize=9.0, color=BASELINE, weight="semibold", bbox=label_box,
        arrowprops={"arrowstyle": "-", "lw": 0.75, "color": BASELINE,
                    "shrinkA": 5, "shrinkB": 5},
    )
    ax.annotate(
        f"Minimum variance\n{optimized:.2%}",
        xy=(x[1], y[1]), xytext=(1.12, optimized - 0.00015),
        textcoords="data", ha="left", va="top",
        fontsize=9.0, color=TEAL_DARK, weight="semibold", bbox=label_box,
        arrowprops={"arrowstyle": "-", "lw": 0.75, "color": TEAL_DARK,
                    "shrinkA": 5, "shrinkB": 5},
    )
    ax.text(
        0.52, 0.90, f"{reduction:.2%} lower volatility",
        transform=ax.transAxes, ha="center", va="center",
        fontsize=10.0, color=TEAL_DARK, weight="semibold",
        bbox={"boxstyle": "round,pad=0.32", "fc": "#EEF7F4", "ec": "none"},
    )

    ax.set_title("Out-of-sample risk reduction\nJan 2024–Dec 2025", loc="left", pad=8)
    ax.set_ylabel("Monthly volatility")
    ax.set_xticks(x)
    ax.set_xticklabels(["Benchmark", "Optimized"])
    ax.set_xlim(-0.18, 1.42)
    ax.set_ylim(0.0235, 0.0332)
    pct_axis(ax, "y", decimals=1)
    add_grid(ax, "y")
    for spine in ["right", "top"]:
        ax.spines[spine].set_visible(False)
    save_figure(fig, "figure_8_oos_risk_comparison_dated", output_dir)


def plot_rolling_risk(metrics, *, output_dir=None):
    equal = metrics["rolling_equal"]
    optimized = metrics["rolling_minvar"]
    full_period_sd_equal = equal.std(ddof=1)
    full_period_sd_optimized = optimized.std(ddof=1)
    reduction = (full_period_sd_equal - full_period_sd_optimized) / full_period_sd_equal

    window = 12
    equal_vol = equal.rolling(window).std()
    optimized_vol = optimized.rolling(window).std()

    fig, ax = plt.subplots(figsize=(8.1, 4.45), constrained_layout=True)
    ax.plot(equal_vol.index, equal_vol, color=BASELINE, linewidth=1.65, label="Equal weight")
    ax.plot(optimized_vol.index, optimized_vol, color=TEAL, linewidth=1.9,
            label="Rolling min variance")
    ax.axhline(full_period_sd_equal, color=BASELINE, linewidth=0.9, linestyle=(0, (4, 3)), alpha=0.75)
    ax.axhline(full_period_sd_optimized, color=TEAL, linewidth=0.9, linestyle=(0, (4, 3)), alpha=0.75)

    x_label = equal_vol.dropna().index[-1] - pd.DateOffset(months=2)
    reference_box = {"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.9}
    ax.text(x_label, full_period_sd_equal + 0.0010, f"Full-period SD {full_period_sd_equal:.2%}",
            ha="right", va="bottom", fontsize=8.0, color=BASELINE, bbox=reference_box)
    ax.text(x_label, full_period_sd_optimized + 0.0010, f"Full-period SD {full_period_sd_optimized:.2%}",
            ha="right", va="bottom", fontsize=8.0, color=TEAL_DARK, bbox=reference_box)
    ax.text(
        0.53, 0.83, f"Full-period volatility reduction: {reduction:.2%}",
        transform=ax.transAxes, ha="left", va="center",
        fontsize=9.8, color=TEAL_DARK, weight="semibold",
        bbox={"boxstyle": "round,pad=0.32", "fc": "#EEF7F4", "ec": "none", "alpha": 0.96},
    )

    ax.set_title("Rolling-window risk reduction", loc="left", pad=8)
    ax.set_xlabel("Date")
    ax.set_ylabel("12-month rolling monthly volatility")
    ax.xaxis.set_major_locator(mdates.YearLocator(base=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    pct_axis(ax, "y", decimals=1)
    add_grid(ax, "y")
    ax.legend(loc="upper right", ncol=2, handlelength=2.2,
              bbox_to_anchor=(1.0, 1.02), borderaxespad=0.0)
    save_figure(fig, "figure_15_rolling_risk_comparison_corrected", output_dir)


def plot_efficient_frontier(returns, rf):
    n_assets = len(INDUSTRIES)
    mean_returns = returns.mean().values
    cov = returns.cov().values
    mean_rf = rf.mean()
    w_equal = np.ones(n_assets) / n_assets
    w_minvar = solve_min_variance(cov, n_assets)
    w_maxsharpe = solve_max_sharpe(mean_returns, cov, mean_rf, n_assets)

    equal_returns = returns @ w_equal
    minvar_returns = returns @ w_minvar
    maxsharpe_returns = returns @ w_maxsharpe
    frontier = solve_frontier(mean_returns, cov, n_assets)
    asset_returns = returns.mean() * 12
    asset_vols = returns.std(ddof=1) * np.sqrt(12)

    fig, ax = plt.subplots(figsize=(8.45, 5.55), constrained_layout=True)
    ax.plot(frontier["Annualized Volatility"], frontier["Annualized Return"],
            color=NAVY, linewidth=2.2, zorder=2)
    ax.scatter(asset_vols, asset_returns, s=32, color="#A8B0BA", alpha=0.52,
               edgecolor="white", linewidth=0.5, zorder=3)

    industry_label_box = {
        "boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.72,
    }
    industry_offsets = {
        "NoDur": (8, -10, "left"),
        "Durbl": (-10, 0, "right"),
        "Manuf": (18, -14, "left"),
        "Enrgy": (8, 0, "left"),
        "HiTec": (8, 13, "left"),
        "Telcm": (8, -6, "left"),
        "Shops": (10, 17, "left"),
        "Hlth": (-11, -9, "right"),
        "Utils": (-12, 9, "right"),
        "Other": (16, 2, "left"),
    }
    for ind, (dx, dy, ha) in industry_offsets.items():
        ax.annotate(PRETTY[ind], xy=(asset_vols[ind], asset_returns[ind]),
                    xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="center", fontsize=7.1, color=MUTED,
                    bbox=industry_label_box, zorder=4)

    key = {
        "Equal Weight": (
            equal_returns.std(ddof=1) * np.sqrt(12), equal_returns.mean() * 12,
            BLUE, "o", 92, (0.096, 0.153), "left",
        ),
        "Minimum Variance": (
            minvar_returns.std(ddof=1) * np.sqrt(12), minvar_returns.mean() * 12,
            TEAL, "D", 90, (0.131, 0.083), "left",
        ),
        "Maximum Sharpe": (
            maxsharpe_returns.std(ddof=1) * np.sqrt(12), maxsharpe_returns.mean() * 12,
            WARM, "*", 200, (0.205, 0.181), "left",
        ),
    }
    key_label_box = {"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.9}
    for name, (x, y, color, marker, size, label_xy, ha) in key.items():
        ax.scatter([x], [y], s=size, color=color, marker=marker,
                   edgecolor="white", linewidth=0.9, zorder=5)
        ax.annotate(name, xy=(x, y), xytext=label_xy, textcoords="data",
                    ha=ha, va="center",
                    fontsize=8.4, color=color, weight="semibold",
                    bbox=key_label_box,
                    arrowprops={"arrowstyle": "-", "lw": 0.8, "color": color,
                                "shrinkA": 3, "shrinkB": 4})

    legend_handles = [
        Line2D([0], [0], color=NAVY, lw=2.2, label="Minimum-variance frontier"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#A8B0BA",
               markeredgecolor="white", markersize=6, label="Individual industries (gray, labeled)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE,
               markeredgecolor="white", markersize=7, label="Equal Weight"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=TEAL,
               markeredgecolor="white", markersize=6.5, label="Minimum Variance"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor=WARM,
               markeredgecolor="white", markersize=10, label="Maximum Sharpe"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(0.02, 0.98),
              handlelength=2.2, labelspacing=0.48)

    ax.set_title("Minimum-variance frontier and portfolio choices", pad=8)
    ax.set_xlabel("Annualized volatility")
    ax.set_ylabel("Annualized return")
    pct_axis(ax, "x", decimals=0)
    pct_axis(ax, "y", decimals=0)
    ax.set_xlim(0.085, 0.425)
    ax.set_ylim(0.035, 0.275)
    add_grid(ax, "both")
    save_figure(fig, "figure_17_efficient_frontier")
    return w_minvar, w_maxsharpe


def plot_min_variance_weights(weights):
    series = pd.Series(weights, index=INDUSTRIES).sort_values(ascending=False)
    highlight = {"Utils", "NoDur", "Hlth", "Telcm"}
    colors = []
    for ind, value in series.items():
        if value <= 0.005:
            colors.append(ZERO)
        elif ind in highlight:
            colors.append(TEAL)
        else:
            colors.append("#9DB7B4")

    fig, ax = plt.subplots(figsize=(7.35, 4.75), constrained_layout=True)
    y = np.arange(len(series))
    ax.barh(y, series.values, color=colors, height=0.58, edgecolor="white", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([PRETTY[i] for i in series.index])
    ax.invert_yaxis()
    ax.set_xlim(0, 0.335)
    ax.set_title("Minimum-variance allocation concentrates in defensive industries", pad=8)
    ax.set_xlabel("Portfolio weight")
    pct_axis(ax, "x", decimals=0)
    add_grid(ax, "x")

    for yi, (ind, value) in enumerate(series.items()):
        if value > 0.005:
            ax.text(value + 0.006, yi, f"{value:.2%}", va="center", ha="left",
                    fontsize=8.5, color=TEAL_DARK if ind in highlight else MUTED,
                    weight="semibold" if ind in highlight else "normal")
        else:
            ax.text(0.003, yi, "0%", va="center", ha="left",
                    fontsize=7.4, color="#A1AAB5")
    for spine in ["left", "right", "top"]:
        ax.spines[spine].set_visible(False)
    save_figure(fig, "figure_6_min_variance_weights")


def plot_max_sharpe_weights(weights):
    weights_by_industry = pd.Series(weights, index=INDUSTRIES)
    hitec = weights_by_industry["HiTec"]
    utils = weights_by_industry["Utils"]

    fig, ax = plt.subplots(figsize=(7.35, 2.7), constrained_layout=True)
    ax.barh([0], [hitec], left=[0], height=0.44, color="#156C73",
            edgecolor="white", linewidth=1.0)
    ax.barh([0], [utils], left=[hitec], height=0.44, color=GOLD,
            edgecolor="white", linewidth=1.0)

    ax.text(hitec / 2, 0, f"HiTec\n{hitec:.2%}", ha="center", va="center",
            fontsize=10.0, color="white", weight="semibold")
    ax.text(hitec + utils / 2, 0, f"Utils\n{utils:.2%}", ha="center", va="center",
            fontsize=9.6, color=INK, weight="semibold")
    ax.text(0.5, -0.47, "All other industries receive 0% allocation",
            ha="center", va="center", fontsize=8.4, color=MUTED)

    ax.set_title("Maximum-Sharpe allocation is highly concentrated", loc="left", pad=8)
    ax.set_xlabel("Portfolio weight")
    ax.set_yticks([])
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.72, 0.58)
    pct_axis(ax, "x", decimals=0)
    ax.xaxis.set_ticks(np.linspace(0, 1, 6))
    add_grid(ax, "x")
    for spine in ["left", "right", "top"]:
        ax.spines[spine].set_visible(False)
    save_figure(fig, "figure_18_max_sharpe_weights")


def main():
    returns = read_returns()
    ff3 = read_ff3_monthly_factors(factor_input())
    rf = ff3.set_index("Date")["RF"].reindex(returns.index)
    if rf.isna().any():
        raise ValueError("RF series has missing values after date alignment.")

    metrics = compute_strategy_returns(returns)

    plot_pca_explained_variance(returns)
    plot_in_sample_risk(metrics)
    plot_oos_risk(metrics)
    plot_rolling_risk(metrics)
    w_minvar, w_maxsharpe = plot_efficient_frontier(returns, rf)
    plot_min_variance_weights(w_minvar)
    plot_max_sharpe_weights(w_maxsharpe)

    full_reduction = (
        (metrics["full_vol_equal"] - metrics["full_vol_minvar"]) / metrics["full_vol_equal"]
    )
    oos_equal_vol = metrics["oos_equal"].std(ddof=1)
    oos_minvar_vol = metrics["oos_minvar"].std(ddof=1)
    oos_reduction = (oos_equal_vol - oos_minvar_vol) / oos_equal_vol
    rolling_equal_vol = metrics["rolling_equal"].std(ddof=1)
    rolling_minvar_vol = metrics["rolling_minvar"].std(ddof=1)
    rolling_reduction = (rolling_equal_vol - rolling_minvar_vol) / rolling_equal_vol

    print("\nNumerical check")
    print(f"figure_5: equal={metrics['full_vol_equal']:.8f}, optimized={metrics['full_vol_minvar']:.8f}, reduction={full_reduction:.4%}")
    print(f"figure_8: equal={oos_equal_vol:.8f}, optimized={oos_minvar_vol:.8f}, reduction={oos_reduction:.4%}")
    print(f"figure_15: equal={rolling_equal_vol:.8f}, optimized={rolling_minvar_vol:.8f}, reduction={rolling_reduction:.4%}")
    print(f"figure_6 weights: {pd.Series(w_minvar, index=INDUSTRIES).round(6).to_dict()}")
    print(f"figure_18 weights: {pd.Series(w_maxsharpe, index=INDUSTRIES).round(6).to_dict()}")


if __name__ == "__main__":
    main()
