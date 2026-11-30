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
from matplotlib import colors as mcolors
from matplotlib import patches
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from scipy.optimize import minimize


BASE_DIR = Path(__file__).resolve().parents[1]
RUN_DIR = BASE_DIR / "outputs" / Path(__file__).stem
INDUSTRY_FILE = BASE_DIR / "data" / "industry_10_2016_2025_clean.csv"
from reproduction_paths import factor_input
OUTPUT_DIR = RUN_DIR / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 300

INDUSTRIES = [
    "NoDur", "Durbl", "Manuf", "Enrgy", "HiTec",
    "Telcm", "Shops", "Hlth", "Utils", "Other"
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
MUTED = "#6B7280"
GRID = "#E6EAF0"
BASELINE = "#46515E"
OPTIMIZED = "#087E76"
ACCENT = "#B65A3A"
DEEP_BLUE = "#2E5E88"
SOFT_BLUE = "#8FB3CF"
GOLD = "#B08D57"
LIGHT_GREY = "#D9DEE7"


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
    "legend.fontsize": 8.5,
    "legend.frameon": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})
plt.rcParams["svg.fonttype"] = "none"


def save_figure(fig, stem):
    png_path = OUTPUT_DIR / f"{stem}.png"
    svg_path = OUTPUT_DIR / f"{stem}.svg"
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
        raise ValueError(f"Missing industry data:\n{df[INDUSTRIES].isna().sum()}")
    returns = df[INDUSTRIES] / 100.0
    returns.index = df["Date"]
    return returns


def read_ff3_monthly_factors(file_path):
    lines = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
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


def portfolio_variance(weights, cov_matrix):
    return weights @ cov_matrix @ weights


def portfolio_volatility(weights, cov_matrix):
    return np.sqrt(portfolio_variance(weights, cov_matrix))


def portfolio_return(weights, mean_returns):
    return weights @ mean_returns


def solve_min_variance(cov_matrix, n_assets):
    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1},)
    bounds = tuple((0, 1) for _ in range(n_assets))
    w0 = np.ones(n_assets) / n_assets
    result = minimize(
        portfolio_variance,
        w0,
        args=(cov_matrix,),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )
    if not result.success:
        raise RuntimeError(f"Minimum-variance optimization failed: {result.message}")
    return result.x


def negative_sharpe(weights, mean_returns, cov_matrix, mean_rf):
    vol = portfolio_volatility(weights, cov_matrix)
    if vol == 0:
        return 1e6
    return -((portfolio_return(weights, mean_returns) - mean_rf) / vol)


def solve_max_sharpe(mean_returns, cov_matrix, mean_rf, n_assets):
    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1},)
    bounds = tuple((0, 1) for _ in range(n_assets))
    w0 = np.ones(n_assets) / n_assets
    result = minimize(
        negative_sharpe,
        w0,
        args=(mean_returns, cov_matrix, mean_rf),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )
    if not result.success:
        raise RuntimeError(f"Maximum-Sharpe optimization failed: {result.message}")
    return result.x


def max_drawdown(return_series):
    cumulative = (1 + return_series).cumprod()
    return (cumulative / cumulative.cummax() - 1).min()


def rf_performance_metrics(return_series, rf_series):
    aligned = pd.concat([return_series, rf_series], axis=1).dropna()
    aligned.columns = ["Return", "RF"]
    raw = aligned["Return"]
    excess = aligned["Return"] - aligned["RF"]
    ann_return = raw.mean() * 12
    ann_excess = excess.mean() * 12
    ann_vol = raw.std(ddof=1) * np.sqrt(12)
    ann_excess_vol = excess.std(ddof=1) * np.sqrt(12)
    sharpe = ann_excess / ann_excess_vol if ann_excess_vol != 0 else np.nan
    return {
        "Annualized Return": ann_return,
        "Annualized Excess Return": ann_excess,
        "Annualized Volatility": ann_vol,
        "RF-Corrected Sharpe": sharpe,
        "Max Drawdown": max_drawdown(raw),
        "Final Cumulative Wealth": (1 + raw).cumprod().iloc[-1],
    }


def solve_frontier(mean_returns, cov_matrix, n_assets):
    targets = np.linspace(mean_returns.min(), mean_returns.max(), 80)
    vols = []
    rets = []
    for target in targets:
        constraints = (
            {"type": "eq", "fun": lambda w: np.sum(w) - 1},
            {"type": "eq", "fun": lambda w, t=target: portfolio_return(w, mean_returns) - t},
        )
        result = minimize(
            portfolio_variance,
            np.ones(n_assets) / n_assets,
            args=(cov_matrix,),
            method="SLSQP",
            bounds=tuple((0, 1) for _ in range(n_assets)),
            constraints=constraints,
        )
        if result.success:
            vols.append(portfolio_volatility(result.x, cov_matrix) * np.sqrt(12))
            rets.append(portfolio_return(result.x, mean_returns) * 12)
    return pd.DataFrame({"Annualized Volatility": vols, "Annualized Return": rets})


def plot_correlation_heatmap(returns):
    corr = returns.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    matrix = np.ma.array(corr.values, mask=mask)

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "finance_corr", ["#F7F4EF", "#D9987B", "#B63B4A", "#5B112A"]
    )
    cmap.set_bad(color="white")

    fig, ax = plt.subplots(figsize=(7.0, 6.2), constrained_layout=True)
    im = ax.imshow(matrix, vmin=0.2, vmax=1.0, cmap=cmap)

    labels = [PRETTY[c] for c in INDUSTRIES]
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=38, ha="right", rotation_mode="anchor")
    ax.set_yticklabels(labels)
    ax.set_title("Industry return correlation structure", pad=9)

    for i in range(len(labels)):
        for j in range(len(labels)):
            if i >= j:
                value = corr.iloc[i, j]
                text_color = "white" if value >= 0.68 else "#111827"
                ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                        color=text_color, fontsize=8.2)

    ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.025)
    cbar.set_label("Correlation", rotation=90)
    cbar.outline.set_linewidth(0.6)
    save_figure(fig, "figure_2_correlation_heatmap")


def plot_pca_explained_variance(returns):
    cov_matrix = returns.cov()
    eigvals, _ = np.linalg.eigh(cov_matrix)
    eigvals = eigvals[np.argsort(eigvals)[::-1]]
    evr = eigvals / eigvals.sum()
    cum = np.cumsum(evr)
    pc_labels = [f"PC{i}" for i in range(1, len(evr) + 1)]
    x = np.arange(len(evr))

    fig, ax = plt.subplots(figsize=(7.8, 4.7), constrained_layout=True)
    ax.axvspan(-0.5, 2.5, color="#EEF4F7", zorder=0)
    bar_colors = ["#274C68", "#6D8FA8", "#8FAABC"] + ["#D7E0E7"] * (len(evr) - 3)
    bars = ax.bar(x, evr, width=0.62, color=bar_colors, edgecolor="white", linewidth=0.8,
                  label="Individual variance", zorder=3)
    line = ax.plot(x, cum, color=ACCENT, marker="o", markersize=4.2, linewidth=2.0,
                   label="Cumulative variance", zorder=4)[0]

    ax.text(x[0], evr[0] + 0.04, f"PC1\n{evr[0]:.2%}", ha="center", va="bottom",
            fontsize=9, color="#17324A", weight="semibold")
    ax.annotate(f"PC1-PC2\n{cum[1]:.2%}", xy=(x[1], cum[1]), xytext=(x[1] + 0.1, 0.88),
                ha="center", va="bottom", fontsize=8.7, color=ACCENT,
                arrowprops={"arrowstyle": "-", "color": ACCENT, "lw": 0.8})
    ax.annotate(f"PC1-PC3\n{cum[2]:.2%}", xy=(x[2], cum[2]), xytext=(x[2] + 0.25, 0.99),
                ha="center", va="bottom", fontsize=8.7, color=ACCENT,
                arrowprops={"arrowstyle": "-", "color": ACCENT, "lw": 0.8})

    ax.set_title("Principal components explain most return variance", pad=9)
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Share of total variance")
    ax.set_xticks(x)
    ax.set_xticklabels(pc_labels)
    ax.set_ylim(0, 1.08)
    pct_axis(ax, "y", decimals=0)
    add_grid(ax, "y")
    ax.legend(handles=[bars, line], loc="upper right", bbox_to_anchor=(0.98, 0.78))
    save_figure(fig, "figure_3_pca_explained_variance")


def plot_pc1_market_factor(returns, ff3):
    cov_matrix = returns.cov()
    eigvals, eigvecs = np.linalg.eigh(cov_matrix)
    idx = np.argsort(eigvals)[::-1]
    pc1_loading = eigvecs[:, idx][:, 0].copy()
    if pc1_loading.sum() < 0:
        pc1_loading *= -1

    centered = returns - returns.mean()
    pc1_score = centered @ pc1_loading
    pc1_df = pd.DataFrame({"Date": pc1_score.index, "PC1_Score": pc1_score.values})
    merged = pd.merge(pc1_df, ff3, on="Date", how="inner")
    merged = merged[(merged["Date"] >= returns.index.min()) & (merged["Date"] <= returns.index.max())]
    corr_value = merged["PC1_Score"].corr(merged["Mkt-RF"])
    merged["PC1_Standardized"] = (
        (merged["PC1_Score"] - merged["PC1_Score"].mean()) / merged["PC1_Score"].std(ddof=1)
    )
    merged["Mkt_RF_Standardized"] = (
        (merged["Mkt-RF"] - merged["Mkt-RF"].mean()) / merged["Mkt-RF"].std(ddof=1)
    )

    fig, axes = plt.subplots(
        1, 2, figsize=(10.8, 4.3), constrained_layout=True,
        gridspec_kw={"width_ratios": [1.18, 1.0]}
    )

    ax = axes[0]
    ax.plot(merged["Date"], merged["PC1_Standardized"], color=DEEP_BLUE,
            linewidth=1.65, label="PC1 score")
    ax.plot(merged["Date"], merged["Mkt_RF_Standardized"], color="#C45757",
            linewidth=1.55, alpha=0.92, label="Mkt-RF")
    ax.axhline(0, color="#AAB3BE", linewidth=0.7)
    ax.set_title("A. Market-like PC1 movement", pad=8)
    ax.set_xlabel("Date")
    ax.set_ylabel("Standardized value")
    ax.xaxis.set_major_locator(mdates.YearLocator(base=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    add_grid(ax, "y")
    ax.legend(loc="upper left", ncol=2, handlelength=2.2)

    ax = axes[1]
    x = merged["Mkt-RF"]
    y = merged["PC1_Score"]
    ax.scatter(x, y, s=28, color=DEEP_BLUE, alpha=0.70, edgecolor="white", linewidth=0.45)
    coef = np.polyfit(x, y, deg=1)
    x_line = np.linspace(x.min(), x.max(), 100)
    ax.plot(x_line, coef[0] * x_line + coef[1], color="#C45757", linewidth=2.0)
    ax.axhline(0, color="#AAB3BE", linewidth=0.7)
    ax.axvline(0, color="#AAB3BE", linewidth=0.7)
    ax.text(0.03, 0.96, f"Correlation\nr = {corr_value:.4f}",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=9.5, weight="semibold", color=INK)
    ax.set_title("B. PC1 score tracks market returns", pad=8)
    ax.set_xlabel("Mkt-RF monthly return")
    ax.set_ylabel("PC1 score")
    pct_axis(ax, "x", decimals=0)
    add_grid(ax, "both")
    save_figure(fig, "figure_11_pc1_market_factor")


def plot_risk_dumbbell(stem, title, baseline_label, optimized_label, baseline, optimized, reduction):
    fig, ax = plt.subplots(figsize=(6.4, 2.55), constrained_layout=True)
    max_x = max(baseline, optimized) * 1.27
    min_x = 0
    ax.set_xlim(min_x, max_x)
    ax.set_ylim(-0.72, 0.72)
    ax.hlines(0, optimized, baseline, color="#B8C0CA", linewidth=5.0, zorder=1)
    ax.annotate(
        "",
        xy=(optimized, 0),
        xytext=(baseline, 0),
        arrowprops={"arrowstyle": "-|>", "lw": 2.0, "color": OPTIMIZED,
                    "mutation_scale": 15, "shrinkA": 9, "shrinkB": 9},
        zorder=2,
    )
    ax.scatter([baseline], [0], s=150, color=BASELINE, edgecolor="white", linewidth=1.0, zorder=4)
    ax.scatter([optimized], [0], s=175, color=OPTIMIZED, edgecolor="white", linewidth=1.0, zorder=5)

    ax.text(baseline, 0.26, f"{baseline_label}\n{baseline:.2%}",
            ha="center", va="bottom", fontsize=9.0, color=BASELINE, weight="semibold")
    ax.text(optimized, -0.29, f"{optimized_label}\n{optimized:.2%}",
            ha="center", va="top", fontsize=9.0, color=OPTIMIZED, weight="semibold")

    ax.text(max_x * 0.035, 0.43, f"{reduction:.2%}\nlower volatility",
            ha="left", va="center", fontsize=10.8, color=OPTIMIZED,
            weight="semibold", linespacing=0.95)

    ax.set_title(title, loc="left", pad=8)
    ax.set_xlabel("Monthly volatility")
    ax.set_yticks([])
    pct_axis(ax, "x", decimals=1)
    ax.xaxis.set_tick_params(length=3.5)
    add_grid(ax, "x")
    for spine in ["left", "right", "top"]:
        ax.spines[spine].set_visible(False)
    save_figure(fig, stem)


def plot_min_variance_weights(weights):
    series = pd.Series(weights, index=INDUSTRIES).sort_values()
    colors = []
    highlighted = {"Utils", "NoDur", "Hlth", "Telcm"}
    for ind, value in series.items():
        if value <= 0.005:
            colors.append("#D7DDE5")
        elif ind in highlighted:
            colors.append(OPTIMIZED)
        else:
            colors.append("#9AB7B4")

    fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
    y = np.arange(len(series))
    ax.barh(y, series.values, color=colors, height=0.62, edgecolor="white", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([PRETTY[i] for i in series.index])
    ax.set_xlim(0, 0.335)
    ax.set_title("Minimum-variance allocation concentrates in defensive industries", pad=8)
    ax.set_xlabel("Portfolio weight")
    pct_axis(ax, "x", decimals=0)
    add_grid(ax, "x")

    for yi, (ind, value) in enumerate(series.items()):
        if value > 0.005:
            ax.text(value + 0.006, yi, f"{value:.2%}", va="center", ha="left",
                    fontsize=8.6, color=INK if ind in highlighted else MUTED,
                    weight="semibold" if ind in highlighted else "normal")
    for spine in ["left", "right", "top"]:
        ax.spines[spine].set_visible(False)
    save_figure(fig, "figure_6_min_variance_weights")


def plot_rf_table(summary):
    display = summary.copy()
    display["Annualized Return"] = display["Annualized Return"].map(lambda x: f"{x:.2%}")
    display["Annualized Excess Return"] = display["Annualized Excess Return"].map(lambda x: f"{x:.2%}")
    display["Annualized Volatility"] = display["Annualized Volatility"].map(lambda x: f"{x:.2%}")
    display["RF-Corrected Sharpe"] = display["RF-Corrected Sharpe"].map(lambda x: f"{x:.2f}")
    display["Max Drawdown"] = display["Max Drawdown"].map(lambda x: f"{x:.2%}")
    display["Final Cumulative Wealth"] = display["Final Cumulative Wealth"].map(lambda x: f"{x:.3f}")

    rows = [
        ("Full sample", "Equal weight", display.loc["Full Sample Equal Weight"]),
        ("Full sample", "Min variance", display.loc["Full Sample Min Variance"]),
        ("Out-of-sample", "Equal weight", display.loc["OOS Equal Weight"]),
        ("Out-of-sample", "Min variance", display.loc["OOS Min Variance"]),
    ]
    columns = [
        "Sample", "Strategy", "Ann.\nreturn", "Ann. excess\nreturn",
        "Ann.\nvolatility", "RF-corrected\nSharpe", "Max\ndrawdown", "Final\nwealth"
    ]
    data_keys = [
        None, None, "Annualized Return", "Annualized Excess Return",
        "Annualized Volatility", "RF-Corrected Sharpe", "Max Drawdown", "Final Cumulative Wealth"
    ]
    widths = np.array([1.25, 1.45, 1.05, 1.32, 1.12, 1.20, 1.10, 1.00], dtype=float)
    widths = widths / widths.sum()
    x_edges = np.concatenate([[0], np.cumsum(widths)])
    header_h = 0.17
    row_h = 0.145
    y_top = 0.82

    fig, ax = plt.subplots(figsize=(12.2, 3.45), constrained_layout=True)
    ax.set_axis_off()
    ax.text(0.0, 0.98, "RF-corrected performance: equal weight vs minimum variance", ha="left", va="top",
            fontsize=12.0, weight="semibold", color=INK, transform=ax.transAxes)

    for j, col in enumerate(columns):
        rect = patches.Rectangle((x_edges[j], y_top - header_h), widths[j], header_h,
                                 transform=ax.transAxes, facecolor="#EAF0F5",
                                 edgecolor="#D3DAE3", linewidth=0.8)
        ax.add_patch(rect)
        ax.text(x_edges[j] + widths[j] / 2, y_top - header_h / 2, col,
                ha="center", va="center", fontsize=8.5, weight="semibold",
                color=INK, transform=ax.transAxes)

    for i, (sample, strategy, row) in enumerate(rows):
        y0 = y_top - header_h - (i + 1) * row_h
        fill = "#FFFFFF" if i % 2 == 0 else "#F8FAFC"
        for j in range(len(columns)):
            face = fill
            if j == 5:
                face = "#F3F7EF"
            if (i, j) in {(2, 5), (3, 4), (3, 6)}:
                face = "#DDEFE8"
            rect = patches.Rectangle((x_edges[j], y0), widths[j], row_h,
                                     transform=ax.transAxes, facecolor=face,
                                     edgecolor="#D7DEE8", linewidth=0.75)
            ax.add_patch(rect)

            if j == 0:
                text = sample
                weight = "semibold"
            elif j == 1:
                text = strategy
                weight = "semibold" if "Min" in strategy else "normal"
            else:
                text = row[data_keys[j]]
                weight = "semibold" if (i, j) in {(2, 5), (3, 4), (3, 6)} else "normal"
            ax.text(x_edges[j] + widths[j] / 2, y0 + row_h / 2, text,
                    ha="center", va="center", fontsize=8.8, color=INK,
                    weight=weight, transform=ax.transAxes)

    save_figure(fig, "figure_13_rf_corrected_performance_table")


def plot_efficient_frontier(returns, rf):
    n_assets = len(INDUSTRIES)
    mean_returns = returns.mean().values
    cov_matrix = returns.cov().values
    mean_rf = rf.mean()
    w_equal = np.ones(n_assets) / n_assets
    w_minvar = solve_min_variance(cov_matrix, n_assets)
    w_maxsharpe = solve_max_sharpe(mean_returns, cov_matrix, mean_rf, n_assets)

    equal_returns = returns @ w_equal
    minvar_returns = returns @ w_minvar
    maxsharpe_returns = returns @ w_maxsharpe
    frontier = solve_frontier(mean_returns, cov_matrix, n_assets)
    asset_returns = returns.mean() * 12
    asset_vols = returns.std(ddof=1) * np.sqrt(12)

    fig, ax = plt.subplots(figsize=(8.5, 5.55), constrained_layout=True)
    ax.plot(frontier["Annualized Volatility"], frontier["Annualized Return"],
            color="#2D5C72", linewidth=2.4, zorder=2)
    ax.text(0.248, 0.235, "Efficient frontier", color="#2D5C72",
            fontsize=8.8, weight="semibold")

    ax.scatter(asset_vols, asset_returns, s=34, color="#9CA6B3", alpha=0.58,
               edgecolor="white", linewidth=0.5, zorder=3)
    selected_labels = {
        "Durbl": (9, -3, "left"),
        "HiTec": (8, 10, "left"),
        "Enrgy": (8, 0, "left"),
        "Utils": (-9, 8, "right"),
        "NoDur": (8, -1, "left"),
        "Shops": (8, 8, "left"),
    }
    for ind, (dx, dy, ha) in selected_labels.items():
        ax.annotate(PRETTY[ind], xy=(asset_vols[ind], asset_returns[ind]),
                    xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="center", fontsize=7.8, color=MUTED)

    portfolio_points = {
        "Equal Weight": (equal_returns.std(ddof=1) * np.sqrt(12),
                         equal_returns.mean() * 12, "#476A83", "o", 92, (-28, 17)),
        "Minimum Variance": (minvar_returns.std(ddof=1) * np.sqrt(12),
                             minvar_returns.mean() * 12, OPTIMIZED, "D", 88, (16, -17)),
        "Maximum Sharpe": (maxsharpe_returns.std(ddof=1) * np.sqrt(12),
                           maxsharpe_returns.mean() * 12, ACCENT, "*", 190, (17, 15)),
    }
    for name, (x, y, color, marker, size, offset) in portfolio_points.items():
        ax.scatter([x], [y], s=size, color=color, marker=marker, edgecolor="white",
                   linewidth=0.9, zorder=5)
        ax.annotate(name, xy=(x, y), xytext=offset, textcoords="offset points",
                    ha="right" if offset[0] < 0 else "left", va="center",
                    fontsize=8.5, color=color, weight="semibold",
                    arrowprops={"arrowstyle": "-", "color": color, "lw": 0.8,
                                "shrinkA": 3, "shrinkB": 4})

    ax.set_title("Efficient frontier and key portfolio choices", pad=9)
    ax.set_xlabel("Annualized volatility")
    ax.set_ylabel("Annualized return")
    pct_axis(ax, "x", decimals=0)
    pct_axis(ax, "y", decimals=0)
    ax.set_xlim(0.085, 0.425)
    ax.set_ylim(0.035, 0.275)
    add_grid(ax, "both")
    save_figure(fig, "figure_17_efficient_frontier")
    return w_maxsharpe


def plot_max_sharpe_weights(weights):
    series = pd.Series(weights, index=INDUSTRIES).sort_values()
    colors = []
    for ind, value in series.items():
        if ind == "HiTec":
            colors.append("#156C73")
        elif ind == "Utils":
            colors.append(GOLD)
        else:
            colors.append("#D9DEE7")

    fig, ax = plt.subplots(figsize=(7.3, 4.55), constrained_layout=True)
    y = np.arange(len(series))
    ax.barh(y, series.values, color=colors, height=0.62, edgecolor="white", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([PRETTY[i] for i in series.index])
    ax.set_xlim(0, 0.80)
    ax.set_title("Maximum-Sharpe allocation is highly concentrated", pad=8)
    ax.set_xlabel("Portfolio weight")
    pct_axis(ax, "x", decimals=0)
    add_grid(ax, "x")

    for yi, (ind, value) in enumerate(series.items()):
        if value > 0.01:
            ax.text(value + 0.012, yi, f"{value:.2%}", va="center", ha="left",
                    fontsize=9.0, color=INK, weight="semibold")
    for spine in ["left", "right", "top"]:
        ax.spines[spine].set_visible(False)
    save_figure(fig, "figure_18_max_sharpe_weights")


def main():
    returns = read_returns()
    ff3 = read_ff3_monthly_factors(factor_input())
    rf = ff3.set_index("Date")["RF"].reindex(returns.index)
    if rf.isna().any():
        raise ValueError("RF series has missing values after date alignment.")

    n_assets = len(INDUSTRIES)
    w_equal = np.ones(n_assets) / n_assets

    full_cov = returns.cov().values
    w_minvar = solve_min_variance(full_cov, n_assets)
    full_equal = returns @ w_equal
    full_minvar = returns @ w_minvar
    full_vol_equal = np.sqrt(w_equal @ full_cov @ w_equal)
    full_vol_minvar = np.sqrt(w_minvar @ full_cov @ w_minvar)
    full_reduction = (full_vol_equal - full_vol_minvar) / full_vol_equal

    train_returns = returns.loc["2016-01-01":"2023-12-31"]
    test_returns = returns.loc["2024-01-01":"2025-12-31"]
    w_oos_minvar = solve_min_variance(train_returns.cov().values, n_assets)
    oos_equal = test_returns @ w_equal
    oos_minvar = test_returns @ w_oos_minvar
    oos_vol_equal = oos_equal.std(ddof=1)
    oos_vol_minvar = oos_minvar.std(ddof=1)
    oos_reduction = (oos_vol_equal - oos_vol_minvar) / oos_vol_equal

    rolling_equal_values = []
    rolling_minvar_values = []
    window = 36
    for i in range(window, len(returns)):
        estimation_window = returns.iloc[i - window:i]
        current_return = returns.iloc[i]
        w_roll_minvar = solve_min_variance(estimation_window.cov().values, n_assets)
        rolling_equal_values.append(current_return.values @ w_equal)
        rolling_minvar_values.append(current_return.values @ w_roll_minvar)
    rolling_equal = pd.Series(rolling_equal_values, index=returns.index[window:])
    rolling_minvar = pd.Series(rolling_minvar_values, index=returns.index[window:])
    rolling_vol_equal = rolling_equal.std(ddof=1)
    rolling_vol_minvar = rolling_minvar.std(ddof=1)
    rolling_reduction = (rolling_vol_equal - rolling_vol_minvar) / rolling_vol_equal

    rf_full = rf.loc[full_equal.index]
    rf_oos = rf.loc[oos_equal.index]
    rf_summary = pd.DataFrame({
        "Full Sample Equal Weight": rf_performance_metrics(full_equal, rf_full),
        "Full Sample Min Variance": rf_performance_metrics(full_minvar, rf_full),
        "OOS Equal Weight": rf_performance_metrics(oos_equal, rf_oos),
        "OOS Min Variance": rf_performance_metrics(oos_minvar, rf_oos),
    }).T

    plot_correlation_heatmap(returns)
    plot_pca_explained_variance(returns)
    plot_pc1_market_factor(returns, ff3)
    plot_risk_dumbbell(
        "figure_5_risk_comparison",
        "In-sample monthly risk reduction",
        "Equal weight",
        "Minimum variance",
        full_vol_equal,
        full_vol_minvar,
        full_reduction,
    )
    plot_min_variance_weights(w_minvar)
    plot_risk_dumbbell(
        "figure_8_oos_risk_comparison",
        "Out-of-sample monthly risk reduction",
        "Equal weight",
        "Minimum variance",
        oos_vol_equal,
        oos_vol_minvar,
        oos_reduction,
    )
    plot_risk_dumbbell(
        "figure_15_rolling_risk_comparison",
        "Rolling-window monthly risk reduction",
        "Equal weight",
        "Rolling min variance",
        rolling_vol_equal,
        rolling_vol_minvar,
        rolling_reduction,
    )
    plot_rf_table(rf_summary)
    w_maxsharpe = plot_efficient_frontier(returns, rf)
    plot_max_sharpe_weights(w_maxsharpe)

    print("\nNumerical check")
    print(f"Figure 5: equal={full_vol_equal:.8f}, minvar={full_vol_minvar:.8f}, reduction={full_reduction:.4%}")
    print(f"Figure 8: equal={oos_vol_equal:.8f}, minvar={oos_vol_minvar:.8f}, reduction={oos_reduction:.4%}")
    print(f"Figure 15: equal={rolling_vol_equal:.8f}, minvar={rolling_vol_minvar:.8f}, reduction={rolling_reduction:.4%}")


if __name__ == "__main__":
    main()
