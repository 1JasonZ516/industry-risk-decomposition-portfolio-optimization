# =========================
# 10 Industry Portfolios - Basic Plots
# 1) Cumulative Returns
# 2) Correlation Heatmap
# =========================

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
from plot_style import INDUSTRY_COLORS, add_light_grid, apply_academic_style, save_figure

# ===========
# 0. Settings
# ===========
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

# 行业列顺序固定
industry_cols = [
    "NoDur", "Durbl", "Manuf", "Enrgy", "HiTec",
    "Telcm", "Shops", "Hlth", "Utils", "Other"
]

# 可选：给行业缩写加一个更易读的标签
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

# 一套克制但高级的配色
line_colors = INDUSTRY_COLORS

# =========================
# 1. Read and prepare data
# =========================
df = pd.read_csv(DATA_FILE)

# Date 列转成 datetime
# 假设 Date 是类似 201601 这样的格式
df["Date"] = pd.to_datetime(df["Date"].astype(str), format="%Y%m")

# 确保行业列是数值型
for col in industry_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 检查是否有缺失值
if df[industry_cols].isna().any().any():
    missing_info = df[industry_cols].isna().sum()
    raise ValueError(f"数据中存在缺失值，请先检查：\n{missing_info}")

# Kenneth French 数据通常是“百分数收益率”，这里转成小数
returns = df[industry_cols] / 100.0
returns.index = df["Date"]

# =========================
# 2. Plot 1: Cumulative Returns
# =========================
# 累计净值（从 1 开始）
cum_returns = (1 + returns).cumprod()

fig, ax = plt.subplots(figsize=(11.5, 6.2))

for i, col in enumerate(industry_cols):
    ax.plot(
        cum_returns.index,
        cum_returns[col],
        label=pretty_names[col],
        linewidth=1.8,
        color=line_colors[i],
        alpha=0.95
    )

ax.set_title("Cumulative returns of 10 industry portfolios (2016-2025)", pad=10)
ax.set_xlabel("Date")
ax.set_ylabel("Cumulative wealth (initial = 1)")
ax.set_xlim(cum_returns.index.min(), cum_returns.index.max())
ax.xaxis.set_major_locator(mdates.YearLocator(base=1))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

# 柔和网格线
add_light_grid(ax, axis="y")

# 图例放右侧，避免压住图
ax.legend(
    ncol=1,
    frameon=False,
    bbox_to_anchor=(1.01, 0.5),
    loc="center left",
    borderaxespad=0
)

cum_path = OUTPUT_DIR / "figure_1_cumulative_returns.png"
save_figure(fig, cum_path)


# =========================
# 3. Plot 2: Correlation Heatmap
# =========================
corr = returns.corr()

fig, ax = plt.subplots(figsize=(7.2, 6.4))

im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r")

# 坐标轴标签
ax.set_xticks(np.arange(len(industry_cols)))
ax.set_yticks(np.arange(len(industry_cols)))
ax.set_xticklabels([pretty_names[c] for c in industry_cols], rotation=35, ha="right")
ax.set_yticklabels([pretty_names[c] for c in industry_cols])

ax.set_title("Industry return correlations (2016-2025)", pad=10)

# 在每个格子里写数值
for i in range(len(industry_cols)):
    for j in range(len(industry_cols)):
        value = corr.iloc[i, j]
        text_color = "white" if abs(value) > 0.55 else "black"
        ax.text(
            j, i, f"{value:.2f}",
            ha="center", va="center",
            color=text_color, fontsize=7.8
        )

# 色条
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("Correlation", rotation=90)

# 细分格线，让热力图更精致
ax.set_xticks(np.arange(-.5, len(industry_cols), 1), minor=True)
ax.set_yticks(np.arange(-.5, len(industry_cols), 1), minor=True)
ax.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
ax.tick_params(which="minor", bottom=False, left=False)
for spine in ax.spines.values():
    spine.set_visible(False)

heatmap_path = OUTPUT_DIR / "figure_2_correlation_heatmap.png"
save_figure(fig, heatmap_path)
