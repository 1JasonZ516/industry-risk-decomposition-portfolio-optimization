from pathlib import Path
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "la_project_mplconfig"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


DPI = 300

INDUSTRY_COLORS = [
    "#4C78A8",
    "#F58518",
    "#54A24B",
    "#E45756",
    "#72B7B2",
    "#B279A2",
    "#FF9DA6",
    "#9D755D",
    "#BAB0AC",
    "#59A14F",
]

METHOD_COLORS = {
    "Equal Weight": "#4C78A8",
    "Minimum Variance": "#F58518",
    "Rolling Min Variance": "#F58518",
    "Maximum Sharpe": "#54A24B",
    "Efficient Frontier": "#3E6C9A",
    "Industries": "#8A8F98",
    "PC1 Score": "#4C78A8",
    "Mkt-RF": "#E45756",
}

BAR_COLOR = "#4C78A8"
BAR_ACCENT = "#F58518"
GRID_COLOR = "#D8DEE8"
TEXT_COLOR = "#1F2933"


def apply_academic_style():
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": DPI,
        "savefig.facecolor": "white",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.titleweight": "semibold",
        "axes.labelsize": 9.5,
        "axes.labelcolor": TEXT_COLOR,
        "axes.edgecolor": "#4A5568",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.color": TEXT_COLOR,
        "ytick.color": TEXT_COLOR,
        "legend.fontsize": 8.5,
        "legend.title_fontsize": 8.5,
        "legend.frameon": False,
        "lines.linewidth": 1.8,
        "lines.markersize": 5,
        "patch.linewidth": 0.6,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })


def add_light_grid(ax, axis="y"):
    ax.grid(axis=axis, linestyle="-", linewidth=0.45, color=GRID_COLOR, alpha=0.75)
    ax.set_axisbelow(True)


def format_percent_axis(ax, axis="y", decimals=0):
    formatter = PercentFormatter(xmax=1.0, decimals=decimals)
    if axis == "x":
        ax.xaxis.set_major_formatter(formatter)
    else:
        ax.yaxis.set_major_formatter(formatter)


def save_figure(fig, path, *, tight=True):
    png_path = Path(path)
    svg_path = png_path.with_suffix(".svg")
    if tight:
        fig.tight_layout()
    fig.savefig(png_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {png_path}")
    print(f"Saved: {svg_path}")
