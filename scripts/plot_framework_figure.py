from pathlib import Path
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "la_project_mplconfig"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D


BASE_DIR = Path(__file__).resolve().parents[1]
RUN_DIR = BASE_DIR / "outputs" / Path(__file__).stem
OUTPUT_DIR = RUN_DIR / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DPI = 300

INK = "#172433"
MUTED = "#647184"
GRID = "#E3E9F0"
PAPER = "#F7FAFC"
CARD = "#FFFFFF"
SHADOW = "#C8D2DC"
NAVY = "#243E5A"
SLATE = "#465768"
TEAL = "#087E76"
TEAL_LIGHT = "#E6F3EF"
COPPER = "#B65A3A"
COPPER_LIGHT = "#F5E9E3"
BLUE = "#497394"
BLUE_LIGHT = "#E9F1F7"
GOLD = "#B18A4A"
GOLD_LIGHT = "#F4EFE4"


plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": DPI,
    "savefig.facecolor": "white",
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 9.5,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})
plt.rcParams["svg.fonttype"] = "none"


def rounded_box(ax, x, y, w, h, face, edge, radius=1.8, lw=0.9, alpha=1.0, zorder=3):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.012,rounding_size={radius}",
        facecolor=face,
        edgecolor=edge,
        linewidth=lw,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(box)
    return box


def connector(ax, start, end, color="#9AA8B5", rad=0.0, lw=1.45):
    arrow = FancyArrowPatch(
        start, end,
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=lw,
        color=color,
        shrinkA=6,
        shrinkB=7,
        connectionstyle=f"arc3,rad={rad}",
        zorder=2,
    )
    ax.add_patch(arrow)


def draw_icon(ax, kind, x, y, color):
    if kind == "database":
        ax.add_patch(Ellipse((x, y + 1.2), 3.2, 0.9, facecolor="none", edgecolor=color, linewidth=1.1, zorder=5))
        ax.add_line(Line2D([x - 1.6, x - 1.6], [y - 1.0, y + 1.2], color=color, linewidth=1.1, zorder=5))
        ax.add_line(Line2D([x + 1.6, x + 1.6], [y - 1.0, y + 1.2], color=color, linewidth=1.1, zorder=5))
        ax.add_patch(Ellipse((x, y - 1.0), 3.2, 0.9, facecolor="none", edgecolor=color, linewidth=1.1, zorder=5))
        ax.add_patch(Ellipse((x, y + 0.1), 3.2, 0.9, facecolor="none", edgecolor=color, linewidth=0.8, alpha=0.65, zorder=5))
    elif kind == "matrix":
        s = 0.72
        for r in range(3):
            for c in range(3):
                ax.add_patch(Rectangle((x - 1.25 + c * 0.9, y - 1.15 + r * 0.9), s, s,
                                       facecolor="none", edgecolor=color, linewidth=0.85, zorder=5))
    elif kind == "pca":
        pts = [(x - 1.05, y - 0.62), (x - 0.10, y + 0.10), (x + 1.05, y + 0.78)]
        ax.add_line(Line2D([p[0] for p in pts], [p[1] for p in pts], color=color, linewidth=1.2, zorder=5))
        for px, py in pts:
            ax.add_patch(Circle((px, py), 0.25, facecolor=color, edgecolor="white", linewidth=0.55, zorder=6))
        ax.add_line(Line2D([x - 1.15, x + 1.15], [y + 1.0, y - 0.95], color=color, linewidth=0.7,
                           alpha=0.55, zorder=5))
    elif kind == "portfolio":
        widths = [2.4, 1.55, 0.95]
        for i, ww in enumerate(widths):
            ax.add_patch(Rectangle((x - 1.25, y - 1.15 + i * 0.82), ww, 0.38,
                                   facecolor=color, edgecolor="none", alpha=0.85 - i * 0.14, zorder=5))
        ax.add_patch(Circle((x + 1.35, y - 0.05), 0.72, facecolor="none", edgecolor=color, linewidth=1.1, zorder=5))
        ax.add_line(Line2D([x + 1.0, x + 1.7], [y - 0.05, y - 0.05], color=color, linewidth=1.0, zorder=5))
    elif kind == "evaluation":
        ax.add_line(Line2D([x - 1.7, x - 1.7, x + 1.65], [y - 1.15, y + 1.35, y - 1.15],
                           color=color, linewidth=1.0, zorder=5))
        xs = [x - 1.35, x - 0.4, x + 0.45, x + 1.35]
        ys = [y - 0.7, y - 0.1, y + 0.65, y + 1.0]
        ax.add_line(Line2D(xs, ys, color=color, linewidth=1.35, zorder=5))
        for px, py in zip(xs, ys):
            ax.add_patch(Circle((px, py), 0.18, facecolor=color, edgecolor="none", zorder=6))
    elif kind == "findings":
        ax.add_patch(Circle((x, y), 1.55, facecolor="none", edgecolor=color, linewidth=1.15, zorder=5))
        ax.add_line(Line2D([x - 0.78, x - 0.18, x + 0.88], [y - 0.05, y - 0.72, y + 0.66],
                           color=color, linewidth=1.35, solid_capstyle="round", zorder=5))


def add_card(ax, x, y, w, h, number, title, items, accent, pale, icon, math_anchor=None, note=None):
    rounded_box(ax, x + 0.42, y - 0.45, w, h, SHADOW, SHADOW, radius=2.2, lw=0, alpha=0.18, zorder=2)
    rounded_box(ax, x, y, w, h, CARD, "#D7E1EA", radius=2.2, lw=0.95, zorder=3)
    ax.add_patch(Rectangle((x, y + h - 1.15), w, 1.15, facecolor=pale, edgecolor="none", zorder=4))
    rounded_box(ax, x + 1.9, y + h - 5.2, 4.0, 2.35, pale, pale, radius=1.1, lw=0, zorder=4)
    ax.text(x + 3.9, y + h - 4.05, number, ha="center", va="center",
            fontsize=8.1, color=accent, weight="semibold", zorder=5)
    icon_x = x + w - 3.5
    icon_y = y + h - 4.05
    if icon == "pca":
        icon_x = x + w - 2.35
        icon_y = y + h - 2.95
    draw_icon(ax, icon, icon_x, icon_y, accent)
    ax.text(x + 6.6, y + h - 4.05, title, ha="left", va="center",
            fontsize=11.0, color=INK, weight="semibold", zorder=5)

    top = y + h - 8.0
    line_gap = 2.55
    for i, item in enumerate(items):
        yy = top - i * line_gap
        ax.add_patch(Circle((x + 3.0, yy + 0.05), 0.18, facecolor=accent, edgecolor="none", alpha=0.82, zorder=5))
        ax.text(x + 3.7, yy, item, ha="left", va="center", fontsize=8.0, color=MUTED, zorder=5)

    if note:
        rounded_box(ax, x + 2.4, y + 0.78, w - 4.8, 2.2, pale, pale, radius=1.05, lw=0, zorder=4)
        ax.text(x + w / 2, y + 1.90, note, ha="center", va="center",
                fontsize=7.25, color=accent, weight="semibold", zorder=5)
    if math_anchor:
        chip_w = max(6.8, len(math_anchor) * 0.45)
        rounded_box(ax, x + w - chip_w - 2.1, y + 1.35, chip_w, 2.55,
                    "#F7FAFC", "#DCE5ED", radius=1.05, lw=0.75, zorder=4)
        ax.text(x + w - 2.1 - chip_w / 2, y + 2.62, math_anchor, ha="center", va="center",
                fontsize=8.2, color=accent, weight="semibold", zorder=5)


def add_background_texture(ax):
    xs = [84 + i * 2.6 for i in range(7)]
    ys = [65 + j * 3.2 for j in range(8)]
    for j, yy in enumerate(ys):
        for i, xx in enumerate(xs):
            ax.add_patch(Circle((xx, yy), 0.12, facecolor="#D6DEE8", edgecolor="none",
                                alpha=0.24 if (i + j) % 2 == 0 else 0.12, zorder=0))
    ax.add_line(Line2D([5.4, 94.6], [88.2, 88.2], color=GRID, linewidth=0.9, zorder=0))


def build_figure():
    fig, ax = plt.subplots(figsize=(14.2, 8.0), constrained_layout=False)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_axis_off()
    ax.add_patch(Rectangle((0, 0), 100, 100, facecolor=PAPER, edgecolor="none", zorder=-2))
    add_background_texture(ax)

    ax.text(5.5, 96.0, "Framework of Industry Risk Decomposition and Portfolio Optimization",
            ha="left", va="top", fontsize=19.0, weight="semibold", color=INK)
    ax.text(5.5, 91.6, "From return matrices to PCA-based risk interpretation and portfolio construction",
            ha="left", va="top", fontsize=10.6, color=MUTED)

    rounded_box(ax, 14.0, 30.3, 72.0, 32.2, "#EFF5F8", "#E0E9F0",
                radius=3.0, lw=0.8, alpha=0.82, zorder=1)
    ax.text(16.6, 59.8, "Dual analytical tracks", ha="left", va="center",
            fontsize=8.2, color="#718095", weight="semibold", zorder=2)

    add_card(
        ax, 5.5, 67.5, 19.5, 17.6, "01", "Data Input",
        ["10 industry portfolios", "Fama-French factors", "Mkt-RF and RF"],
        BLUE, BLUE_LIGHT, "database",
    )
    add_card(
        ax, 30.0, 67.5, 25.0, 17.6, "02", "Data Preparation",
        ["clean monthly returns", "align factor data", "build return matrix R", "train/test split"],
        SLATE, "#EEF2F6", "matrix",
    )
    add_card(
        ax, 19.0, 37.2, 27.0, 20.2, "03", "Risk Structure Analysis",
        ["cumulative returns", "correlation matrix", "PCA decomposition", "PC1 vs Mkt-RF"],
        COPPER, COPPER_LIGHT, "pca", note="PC1 ≈ market-wide risk",
    )
    add_card(
        ax, 54.0, 37.2, 27.0, 20.2, "04", "Portfolio Modeling",
        ["equal-weight benchmark", "minimum variance", "maximum Sharpe", "rolling-window strategy"],
        TEAL, TEAL_LIGHT, "portfolio", note="Σ-based optimization",
    )
    add_card(
        ax, 32.0, 8.6, 30.0, 18.0, "05", "Performance Evaluation",
        ["in-sample risk", "out-of-sample risk", "RF-corrected Sharpe", "efficient frontier"],
        NAVY, "#E9EEF6", "evaluation",
    )
    add_card(
        ax, 67.0, 8.6, 27.0, 18.0, "06", "Key Findings",
        ["lower volatility", "defensive-sector allocation", "market-like PC1", "risk-return trade-off"],
        GOLD, GOLD_LIGHT, "findings",
    )

    connector(ax, (25.0, 76.3), (30.0, 76.3), color="#9AA7B4", rad=0.0)
    connector(ax, (42.5, 67.5), (32.5, 57.4), color=COPPER, rad=0.12, lw=1.35)
    connector(ax, (42.5, 67.5), (67.5, 57.4), color=TEAL, rad=-0.14, lw=1.35)
    connector(ax, (32.5, 37.2), (43.0, 26.6), color=COPPER, rad=-0.10, lw=1.35)
    connector(ax, (67.5, 37.2), (52.0, 26.6), color=TEAL, rad=0.10, lw=1.35)
    connector(ax, (62.0, 17.6), (67.0, 17.6), color="#9AA7B4", rad=0.0)

    return fig


def main():
    fig = build_figure()
    png_path = OUTPUT_DIR / "figure_1_framework.png"
    svg_path = OUTPUT_DIR / "figure_1_framework.svg"
    fig.savefig(png_path, dpi=DPI, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    plt.close(fig)
    print(f"Saved: {png_path}")
    print(f"Saved: {svg_path}")


if __name__ == "__main__":
    main()
