"""
Shared Matplotlib style for every figure in the project (data analysis,
training curves, evaluation), so all thesis figures look consistent:
light surface, recessive grid and axes, ink-coloured text, and the class
colours from src.config.
"""
import matplotlib

matplotlib.use("Agg")          # render to files; no window needed
import matplotlib.pyplot as plt

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
SEQ_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelsize": 10,
        "text.color": INK, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "axes.edgecolor": BASELINE, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False, "legend.fontsize": 9,
        "lines.linewidth": 2.0,
        "patch.edgecolor": SURFACE, "patch.linewidth": 1.5,   # thin gap between adjacent bars
        "savefig.dpi": 150, "savefig.bbox": "tight",
    })


def bar_labels(ax, bars, fmt="{:,.0f}", inside=False) -> None:
    """Value labels on bars, in ink colour (never the series colour)."""
    for b in bars:
        h = b.get_height()
        if h <= 0:
            continue
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h),
                    xytext=(0, -12 if inside else 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, color=INK_2)
