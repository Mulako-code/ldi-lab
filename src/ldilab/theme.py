"""One look for every chart in the project (PNG figures and the Streamlit app).

Dark surface, coral accent. The four categorical colours are the dark-mode steps of the dataviz
palette and pass its validator on this surface (lightness band, chroma, colour-blind separation,
contrast >= 3:1). CORAL is the theme accent: headings and single-series "hero" lines only, never a
second series next to the categorical colours.

Two figure sizes only: SIZE_ONE for single-panel charts, SIZE_WIDE for charts with two or three panels.
"""
import matplotlib
from matplotlib.colors import LinearSegmentedColormap

SURFACE, PANEL = "#191919", "#222222"
INK, MUTED, GRID = "#ececec", "#a3a3a3", "#333333"
CORAL = "#eb6263"                                              # accent
BLUE, ORANGE, AQUA, VIOLET = "#338ced", "#e76624", "#00a888", "#9887ef"   # categorical, in this order

SIZE_ONE = (8.0, 4.4)
SIZE_WIDE = (12.0, 4.4)

SEQ = LinearSegmentedColormap.from_list("coral_seq", ["#2b2d33", CORAL])


def apply_theme():
    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "savefig.edgecolor": SURFACE,
        "text.color": INK, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False, "legend.labelcolor": INK,
    })


def headline(fig, text, y=1.04, **_):
    """Left-aligned chart headline in the accent colour."""
    fig.suptitle(text, x=0.01, y=y, ha="left", fontsize=12, fontweight="bold", color=CORAL)


def title(ax, text):
    """Headline for a single-panel chart: same accent colour as `headline` on multi-panel figures."""
    ax.set_title(text, color=CORAL, fontsize=11.5, fontweight="bold", loc="left")
