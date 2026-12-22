"""Shared look of the figures: vector PDFs at the paper's true width, and PNG copies for the README."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL, FULL = 3.39, 7.0                     # column and text width of the paper, in inches
INK, MUTED, GRID = "#1a1a1a", "#5f6368", "#e9eaec"
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
GREY, LIGHT = "#a9aeb4", "#e1e4e8"
BLUES = ("#a9cdf6", "#6ba7ee", "#257de0", "#124f96")
DASH = (0, (4, 2.5))

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic",
    "mathtext.bf": "sans:bold", "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": "#c4c8cd", "axes.linewidth": 0.6, "lines.linewidth": 1.4, "lines.solid_capstyle": "round",
    "axes.axisbelow": True, "axes.unicode_minus": True, "legend.frameon": False, "legend.handlelength": 1.4,
    "pdf.fonttype": 42, "figure.dpi": 150,
})


def clean(ax, grid="y"):
    """Recessive frame: a baseline, light grid lines on one axis, no tick marks."""
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.6)
    ax.tick_params(length=0, pad=3)


def panel(ax, letter, title, x=0.0, pad=5):
    """Bold panel letter and a short title, flush with the left edge of the axes."""
    label = rf"$\bf{{{letter}}}$   {title}" if letter else title
    ax.set_title(label, loc="left", pad=pad, x=x, color=INK)


def rows(ax, names, y):
    """Category names as ink-coloured row labels."""
    ax.set_yticks(y, names)
    ax.tick_params(axis="y", colors=INK, labelsize=7.2)


def dot(ax, x, y, color, size=4.8, hollow=False, **kw):
    face, edge, width = ("white", color, 1.1) if hollow else (color, "white", 0.7)
    return ax.plot(x, y, "o", ms=size, mfc=face, mec=edge, mew=width, ls="none", **kw)[0]


def save(fig, name, paper, png=None):
    """PDF for the paper; PNG as well when the README shows the figure."""
    Path(paper).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(paper) / f"{name}.pdf", metadata={"CreationDate": None})
    if png:
        Path(png).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png, dpi=260, facecolor="white", metadata={"Software": None})
    plt.close(fig)
