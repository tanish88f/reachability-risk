"""Shared look of the figures: vector PDFs at the paper's true width, set in the paper's type, and PNG copies for the README."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

COL, FULL = 3.39, 7.0                                   # column and text width of the paper, in inches
INK, MUTED, FAINT, GRID = "#141414", "#55585c", "#b9bcc0", "#ececee"
BLUE, ORANGE, GREEN = "#1f5fa8", "#c8501e", "#2f9e77"    # three identities; checked for colour-blind separation
GREY, LIGHT = "#8d9298", "#e4e6e9"
BLUES = ("#a8c3e2", "#6d98cb", "#3b72b4", "#1f5fa8", "#12406f")   # ordered families: light to dark
RUSTS = ("#efb99b", "#e08d62", "#c8501e", "#99390f", "#6b2708")
GREENS = ("#a6d8c5", "#66bb9d", "#2f9e77", "#1f7556", "#134d38")
BAND_BLUE, BAND_ORANGE, BAND_GREEN = "#dbe6f3", "#f6e0d4", "#d9efe7"
DASH, DOT = (0, (4, 2.2)), (0, (1, 1.6))
SEQ_BLUE = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", "#a8c3e2", "#3b72b4", "#0d2f54"])
SEQ_RUST = LinearSegmentedColormap.from_list("seq_rust", ["#ffffff", "#efb99b", "#c8501e", "#561f06"])
DIVERGE = LinearSegmentedColormap.from_list("diverge", ["#12406f", "#6d98cb", "#f4f4f2", "#e08d62", "#8a3209"])

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.2, "ytick.labelsize": 7.2,
    "legend.fontsize": 7.2, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": "#3c3f43", "axes.linewidth": 0.6, "lines.linewidth": 1.25, "lines.solid_capstyle": "round",
    "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 2.4, "ytick.major.size": 2.4,
    "xtick.minor.size": 1.3, "ytick.minor.size": 1.3, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "legend.handlelength": 1.5, "pdf.fonttype": 42,
    "figure.dpi": 150, "savefig.pad_inches": 0.02,
})


def clean(ax, grid=None):
    """Open frame: left and bottom spines, ticks out, at most a faint grid on one axis."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.5)


def panel(fig_or_ax, letter, title="", dx=0.0, pad=5):
    """'(a) short title' flush left above an axes."""
    label = f"({letter})  {title}" if letter else title
    fig_or_ax.set_title(label, loc="left", pad=pad, x=dx, color=INK)


def dot(ax, x, y, color, size=4.2, hollow=False, marker="o", **kw):
    face, edge, width = ("white", color, 0.9) if hollow else (color, "white", 0.5)
    return ax.plot(x, y, marker, ms=size, mfc=face, mec=edge, mew=width, ls="none", **kw)[0]


def label(ax, x, y, text, color=INK, **kw):
    """Direct label next to a curve, with a thin white halo so it can sit on lines."""
    import matplotlib.patheffects as pe
    kw.setdefault("fontsize", 7.2)
    return ax.text(x, y, text, color=color, path_effects=[pe.withStroke(linewidth=2.2, foreground="white")], **kw)


def save(fig, name, paper, png=None):
    """PDF for the paper; PNG as well when the README shows the figure."""
    Path(paper).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(paper) / f"{name}.pdf", metadata={"CreationDate": None})
    if png:
        Path(png).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png, dpi=260, facecolor="white", metadata={"Software": None})
    plt.close(fig)


def rows(ax, names, y):
    """Category names as ink-coloured row labels, without tick marks."""
    ax.set_yticks(y, names)
    ax.tick_params(axis="y", length=0, pad=3)
