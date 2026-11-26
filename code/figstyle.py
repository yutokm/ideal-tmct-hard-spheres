"""Common matplotlib style for the figures (Physical Review single column)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C_MCT = "#0072B2"    # blue      (Okabe-Ito)
C_TMCT = "#D55E00"   # vermillion
C_REF = "#444444"

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 9,
    "axes.labelsize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "axes.linewidth": 0.7,
    "lines.linewidth": 1.2,
    "legend.frameon": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

W1 = 3.4   # single-column width [inch]


def save(fig, name):
    d = os.environ.get("FIGDIR", "../figures")
    os.makedirs(d, exist_ok=True)
    fig.savefig(f"{d}/{name}.pdf")
    fig.savefig(f"{d}/{name}.png", dpi=300)
    plt.close(fig)
