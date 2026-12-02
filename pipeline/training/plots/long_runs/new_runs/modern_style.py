"""Shared 'modern card' style for every figure in this folder.

White background, Avenir Next, vibrant colours, each panel on a rounded card with a soft shadow.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).parent
SIZES = ["1k", "3k", "6k", "10k"]

BG, INK, INK_2, MUTED, GRID = "#ffffff", "#111827", "#4b5563", "#9ca3af", "#eef0f3"
CORAL, BLUE, AMBER, TEAL, VIOLET, SLATE = "#ff4d5e", "#2f80ff", "#ffa31a", "#00c2a8", "#8b5cf6", "#8b95a7"

TASKS = [("caption", "Caption"), ("QA", "Question answering"), ("count", "Counting")]
TASK_COLORS = {"caption": CORAL, "QA": BLUE, "count": AMBER}
SIZE_COLORS = {"1k": CORAL, "3k": AMBER, "6k": TEAL, "10k": BLUE}
PROJ_COLORS = {"256": BLUE, "24": CORAL}
PROJ_LABELS = {"256": "256 tokens", "24": "24 tokens"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Avenir Next", "Helvetica Neue", "DejaVu Sans"],
    "font.size": 11, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.spines.bottom": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 1.1, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 8, "ytick.major.pad": 8,
    "xtick.labelsize": 10.5, "ytick.labelsize": 10, "axes.labelcolor": MUTED, "axes.labelsize": 10.5,
    "legend.frameon": False,
})


def header(fig, title: str, y: float = 0.93) -> None:
    fig.text(0.025, y, title, fontsize=20, fontweight="bold", color=INK)


def legend_row(fig, items: list[tuple[str, str]], y: float, x0: float = 0.025,
               dashed: dict[str, bool] | None = None) -> None:
    """Coloured dots (or short lines) with labels in one row under the header."""
    dashed = dashed or {}
    for label, color in items:
        if label in dashed:
            fig.add_artist(Line2D([x0, x0 + 0.02], [y, y], lw=2.6, color=color, transform=fig.transFigure,
                                  ls=(0, (3, 2)) if dashed[label] else "-", solid_capstyle="round"))
            x0 += 0.012
        else:
            fig.add_artist(Line2D([x0 + 0.005], [y], marker="o", ms=10, color=color, transform=fig.transFigure))
        t = fig.text(x0 + 0.016, y, label, color=INK_2, fontsize=11.5, va="center")
        width = t.get_window_extent(fig.canvas.get_renderer()).width / (fig.get_figwidth() * fig.dpi)
        x0 += 0.016 + width + 0.025


def card(fig, ax, px: float = 0.04, top: float = 0.11, bot: float = 0.115) -> None:
    """White rounded card with a soft shadow behind an axes (margins in figure fractions)."""
    b = ax.get_position()
    w, h = b.width + 2 * px, b.height + top + bot
    for i, a in enumerate((0.05, 0.035, 0.02)):
        fig.patches.append(FancyBboxPatch((b.x0 - px + 0.002, b.y0 - bot - 0.006 - 0.004 * i), w, h,
                                          boxstyle="round,pad=0,rounding_size=0.012", transform=fig.transFigure,
                                          fc="#0f172a", alpha=a, lw=0, zorder=-3 + i))
    fig.patches.append(FancyBboxPatch((b.x0 - px, b.y0 - bot), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                      transform=fig.transFigure, fc=BG, ec="#e5e7eb", lw=0.8, zorder=0))
    ax.set_zorder(1)
    ax.patch.set_alpha(0)


def gradient_fill(ax, xs, ys, color: str) -> None:
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    ok = ~np.isnan(ys)
    if ok.sum() < 2:
        return
    base = ax.get_ylim()[0]
    poly = ax.fill_between(xs[ok], ys[ok], base, color="none", lw=0)
    rgba = np.zeros((256, 1, 4))
    rgba[..., :3] = to_rgb(color)
    rgba[..., 3] = (np.linspace(0, 1, 256) ** 2 * 0.22)[:, None]
    im = ax.imshow(rgba, extent=[xs[ok][0], xs[ok][-1], base, np.nanmax(ys)], origin="lower",
                   aspect="auto", zorder=2)
    im.set_clip_path(poly.get_paths()[0], transform=ax.transData)


def line(ax, xs, ys, color: str, fill: bool = False, ls="-", ms: float = 70, lw: float = 3) -> None:
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=4)
    if ms:
        ax.scatter(xs, ys, s=ms, color=color, edgecolor=BG, linewidth=2.2, zorder=5)
    if fill:
        gradient_fill(ax, xs, ys, color)


def size_axis(ax, title: str | None = None, xlabel: str = "training samples") -> None:
    ax.set_xticks(range(len(SIZES)), SIZES)
    ax.set_xlim(-0.25, len(SIZES) - 0.75)
    panel(ax, title, xlabel)


def panel(ax, title: str | None = None, xlabel: str | None = None) -> None:
    if title:
        ax.set_title(title, loc="left", fontsize=13, fontweight="semibold", color=INK, pad=14)
    if xlabel:
        ax.set_xlabel(xlabel, labelpad=8)


def end_value(ax, text: str, color: str) -> None:
    """Big number in the top-right corner of a card."""
    ax.text(1, 1.06, text, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=20, fontweight="bold", color=color)


def save(fig, name: str) -> None:
    fig.savefig(HERE / f"{name}.png", dpi=220)
    plt.close(fig)
    print(f"saved {name}.png")
