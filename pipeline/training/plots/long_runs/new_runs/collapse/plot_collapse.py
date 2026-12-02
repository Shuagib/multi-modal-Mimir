"""Figures for the old collapsing MLP vs. the current setup.

usage: python3 collapse/plot_collapse.py      (from new_runs/)

  collapse_similarity.png  cosine similarity, KL divergence and normalised Wasserstein distance
                           between 10 random image pairs, before (SigLIP) and after the old MLP
                           (pair_metrics.csv, output of pipeline/training/tests/mlp_comparison.py)
  collapse_loss.png        train + validation loss of the old collapsing 10k run, first 5 epochs
  collapse_captions.png    four different test images that all got the same generated caption
                           (log_20261125-092812_test.jsonl, commit 9eef224; images in images/)
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from modern_style import BLUE, CORAL, INK_2, SLATE, card, header, legend_row, line, panel  # noqa: E402



def save(fig, name: str) -> None:
    fig.savefig(HERE / f"{name}.png", dpi=220)
    plt.close(fig)
    print(f"saved collapse/{name}.png")


def plot_similarity() -> None:
    df = pd.read_csv(HERE / "pair_metrics.csv")
    metrics = [("cos", "Cosine similarity", "higher = more alike"),
               ("kl", "KL divergence", "lower = more alike"),
               ("nw", "Norm. Wasserstein", "lower = more alike")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.8))
    fig.subplots_adjust(left=0.065, right=0.95, top=0.62, bottom=0.12, wspace=0.36)
    header(fig, "Collapsed MLP · different images become alike")
    legend_row(fig, [("one image pair", SLATE), ("mean of 10 pairs", CORAL)], y=0.79)
    for ax, (key, title, hint) in zip(axes, metrics):
        before, after = df[f"{key}_siglip"], df[f"{key}_mlp"]
        for b, a in zip(before, after):
            ax.plot([0, 1], [b, a], color=SLATE, alpha=0.35, lw=1.6, zorder=3)
            ax.scatter([0, 1], [b, a], s=30, color=SLATE, alpha=0.6, lw=0, zorder=3)
        line(ax, [0, 1], [before.mean(), after.mean()], CORAL, ms=110, lw=3.4)
        for x, v in ((0, before.mean()), (1, after.mean())):
            ax.annotate(f"{v:.2f}", (x, v), xytext=(-16 if x == 0 else 16, 0), textcoords="offset points",
                        ha="right" if x == 0 else "left", va="center", fontsize=13, fontweight="bold",
                        color=CORAL)
        ax.set_xticks([0, 1], ["SigLIP\nfeatures", "after\nMLP"])
        ax.set_xlim(-0.45, 1.45)
        ax.text(0, 1.02, hint, transform=ax.transAxes, fontsize=10, color=INK_2)
        panel(ax, title)
        card(fig, ax)
    save(fig, "collapse_similarity")


def plot_loss() -> None:
    """Train + validation loss of the old collapsing 10k run, first 5 epochs."""
    steps = pd.read_csv(HERE / "collapsed_10k_steps.csv")
    steps = steps[steps.epoch <= 5]
    epochs = pd.read_csv(HERE / "collapsed_10k_epochs.csv")
    epochs = epochs[epochs.epoch <= 5]
    spe = steps.step_in_epoch.max()
    x = (steps.epoch - 1) + steps.step_in_epoch / spe
    fig, ax = plt.subplots(figsize=(12, 6.6))
    fig.subplots_adjust(left=0.08, right=0.95, top=0.66, bottom=0.13)
    header(fig, "Train and validation loss · 10k, collapsing MLP")
    legend_row(fig, [("train", BLUE), ("validation", CORAL)], y=0.81, dashed={"train": False, "validation": True})
    ax.plot(x, steps.train_loss, color=BLUE, alpha=0.15, lw=1)
    ax.plot(x, steps.train_loss.rolling(5, center=True, min_periods=1).mean(), color=BLUE, lw=2.8,
            solid_capstyle="round", zorder=4)
    line(ax, epochs.epoch, epochs.val_loss, CORAL, ls=(0, (4, 2.5)))
    ax.set_xticks(range(1, 6))
    ax.set_xlim(0, 5.3)
    ax.set_ylabel("loss per answer token")
    panel(ax, None, "epoch")
    card(fig, ax, px=0.035)
    save(fig, "collapse_loss")


SAME_CAPTION = ("The image depicts a person wearing a white shirt and a black vest, standing in front of a brick "
                "wall. The person is holding a white bag in their right hand and a black bag in their left hand.")
IMAGES = [("motorcycle.jpg", "night ride on a motorcycle", 1), ("dog.jpg", "close-up of a black dog", 2),
          ("sketch.jpg", "pencil sketch of a girl", 2), ("artifact.jpg", "round concrete artefact", 1)]


def plot_captions() -> None:
    from PIL import Image
    fig = plt.figure(figsize=(15, 7.4))
    header(fig, "Collapsed MLP · four images, one caption", y=0.93)
    fig.text(0.025, 0.80, "Generated for all four:", fontsize=12, fontweight="semibold", color=INK_2)
    import textwrap
    fig.text(0.025, 0.775, "\u201c" + textwrap.fill(SAME_CAPTION, 120) + "\u201d", fontsize=12.5, color=CORAL,
             style="italic", va="top", linespacing=1.5)
    w, gap = 0.2, 0.04
    for i, (name, what, judge) in enumerate(IMAGES):
        ax = fig.add_axes([0.04 + i * (w + gap), 0.12, w, w * 15 / 7.4])
        img = Image.open(HERE / "images" / name).convert("RGB")
        side = min(img.size)                       # centre-crop to a square so all cards match
        left, top = (img.width - side) // 2, (img.height - side) // 2
        img = img.crop((left, top, left + side, top + side)).resize((800, 800))
        ax.imshow(img)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(what, loc="left", fontsize=12, fontweight="semibold", color="#111827", pad=10)
        ax.text(0, -0.08, f"judge accuracy {judge} / 10", transform=ax.transAxes, fontsize=11, color=INK_2)
        card(fig, ax, px=0.012, top=0.07, bot=0.1)
    save(fig, "collapse_captions")


if __name__ == "__main__":
    plot_similarity()
    plot_loss()
    plot_captions()
