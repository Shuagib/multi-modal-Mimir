"""Train/validation curves for the 256-token vs 24-token projector runs (best checkpoint).

usage: python plot_projector_runs.py run_both.out

Reads the combined log written by run_both.sh (8 runs: 10k/6k/3k/1k for each projector),
splits it per run and writes, next to this script:
  train_val_256.{png,pdf}     train + val loss per data size, 256-token projector
  train_val_24.{png,pdf}      same, 24-token projector
  val_by_size.{png,pdf}       val loss per epoch, 256 vs 24, one panel per data size
  test_scores.{png,pdf}       test judge accuracy/coverage of the best checkpoints
"""
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).parent
SIZES = ["1k", "3k", "6k", "10k"]
PROJECTORS = {"256": "256 tokens", "24": "24 tokens"}

SURFACE, TEXT, TEXT_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#ebeae6"
SIZE_COLORS = {"1k": "#2a78d6", "3k": "#eb6834", "6k": "#1baf7a", "10k": "#6250d6"}  # fixed order
PROJ_COLORS = {"256": "#2a78d6", "24": "#eb6834"}
VAL_DASH = (0, (4, 2.5))

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9.5,
    "font.sans-serif": ["Noto Sans", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 1,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,
    "xtick.major.pad": 6, "ytick.major.pad": 6,
    "legend.frameon": False, "legend.fontsize": 9, "legend.labelcolor": TEXT_2,
})


# ── parsing ──────────────────────────────────────────────────────────────────

def split_runs(text: str) -> list[dict]:
    """One dict per 'start:' block: size, projector, step rows, epoch rows, test scores."""
    blocks = re.split(r"^(?=start: )", text, flags=re.M)[1:]
    runs = []
    for block in blocks:
        size = re.search(r"\|\s+(\d+k)\s+epochs=", block)
        proj = re.search(r"model_saves/(\d+)-tokens", block)
        if not size or not proj:
            continue  # unfinished or failed run
        steps, epochs = [], []
        for line in block.splitlines():
            if not line.startswith("│"):
                continue
            cells = [c.strip() for c in line.strip("│").split("│")]
            if len(cells) < 8 or not cells[0].isdigit():
                continue
            epoch, step, train, _lr, val, gap = cells[:6]
            if step == "end":
                epochs.append({"epoch": int(epoch), "val_loss": float(val), "gap": float(gap)})
            else:
                steps.append({"epoch": int(epoch), "step": int(step), "train_loss": float(train)})
        scores = {k: float(v) for k, v in re.findall(r"│ (test loss|judge acc|judge cov)\s+│ ([\d.]+)", block)}
        runs.append({"size": size.group(1), "proj": proj.group(1),
                     "steps": pd.DataFrame(steps), "epochs": pd.DataFrame(epochs), "scores": scores})
    return runs


def epoch_axis(s: pd.DataFrame) -> pd.Series:
    """Fractional epoch for each logged step (steps per epoch = largest step seen + 1)."""
    spe = s.step.max() + 1
    return (s.epoch - 1) + s.step / spe


# ── figures ──────────────────────────────────────────────────────────────────

def header(fig, title, subtitle):
    fig.text(0.07, 0.94, title, fontsize=15, fontweight="bold", color=TEXT)
    fig.text(0.07, 0.895, subtitle, fontsize=9.5, color=MUTED)


def save(fig, name):
    out = HERE / f"{name}.png"
    fig.savefig(out, dpi=220)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"saved {out.name} and {out.with_suffix('.pdf').name}")


def train_val(runs, proj):
    fig, ax = plt.subplots(figsize=(10, 5.6))
    fig.subplots_adjust(left=0.08, right=0.95, top=0.80, bottom=0.11)
    header(fig, f"Train vs. validation loss  ·  {PROJECTORS[proj]}",
           "Colour = data size. Solid = train (smoothed), dashed with dots = validation (end of epoch). "
           "Large dot = best epoch, the saved checkpoint.")
    mine = {r["size"]: r for r in runs if r["proj"] == proj}
    labels = {}
    for size in (s for s in SIZES if s in mine):
        r, c = mine[size], SIZE_COLORS[size]
        s, d = r["steps"], r["epochs"]
        if not s.empty:
            x = epoch_axis(s)
            win = max(3, len(s) // 25)
            ax.plot(x, s.train_loss, color=c, alpha=0.12, lw=1)
            ax.plot(x, s.train_loss.rolling(win, center=True, min_periods=1).mean(), color=c, lw=2)
        ax.plot(d.epoch, d.val_loss, color=c, lw=2, ls=VAL_DASH)
        ax.plot(d.epoch, d.val_loss, "o", ms=6, color=c, mec=SURFACE, mew=2, zorder=5)
        b = d.val_loss.idxmin()
        ax.plot(d.epoch[b], d.val_loss[b], "o", ms=10, color=c, mec=SURFACE, mew=2, zorder=6)
        labels[size] = f"{size} train samples  ·  best val {d.val_loss[b]:.3f} (epoch {d.epoch[b]})"
    n_ep = max(len(r["epochs"]) for r in mine.values())
    ax.set_xticks(range(1, n_ep + 1))
    ax.set_xlim(0, n_ep + 0.4)
    ax.set_xlabel("epoch")
    ax.set_ylabel("cross-entropy per answer token")
    handles = [Line2D([], [], color=SIZE_COLORS[s], lw=2.5, label=labels[s]) for s in SIZES if s in mine]
    handles += [Line2D([], [], color=MUTED, lw=2, label="train"),
                Line2D([], [], color=MUTED, lw=2, ls=VAL_DASH, marker="o", ms=5, mec=SURFACE, label="validation")]
    ax.legend(handles=handles, loc="upper right", handlelength=2.4, ncol=1)
    save(fig, f"train_val_{proj}")


def val_by_size(runs):
    fig, axes = plt.subplots(1, 4, figsize=(12, 4.4), sharey=True)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.74, bottom=0.14, wspace=0.08)
    header(fig, "Validation loss per epoch  ·  256 vs. 24 image tokens",
           "One panel per data size. Large dot = best epoch (the saved checkpoint).")
    by = {(r["size"], r["proj"]): r for r in runs}
    for ax, size in zip(axes, SIZES):
        for proj in PROJECTORS:
            r = by.get((size, proj))
            if r is None:
                continue
            d, c = r["epochs"], PROJ_COLORS[proj]
            ax.plot(d.epoch, d.val_loss, color=c, lw=2)
            ax.plot(d.epoch, d.val_loss, "o", ms=5, color=c, mec=SURFACE, mew=1.5, zorder=5)
            b = d.val_loss.idxmin()
            ax.plot(d.epoch[b], d.val_loss[b], "o", ms=9, color=c, mec=SURFACE, mew=2, zorder=6)
        ax.set_title(f"{size} train samples", fontsize=10.5, color=TEXT, loc="left")
        ax.set_xticks(range(1, 6))
        ax.set_xlabel("epoch")
    axes[0].set_ylabel("validation loss")
    handles = [Line2D([], [], color=PROJ_COLORS[p], lw=2.5, marker="o", ms=5, mec=SURFACE, label=PROJECTORS[p])
               for p in PROJECTORS]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.98, 0.93), ncol=2)
    save(fig, "val_by_size")


def test_scores(runs):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.74, bottom=0.14, wspace=0.12)
    header(fig, "Test judge scores of the best checkpoints",
           "Qwen2.5-7B judge on 300 held-out test images, scale 1–10.")
    by = {(r["size"], r["proj"]): r["scores"] for r in runs}
    xs = range(len(SIZES))
    for ax, key, title in zip(axes, ["judge acc", "judge cov"], ["Accuracy", "Coverage"]):
        series = {p: [by.get((s, p), {}).get(key) for s in SIZES] for p in PROJECTORS}
        for proj, ys in series.items():
            ax.plot(xs, ys, color=PROJ_COLORS[proj], lw=2, marker="o", ms=7, mec=SURFACE, mew=2, zorder=5)
        # label above the higher of the two points and below the lower one, so they never collide
        for x in xs:
            pts = [(series[p][x], p) for p in PROJECTORS if series[p][x] is not None]
            for y, p in pts:
                higher = y >= max(v for v, _ in pts)
                ax.annotate(f"{y:.2f}", (x, y), xytext=(0, 10 if higher else -15),
                            textcoords="offset points", ha="center", fontsize=8.5, color=TEXT)
        lo = min(v for ys in series.values() for v in ys if v is not None)
        hi = max(v for ys in series.values() for v in ys if v is not None)
        ax.set_ylim(lo - 0.35, hi + 0.3)
        ax.set_title(title, fontsize=10.5, color=TEXT, loc="left")
        ax.set_xticks(list(xs), [f"{s}" for s in SIZES])
        ax.set_xlabel("train samples")
        ax.set_xlim(-0.4, len(SIZES) - 0.6)
    axes[0].set_ylabel("judge score")
    handles = [Line2D([], [], color=PROJ_COLORS[p], lw=2.5, marker="o", ms=5, mec=SURFACE, label=PROJECTORS[p])
               for p in PROJECTORS]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.97, 0.93), ncol=2)
    save(fig, "test_scores")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    runs = split_runs(Path(sys.argv[1]).read_text(errors="replace"))
    if not runs:
        sys.exit("no finished runs found in the log")
    print(f"found {len(runs)} runs: " + ", ".join(f"{r['size']}/{r['proj']}" for r in runs))
    for proj in PROJECTORS:
        if any(r["proj"] == proj for r in runs):
            train_val(runs, proj)
    val_by_size(runs)
    test_scores(runs)
