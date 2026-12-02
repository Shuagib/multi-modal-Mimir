"""Train/validation curves for the 256-token vs 24-token projector runs (best checkpoint).

usage: python plot_projector_runs.py run_both.out

Reads the combined log written by run_both.sh (8 runs: 10k/6k/3k/1k for each projector),
splits it per run and writes, next to this script:
  train_val_256.png     train + val loss per data size, 256-token projector
  train_val_24.png      same, 24-token projector
  val_by_size.png       val loss per epoch, 256 vs 24, one panel per data size
  test_scores.png       test judge accuracy/coverage of the best checkpoints
"""
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from modern_style import (SIZES, SIZE_COLORS, PROJ_COLORS, PROJ_LABELS as PROJECTORS, INK_2, MUTED,
                          card, header, legend_row, line, panel, size_axis, save)

VAL_DASH = (0, (4, 2.5))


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

def train_val(runs, proj):
    mine = {r["size"]: r for r in runs if r["proj"] == proj}
    sizes = [s for s in SIZES if s in mine]
    fig, ax = plt.subplots(figsize=(12, 6.8))
    fig.subplots_adjust(left=0.08, right=0.95, top=0.64, bottom=0.13)
    header(fig, f"Train and validation loss · {PROJECTORS[proj]}")
    legend_row(fig, [(f"{s}  ·  best {mine[s]['epochs'].val_loss.min():.3f}", SIZE_COLORS[s]) for s in sizes]
               + [("train", MUTED), ("validation", MUTED)], y=0.79,
               dashed={"train": False, "validation": True})
    for size in sizes:
        r, c = mine[size], SIZE_COLORS[size]
        s, d = r["steps"], r["epochs"]
        if not s.empty:
            x = epoch_axis(s)
            win = max(3, len(s) // 25)
            ax.plot(x, s.train_loss, color=c, alpha=0.10, lw=1)
            ax.plot(x, s.train_loss.rolling(win, center=True, min_periods=1).mean(), color=c, lw=2.6,
                    solid_capstyle="round")
        line(ax, d.epoch, d.val_loss, c, ls=VAL_DASH, ms=45, lw=2.2)
        b = d.val_loss.idxmin()
        ax.scatter(d.epoch[b], d.val_loss[b], s=150, color=c, edgecolor="white", linewidth=2.5, zorder=6)
    n_ep = max(len(r["epochs"]) for r in mine.values())
    ax.set_xticks(range(1, n_ep + 1))
    ax.set_xlim(0, n_ep + 0.3)
    lo = min(r["steps"].train_loss.min() for r in mine.values() if not r["steps"].empty)
    hi = max(max(r["epochs"].val_loss.max(), r["steps"].train_loss.head(5).max() if not r["steps"].empty else 0)
             for r in mine.values())
    ax.set_ylim(lo - 0.05, hi + 0.05)
    ax.set_ylabel("loss per answer token")
    panel(ax, None, "epoch")
    card(fig, ax, px=0.035)
    save(fig, f"train_val_{proj}")


def val_by_size(runs):
    fig, axes = plt.subplots(1, 4, figsize=(16, 5.4), sharey=True)
    fig.subplots_adjust(left=0.06, right=0.96, top=0.60, bottom=0.17, wspace=0.42)
    header(fig, "Validation loss · 256 vs. 24 tokens")
    legend_row(fig, [(PROJECTORS[p], PROJ_COLORS[p]) for p in PROJECTORS], y=0.79)
    by = {(r["size"], r["proj"]): r for r in runs}
    for ax, size in zip(axes, SIZES):
        for proj in PROJECTORS:
            r = by.get((size, proj))
            if r is None:
                continue
            d, c = r["epochs"], PROJ_COLORS[proj]
            line(ax, d.epoch, d.val_loss, c, ms=45, lw=2.6)
            b = d.val_loss.idxmin()
            ax.scatter(d.epoch[b], d.val_loss[b], s=140, color=c, edgecolor="white", linewidth=2.5, zorder=6)
        ax.set_xticks(range(1, 6))
        ax.tick_params(labelleft=True)
        panel(ax, f"{size} train samples", "epoch")
        card(fig, ax, px=0.03)
    save(fig, "val_by_size")


def test_scores(runs):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    fig.subplots_adjust(left=0.075, right=0.94, top=0.62, bottom=0.17, wspace=0.30)
    header(fig, "Test judge scores · 256 vs. 24 tokens")
    legend_row(fig, [(PROJECTORS[p], PROJ_COLORS[p]) for p in PROJECTORS], y=0.79)
    by = {(r["size"], r["proj"]): r["scores"] for r in runs}
    xs = list(range(len(SIZES)))
    for ax, key, title in zip(axes, ["judge acc", "judge cov"], ["Accuracy", "Coverage"]):
        series = {p: [by.get((s, p), {}).get(key, float("nan")) for s in SIZES] for p in PROJECTORS}
        vals = [v for ys in series.values() for v in ys if v == v]
        ax.set_ylim(min(vals) - 0.4, max(vals) + 0.4)
        for proj, ys in series.items():
            line(ax, xs, ys, PROJ_COLORS[proj], fill=(proj == "256"))
            for x, y in zip(xs, ys):
                if y == y:
                    up = y >= max(v for v in (series[p][x] for p in PROJECTORS) if v == v)
                    ax.annotate(f"{y:.2f}", (x, y), xytext=(0, 12 if up else -18), textcoords="offset points",
                                ha="center", fontsize=9.5, color=INK_2)
        size_axis(ax, title)
        card(fig, ax, px=0.045)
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
