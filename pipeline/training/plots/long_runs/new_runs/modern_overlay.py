"""All per-task figures in the modern card style, from task_scores.csv (run task_breakdown.py first).

usage: python3 modern_overlay.py
writes
  task_even.png      even 33/33/33 split, 256 tokens: the three tasks overlaid in one card
  {task,exact,f1}_splits.png   one card per task, all train mixes overlaid (judge / exact match / F1)
  {task,exact,f1}_tokens.png   same, 256 vs 24 image tokens (even split)
"""
import pandas as pd
import matplotlib.pyplot as plt

from modern_style import (HERE, SIZES, TASKS, TASK_COLORS, PROJ_COLORS, PROJ_LABELS, INK_2,
                          SLATE, BLUE, TEAL, CORAL, card, header, legend_row, line, size_axis, save)

SPLITS = [("256", "33 / 33 / 33", SLATE), ("mix", "60 / 30 / 10", BLUE),
          ("c300", "count 300 · rest 2:1", TEAL), ("c3to1", "count 300 · rest 3:1", CORAL)]
XS = list(range(len(SIZES)))


def series(df: pd.DataFrame, proj: str, task: str, col: str = "judge_acc") -> list[float]:
    s = df[(df.proj == proj) & (df.task == task)].set_index("size")[col]
    return [float(s[z]) if z in s.index else float("nan") for z in SIZES]


def fit(ax, all_ys: list[list[float]], min_pad: float = 0.25) -> None:
    vals = [v for ys in all_ys for v in ys if v == v]
    lo, hi = min(vals), max(vals)
    pad = max(min_pad, (hi - lo) * 0.15)
    ax.set_ylim(lo - pad, hi + pad)


def three_cards(title: str, legend: list[tuple[str, str]]):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6))
    fig.subplots_adjust(left=0.065, right=0.95, top=0.62, bottom=0.17, wspace=0.36)
    header(fig, title)
    legend_row(fig, legend, y=0.79)
    return fig, axes


def end_labels(ax, ys: list[float], label: str, color: str) -> None:
    ax.annotate(label, (XS[-1], ys[-1]), xytext=(16, 7), textcoords="offset points",
                va="center", fontsize=11, color=INK_2, annotation_clip=False)
    ax.annotate(f"{ys[-1]:.1f}", (XS[-1], ys[-1]), xytext=(16, -10), textcoords="offset points",
                va="center", fontsize=16, fontweight="bold", color=color, annotation_clip=False)


def plot_even(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 6.6))
    fig.subplots_adjust(left=0.09, right=0.93, top=0.78, bottom=0.15)
    header(fig, "Judge accuracy per task · even split")
    ax.set_ylim(1, 10.4)
    for task, label in TASKS:
        ys = series(df, "256", task)
        line(ax, XS, ys, TASK_COLORS[task], fill=True)
        end_labels(ax, ys, label, TASK_COLORS[task])
    size_axis(ax)
    ax.set_xlim(-0.25, len(SIZES) - 1 + 0.85)
    card(fig, ax)
    save(fig, "task_even")


METRICS = {"judge_acc": "Judge accuracy", "exact": "Exact match", "f1": "Token F1"}


def compare(df: pd.DataFrame, groups: list[tuple[str, str, str]], col: str, what: str, name: str) -> None:
    """One card per task, one line per group (key, label, colour), for a metric column."""
    groups = [g for g in groups if g[0] in set(df.proj)]
    fig, axes = three_cards(f"{METRICS[col]} per task · {what}", [(label, c) for _, label, c in groups])
    px = 0.04
    if col == "exact":                       # "100%" labels are wider: give them room inside the card
        fig.subplots_adjust(left=0.08, right=0.93, wspace=0.55)
        px = 0.05
    for ax, (task, title) in zip(axes, TASKS):
        if col == "exact":
            ax.set_ylim(-0.04, 1.04)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        else:
            fit(ax, [series(df, k, task, col) for k, _, _ in groups], min_pad=0.25 if col == "judge_acc" else 0.02)
        for key, _, color in groups:
            line(ax, XS, series(df, key, task, col), color)
        size_axis(ax, title)
        card(fig, ax, px=px)
    save(fig, name)


TOKENS = [(k, PROJ_LABELS[k], PROJ_COLORS[k]) for k in PROJ_COLORS]


if __name__ == "__main__":
    data = pd.read_csv(HERE / "task_scores.csv")
    plot_even(data)
    for col, tag in (("judge_acc", "task"), ("exact", "exact"), ("f1", "f1")):
        compare(data, SPLITS, col, "train mixes", f"{tag}_splits")
        compare(data, TOKENS, col, "256 vs. 24 tokens", f"{tag}_tokens")
