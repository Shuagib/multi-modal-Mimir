"""Mimir, even task split (33/33/33), 256 tokens: effect of training-set size.

usage: python3 even_split_sizes.py      (from new_runs/)  ->  even_split_sizes.png

Loss and image gap: validation set, at the best epoch (lowest val loss), from the run csv.
Judge: mean accuracy / coverage over the 300 test samples (_test.jsonl).
"""
import csv
import json

import matplotlib.pyplot as plt

from modern_style import BLUE, CORAL, HERE, TEAL, card, header, legend_row, line, save, size_axis

LOGS = HERE / "model_saves" / "256-tokens_best" / "logs"
RUNS = {"1k": "log_20261128-041022", "3k": "log_20261128-030242",
        "6k": "log_20261128-012111", "10k": "log_20261127-225109"}


def best_epoch(stem: str) -> tuple[float, float]:
    """(val loss, image gap) at the epoch with the lowest validation loss."""
    with open(LOGS / f"{stem}.csv") as fh:
        ends = [r for r in csv.DictReader(fh) if r["step"] == "end"]
    best = min(ends, key=lambda r: float(r["val_loss"]))
    return float(best["val_loss"]), float(best["gap"])


def judge(stem: str) -> tuple[float, float]:
    with open(LOGS / f"{stem}_test.jsonl") as fh:
        rows = [json.loads(line) for line in fh]
    mean = lambda k: sum(r[k] for r in rows if r.get(k) is not None) / sum(r.get(k) is not None for r in rows)
    return mean("accuracy"), mean("coverage")


val = [best_epoch(s) for s in RUNS.values()]
jud = [judge(s) for s in RUNS.values()]
xs = range(len(RUNS))

fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
fig.subplots_adjust(left=0.085, right=0.945, top=0.66, bottom=0.19, wspace=0.42)
header(fig, "Training-set size · Mimir, even task split")
legend_row(fig, [("judge accuracy", TEAL), ("judge coverage", TEAL)], y=0.81,
           dashed={"judge accuracy": False, "judge coverage": True})

for ax, ys in zip(axes, ([v[0] for v in val], [v[1] for v in val], [y for j in jud for y in j])):
    lo, hi = min(ys), max(ys)
    ax.set_ylim(lo - 0.12 * (hi - lo), hi + 0.12 * (hi - lo))

line(axes[0], xs, [v[0] for v in val], BLUE, fill=True)
size_axis(axes[0], "Validation loss")
line(axes[1], xs, [v[1] for v in val], CORAL, fill=True)
size_axis(axes[1], "Image gap")
line(axes[2], xs, [j[0] for j in jud], TEAL, fill=True)
line(axes[2], xs, [j[1] for j in jud], TEAL, ls=(0, (3, 2)), ms=0)
size_axis(axes[2], "Judge score on test (1–10)")

for ax in axes:
    card(fig, ax, px=0.045, bot=0.16)
save(fig, "even_split_sizes")
