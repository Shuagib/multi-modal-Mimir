"""Judge scores per task (caption / count / QA) for the 256- vs 24-token runs.

usage: python task_breakdown.py <model_saves_dir> [256-tokens_mix613] [256-tokens_count300]

Expects <model_saves_dir>/256-tokens_best/logs/ and <model_saves_dir>/24-tokens_best/logs/
with one log_<time>_test.jsonl per run (written by train.py). Within a group the runs were
trained in the order 10k, 6k, 3k, 1k (run_all.sh), so sorting the files by time gives the size.
The optional second argument names the folder of a second set of 256-token runs with the same
even split (e.g. 256-tokens_mix613, 60/10/30 train mix); it adds task_overlay_mix613.{png,pdf}.

The task is read from the prompt (see extract_vm_features.py):
  "Describe the image"                 -> caption  (pixmo-cap)
  "How many ... are there in the image" -> count    (pixmo-count)
  anything else                        -> QA       (pixmo-cap-qa)
For count, exact-match accuracy (first number in the answer == reference) is also reported.

Writes task_scores.csv and task_scores.{png,pdf} next to this script.
"""
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).parent
RUN_ORDER = ["10k", "6k", "3k", "1k"]          # training order in run_all.sh
SIZES = ["1k", "3k", "6k", "10k"]             # plotting order
GROUPS = {"256": "256-tokens_best", "24": "24-tokens_best"}   # "mix" added from the CLI
PROJECTORS = {"256": "256 tokens", "24": "24 tokens"}
BASE = ["256", "24"]                                           # the even-split runs
EVEN = "33/33/33"
ROW_LABELS = {"256": f"256 tokens  ·  {EVEN}", "24": f"24 tokens  ·  {EVEN}",
              "mix": "256 tokens  ·  60/30/10", "c300": "256 tokens  ·  count 300, rest 2:1",
              "c3to1": "256 tokens  ·  count 300, rest 3:1"}
EXTRA = {"256-tokens_mix613": "mix", "256-tokens_count300": "c300",
         "256-tokens_count300_3to1": "c3to1"}   # folder -> key
TASKS = ["caption", "count", "QA"]

SURFACE, TEXT, TEXT_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#ebeae6"
PROJ_COLORS = {"256": "#2a78d6", "24": "#eb6834"}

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

NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}


def task_of(prompt: str) -> str:
    p = prompt.strip().lower()
    if p.startswith("describe the image"):
        return "caption"
    if p.startswith("how many") and p.rstrip("?. ").endswith("are there in the image"):
        return "count"
    return "QA"


def first_number(text: str) -> int | None:
    m = re.search(r"\d+", text)
    if m:
        return int(m.group())
    for word in re.findall(r"[a-z]+", text.lower()):
        if word in NUMBER_WORDS:
            return NUMBER_WORDS[word]
    return None


def load(model_saves: Path) -> pd.DataFrame:
    rows = []
    for proj, group in GROUPS.items():
        if not (model_saves / group / "logs").is_dir():
            print(f"warning: no {model_saves / group / 'logs'}, skipping")
            continue
        files = sorted((model_saves / group / "logs").glob("log_*_test.jsonl"))
        if len(files) != len(RUN_ORDER):
            print(f"warning: {group} has {len(files)} test files, expected {len(RUN_ORDER)}")
        for size, f in zip(RUN_ORDER, files):
            print(f"{group:16} {size:>4}  <-  {f.name}")
            for line in f.read_text().splitlines():
                r = json.loads(line)
                task = task_of(r["prompt"])
                exact = None
                if task == "count":
                    exact = float(first_number(r["generated"]) == first_number(r["reference"]))
                rows.append({"proj": proj, "size": size, "task": task,
                             "accuracy": r["accuracy"], "coverage": r["coverage"], "exact": exact})
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    out = (df.groupby(["proj", "size", "task"])
             .agg(n=("accuracy", "size"), judge_acc=("accuracy", "mean"),
                  judge_cov=("coverage", "mean"), count_exact=("exact", "mean"))
             .reset_index())
    out["size"] = pd.Categorical(out["size"], SIZES, ordered=True)
    return out.sort_values(["proj", "task", "size"])


def plot(summary: pd.DataFrame):
    panels = [("caption", "judge_acc", "Caption  ·  judge accuracy (1–10)"),
              ("QA", "judge_acc", "QA  ·  judge accuracy (1–10)"),
              ("count", "judge_acc", "Count  ·  judge accuracy (1–10)"),
              ("count", "count_exact", "Count  ·  exact-match accuracy")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.4))
    fig.subplots_adjust(left=0.05, right=0.98, top=0.74, bottom=0.14, wspace=0.28)
    fig.text(0.05, 0.94, "Test scores per task  ·  256 vs. 24 image tokens",
             fontsize=15, fontweight="bold", color=TEXT)
    fig.text(0.05, 0.895, "Best checkpoint per run, 100 test images per task. Count exact match = "
             "first number in the answer equals the reference.", fontsize=9.5, color=MUTED)
    xs = range(len(SIZES))
    for ax, (task, col, title) in zip(axes, panels):
        series = {}
        for proj in BASE:
            s = summary[(summary.proj == proj) & (summary.task == task)].set_index("size")[col]
            series[proj] = [s.get(size) for size in SIZES]
            ax.plot(xs, series[proj], color=PROJ_COLORS[proj], lw=2, marker="o", ms=7,
                    mec=SURFACE, mew=2, zorder=5)
        for x in xs:
            pts = [(series[p][x], p) for p in BASE if pd.notna(series[p][x])]
            for y, _p in pts:
                higher = y >= max(v for v, _ in pts)
                txt = f"{y:.0%}" if col == "count_exact" else f"{y:.2f}"
                ax.annotate(txt, (x, y), xytext=(0, 10 if higher else -15), textcoords="offset points",
                            ha="center", fontsize=8.5, color=TEXT)
        vals = [v for ys in series.values() for v in ys if pd.notna(v)]
        if vals:
            pad = 0.08 if col == "count_exact" else 0.35
            ax.set_ylim(min(vals) - pad, max(vals) + pad)
        if col == "count_exact":
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_title(title, fontsize=10.5, color=TEXT, loc="left")
        ax.set_xticks(list(xs), SIZES)
        ax.set_xlim(-0.4, len(SIZES) - 0.6)
        ax.set_xlabel("train samples")
    handles = [Line2D([], [], color=PROJ_COLORS[p], lw=2.5, marker="o", ms=5, mec=SURFACE, label=PROJECTORS[p])
               for p in BASE]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.98, 0.93), ncol=2)
    out = HERE / "task_scores.png"
    fig.savefig(out, dpi=220)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"saved {out.name} and {out.with_suffix('.pdf').name}")


TASK_COLORS = {"caption": "#2a78d6", "count": "#eb6834", "QA": "#1baf7a"}  # fixed order


def plot_overlay(summary: pd.DataFrame, keys: list[str], title: str, name: str):
    """2×2: rows = run group, columns = judge accuracy / coverage, one line per task."""
    n = len(keys)
    h = 7.6 if n == 2 else 3.6 * n + 0.4
    fig, axes = plt.subplots(n, 2, figsize=(11, h), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.07, right=0.90, top=1 - 1.2 / h, bottom=0.6 / h, wspace=0.10, hspace=0.32)
    fig.text(0.07, 1 - 0.38 / h, title, fontsize=15, fontweight="bold", color=TEXT)
    fig.text(0.07, 1 - 0.65 / h, "Train mix in % caption / QA / count. 100 test images per task, Qwen2.5-7B judge (1–10).",
             fontsize=9.5, color=MUTED)
    xs = list(range(len(SIZES)))
    vals = summary[summary.proj.isin(keys)][["judge_acc", "judge_cov"]].to_numpy().ravel()
    lo, hi = float(pd.Series(vals).min()), float(pd.Series(vals).max())
    for r, proj in enumerate(keys):
        for c, (col, metric) in enumerate([("judge_acc", "Accuracy"), ("judge_cov", "Coverage")]):
            ax = axes[r, c]
            ends = []
            for task in TASKS:
                s = summary[(summary.proj == proj) & (summary.task == task)].set_index("size")[col]
                ys = [s.get(size) for size in SIZES]
                ax.plot(xs, ys, color=TASK_COLORS[task], lw=2, marker="o", ms=6,
                        mec=SURFACE, mew=1.5, zorder=5)
                if pd.notna(ys[-1]):
                    ends.append([ys[-1], task])
            # end labels, nudged apart so they never overlap
            ends.sort()
            min_gap = (hi - lo + 0.6) * 0.07
            for i in range(1, len(ends)):
                ends[i][0] = max(ends[i][0], ends[i - 1][0] + min_gap)
            for y, task in ends:
                v = summary[(summary.proj == proj) & (summary.task == task) & (summary["size"] == SIZES[-1])][col]
                ax.annotate(f"{task} {float(v.iloc[0]):.2f}", (xs[-1], y), xytext=(8, 0),
                            textcoords="offset points", va="center", fontsize=8.5,
                            color=TASK_COLORS[task], annotation_clip=False)
            ax.set_title(f"{ROW_LABELS[proj]}  ·  {metric}", fontsize=10, color=TEXT, loc="left")
            ax.set_xticks(xs, SIZES)
            ax.set_xlim(-0.3, len(SIZES) - 0.7)
            ax.set_ylim(lo - 0.3, hi + 0.3)
            if r == n - 1:
                ax.set_xlabel("train samples")
            if c == 0:
                ax.set_ylabel("judge score")
    handles = [Line2D([], [], color=TASK_COLORS[t], lw=2.5, marker="o", ms=5, mec=SURFACE, label=t)
               for t in TASKS]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.90, 1 - 0.38 / h), ncol=3)
    out = HERE / f"{name}.png"
    fig.savefig(out, dpi=220)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"saved {out.name} and {out.with_suffix('.pdf').name}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for folder in sys.argv[2:]:
        GROUPS[EXTRA[folder]] = folder
    df = load(Path(sys.argv[1]))
    if df.empty:
        sys.exit("no test results found")
    summary = summarise(df)
    summary.to_csv(HERE / "task_scores.csv", index=False, float_format="%.3f")
    with pd.option_context("display.width", 120):
        print(summary.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    plot(summary)
    plot_overlay(summary, BASE, "Judge scores per task  ·  256 vs. 24 image tokens", "task_overlay")
    have = set(summary.proj)
    if "mix" in have:
        plot_overlay(summary, ["256", "mix"], "Judge scores per task  ·  even vs. caption-heavy mix",
                     "task_overlay_mix613")
    mixes = [k for k in ["256", "mix", "c300"] if k in have]
    if len(mixes) == 3:
        plot_overlay(summary, mixes, "Judge scores per task  ·  three train mixes  ·  256 tokens",
                     "task_overlay_mixes")
    if {"c300", "c3to1"} <= have:
        plot_overlay(summary, ["c300", "c3to1"], "Judge scores per task  ·  caption:QA 2:1 vs. 3:1",
                     "task_overlay_3to1")
