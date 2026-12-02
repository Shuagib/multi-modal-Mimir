"""HRM vs. Mimir on the 3:1 data (count 300, rest 3:1), 256 image tokens.

usage: python3 hrm_vs_mimir.py        (after task_breakdown.py ... hrm_count300_3to1)
writes
  hrm_loss_drop.png   validation loss per epoch, indexed to epoch 1 (= 100 %), one card per size.
                      Absolute losses are not comparable (different tokenizers), the relative drop is.
  hrm_judge.png       judge accuracy per task, HRM vs. Mimir
"""
import pandas as pd
import matplotlib.pyplot as plt

from modern_style import HERE, SIZES, BLUE, CORAL, card, header, legend_row, line, panel, save
from modern_overlay import compare

LOGS = {  # size -> log csv (the 3:1 Mimir 3k run crashed once; 095440 is the finished rerun)
    "mimir": {"10k": "20261129-223706", "6k": "20261130-010907", "3k": "20261130-095440",
              "1k": "20261130-110601"},
    "hrm": {"10k": "20261130-124516", "6k": "20261130-141741", "3k": "20261130-151455",
            "1k": "20261130-154805"},
}
FOLDER = {"mimir": "256-tokens_count300_3to1", "hrm": "hrm_count300_3to1"}
MODELS = [("mimir", "Mimir", BLUE), ("hrm", "HRM", CORAL)]
HRM_EPOCH5_OK = False   # set True once finish_runs has rerun under transformers 5.24.1


def val_per_epoch(model: str, size: str) -> pd.Series:
    df = pd.read_csv(HERE / "model_saves" / FOLDER[model] / "logs" / f"log_{LOGS[model][size]}.csv")
    end = df[df.step.astype(str) == "end"].astype({"epoch": int, "val_loss": float})
    s = end.set_index("epoch").val_loss
    if model == "hrm" and not HRM_EPOCH5_OK:
        s = s[s.index < 5]
    return s


def plot_loss_drop() -> None:
    fig, axes = plt.subplots(1, 4, figsize=(17, 5.6), sharey=True)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.62, bottom=0.15, wspace=0.3)
    header(fig, "Validation loss drop · HRM vs. Mimir")
    legend_row(fig, [(label, c) for _, label, c in MODELS], y=0.79)
    for ax, size in zip(axes, SIZES):
        for model, _, color in MODELS:
            s = val_per_epoch(model, size)
            pct = 100 * s / s.iloc[0]
            line(ax, s.index, pct, color)
            ax.annotate(f"{pct.iloc[-1] - 100:+.1f}%", (s.index[-1], pct.iloc[-1]), xytext=(10, 0),
                        textcoords="offset points", va="center", fontsize=12, fontweight="bold",
                        color=color, annotation_clip=False)
        ax.set_xticks(range(1, 6))
        ax.set_xlim(0.7, 5.9)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
        panel(ax, size, "epoch")
        card(fig, ax, px=0.022)
    axes[0].set_ylabel("val loss vs. epoch 1")
    save(fig, "hrm_loss_drop")


if __name__ == "__main__":
    plot_loss_drop()
    scores = pd.read_csv(HERE / "task_scores.csv")
    if "hrm" in set(scores.proj):
        groups = [("c3to1", "Mimir", BLUE), ("hrm", "HRM", CORAL)]
        compare(scores, groups, "judge_acc", "HRM vs. Mimir", "hrm_judge")
    else:
        print("no hrm rows in task_scores.csv: run task_breakdown.py with hrm_count300_3to1")
