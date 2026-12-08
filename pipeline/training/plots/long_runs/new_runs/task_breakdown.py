"""Judge scores per task (caption / count / QA) for the 256- vs 24-token runs.

usage: python task_breakdown.py <model_saves_dir> [256-tokens_mix613] [256-tokens_count300]

Expects <model_saves_dir>/256-tokens_best/logs/ and <model_saves_dir>/24-tokens_best/logs/
with one log_<time>_test.jsonl per run (written by train.py). Within a group the runs were
trained in the order 10k, 6k, 3k, 1k (run_all.sh), so sorting the files by time gives the size.
The optional second argument names the folder of a second set of 256-token runs with the same
even split (e.g. 256-tokens_mix613, 60/10/30 train mix); it adds task_overlay_mix613.png.

The task is read from the prompt (see extract_vm_features.py):
  "Describe the image"                 -> caption  (pixmo-cap)
  "How many ... are there in the image" -> count    (pixmo-count)
  anything else                        -> QA       (pixmo-cap-qa)
For count, exact-match accuracy (first number in the answer == reference) is also reported.

Writes task_scores.csv next to this script; modern_overlay.py draws the figures.
"""
import json
import re
import string
from collections import Counter
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
RUN_ORDER = ["10k", "6k", "3k", "1k"]          # training order in run_all.sh
SIZES = ["1k", "3k", "6k", "10k"]             # plotting order
GROUPS = {"256": "256-tokens_best", "24": "24-tokens_best"}   # "mix" added from the CLI
EXTRA = {"256-tokens_mix613": "mix", "256-tokens_count300": "c300",
         "256-tokens_count300_3to1": "c3to1", "hrm_count300_3to1": "hrm",
         "qwen_count300_3to1": "qwen"}   # folder -> key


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


ARTICLES = re.compile(r"\b(a|an|the|en|et|den|det|de)\b")


def normalize(text: str) -> str:
    """SQuAD-style: lowercase, drop punctuation and articles, squeeze spaces."""
    text = "".join(ch for ch in text.lower() if ch not in string.punctuation)
    return " ".join(ARTICLES.sub(" ", text).split())


def f1(gen: str, ref: str) -> float:
    g, r = normalize(gen).split(), normalize(ref).split()
    if not g or not r:
        return float(g == r)
    shared = sum((Counter(g) & Counter(r)).values())
    if shared == 0:
        return 0.0
    p, rc = shared / len(g), shared / len(r)
    return 2 * p * rc / (p + rc)


def exact_match(gen: str, ref: str, task: str) -> float:
    """Count: first number equal. Caption/QA: normalized strings identical."""
    if task == "count":
        return float(first_number(gen) is not None and first_number(gen) == first_number(ref))
    return float(normalize(gen) == normalize(ref))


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
                gen, ref = r["generated"], r["reference"]
                rows.append({"proj": proj, "size": size, "task": task,
                             "accuracy": r["accuracy"], "coverage": r["coverage"],
                             "exact": exact_match(gen, ref, task), "f1": f1(gen, ref)})
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    out = (df.groupby(["proj", "size", "task"])
             .agg(n=("accuracy", "size"), judge_acc=("accuracy", "mean"),
                  judge_cov=("coverage", "mean"), exact=("exact", "mean"), f1=("f1", "mean"))
             .reset_index())
    out["size"] = pd.Categorical(out["size"], SIZES, ordered=True)
    return out.sort_values(["proj", "task", "size"])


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
    print("wrote task_scores.csv, now run: python3 modern_overlay.py")
