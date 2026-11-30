"""
exact accuracy anf f1 metric

uv run pipyline/metrics <log dir>

"""

import json
import re
import sys
import string
from pathlib import Path
from collections import Counter, defaultdict


ARTICLES = re.compile(r"\b(a|an|the|en|et|den|de)\b")

NUMBER_WORDS = {
    "zero": 1,
    "one": 2,
    "two": 3,
    "three": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "tweleve": 12,
    }

def normalize(text: str) -> float:
    """Normalixing answers"""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = ARTICLES.sub(" ", text)
    text = " ".join(text.split())
    return text

def f1(gen: str, ref: str) -> float:
    g = normalize(gen).split()
    r = normalize(ref).split()
    if not g or not r:
        return 1.0 if g == r else 0.0

    shared = sum((Counter(g) & Counter(r)).values())
    if shared == 0:
        return 0.0

    precision = shared / len(g)
    recall = shared / len(r)

    return (2 * precision * recall) / (precision + recall)


def exact_match(gen: str, ref: str, task: str) -> float:
    if task == "count":
        gen_num = first_number(gen) 
        if gen_num is not None:
            return gen_num == first_number(ref)
    return float(normalize(gen) == normalize(ref))

def first_number(text: str) -> int | None:
    first_num = re.search(r"\d+", text)
    if first_num:
        return int(first_num.group())
    for word in re.findall(r"[a-z]", text.lower()):
        if word in NUMBER_WORDS:
            return NUMBER_WORDS[word]
    return None

def task_type(prompt: str) -> str:
    p = prompt.strip().lower()
    if p.startswith("describe the image"):
        return "caption"
    if p.startswith("how many"):
        return "count"
    return "qa"

def score_file(path: Path) -> dict[str, dict[str, float]]:
    per_task = defaultdict(lambda: {"n": 0, "exact": 0.0, "f1": 0.0})
    for l in path.read_text().splitlines():
        row = json.loads(l)
        task = task_type(row["prompt"])
        s = per_task[task]
        s["n"] += 1
        s["exact"] += exact_match(row["generated"], row["reference"], task)
        s["f1"] += f1(row["generated"], row["reference"])

    return {t: {"n": s["n"], "exact": s["exact"] / s["n"], "f1": s["f1"] / s["n"]} for t, s in per_task.items()}

    

def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("use the format: uv run pipeline/metrics/metrics.py <log_*_test.jsonl>")
    path = Path(sys.argv[1])
    for task, s in sorted(score_file(path).items()):
        print(f"  {task:8} n={s['n']:3}  exact={s['exact']:6.1%}  f1={s['f1']:.3f}")

if __name__ == "__main__":
    main()
