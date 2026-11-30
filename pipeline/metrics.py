"""
exact accuracy anf f1 metric

uv run pipyline/metrics <log dir>

"""

import json
import re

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

def normalize() -> float:
    pass

def f1() -> float:
    pass

def exact_match() -> float:
    pass

def first_number() -> int | None:
    pass

def task_type() -> str:
    pass

def score_file() -> dict[str, dict[str, float]]:
    pass