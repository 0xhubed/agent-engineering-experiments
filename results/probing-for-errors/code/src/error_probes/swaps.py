"""TriviaQA swap and distractor values: record type, validation, reading (task 4)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from error_probes.answers import match_gold, normalize
from error_probes.data import Question

MAX_VALUE_WORDS = 8


@dataclass(frozen=True)
class SwapValues:
    qid: str
    swap: str
    distractor: str


def swap_questions(questions) -> list[Question]:
    """The questions that need swap/distractor values: TriviaQA natural pool, not numerical."""
    return sorted(
        (q for q in questions if q.source == "triviaqa" and q.pool == "natural" and q.answer_type != "Numerical"),
        key=lambda q: q.qid,
    )


def _contains_run(words: list[str], run: list[str]) -> bool:
    n = len(run)
    return n > 0 and any(words[i:i + n] == run for i in range(len(words) - n + 1))


def _check_value(name: str, value: str, q: Question) -> list[str]:
    if not value.strip():
        return [f"{name}_empty"]
    errs = []
    if len(value.split()) > MAX_VALUE_WORDS:
        errs.append(f"{name}_too_long")
    words = normalize(value).split()
    if not words:
        return errs + [f"{name}_empty"]
    in_alias = any(
        words == aw or _contains_run(aw, words)
        for aw in (normalize(a).split() for a in q.aliases)
    )
    if match_gold(value, q.aliases) is not None or in_alias:
        errs.append(f"{name}_is_gold_alias")
    if _contains_run(normalize(q.question).split(), words):
        errs.append(f"{name}_in_question")
    return errs


def validate(sv: SwapValues, q: Question) -> list[str]:
    """Reason strings for every rule the pair breaks; empty means valid."""
    errs = _check_value("swap", sv.swap, q) + _check_value("distractor", sv.distractor, q)
    a, b = normalize(sv.swap), normalize(sv.distractor)
    if a and a == b:
        errs.append("swap_equals_distractor")
    return errs


def read_swaps(path) -> dict[str, SwapValues]:
    out: dict[str, SwapValues] = {}
    for line in Path(path).read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        d = json.loads(line)
        sv = SwapValues(str(d["qid"]), str(d["swap"]), str(d["distractor"]))
        if sv.qid in out:
            raise ValueError(f"duplicate qid in swaps: {sv.qid}")
        out[sv.qid] = sv
    return out
