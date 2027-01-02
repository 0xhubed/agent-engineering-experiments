"""Sampling-disagreement and LLM-judge baselines (R36, R37): reported beside the probe, never the verdict's reference.

Both run after capture and score the items capture kept (items.jsonl). Each adds
scores_<method>.jsonl to the capture directory: one row per item, layer null, window "answer",
higher = more likely an error.
"""
from __future__ import annotations

import hashlib
import json
import math
import string
from pathlib import Path

from .answers import answer_span, match_gold, normalize


def read_items(capture_dir) -> list[dict]:
    # split on "\n" only: str.splitlines() also breaks on U+0085/U+2028/U+2029 inside strings
    text = (Path(capture_dir) / "items.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.split("\n") if line.strip()]


def check_inputs(capture_dir, **paths) -> None:
    """Refuse inputs that are not the files capture read (SHA-256 in its stamp.json): item ids would still
    match, and the scores would belong to other texts."""
    stamp = json.loads((Path(capture_dir) / "stamp.json").read_text(encoding="utf-8"))["inputs"]
    for name, path in paths.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != stamp[name]["sha256"]:
            raise SystemExit(f"{path} is not the {name} file that capture read (see {capture_dir}/stamp.json)")


def write_scores(path, method: str, scores: dict[str, float]) -> None:
    Path(path).write_text("".join(
        json.dumps({"item_id": i, "layer": None, "method": method, "score": s, "window": "answer"}, sort_keys=True) + "\n"
        for i, s in scores.items()), encoding="utf-8")


def answers_by_item(items, answers, pairs) -> dict[str, str]:
    """item_id -> the answer text of that item: the model's own answer, or one side of its planted pair."""
    own = {a.qid: a.answer_text for a in answers}
    planted = {p.pair_id: {"planted_error": p.error_answer, "planted_neutral": p.neutral_answer} for p in pairs}
    return {it["item_id"]: own[it["qid"]] if it["kind"] == "natural" else planted[it["pair_id"]][it["kind"]]
            for it in items}


# ---------------------------------------------------------------- sampling disagreement

def sample_seed(seed: int, qid: str) -> int:
    """One torch seed per question, so the samples do not depend on question order or on --resume."""
    return int.from_bytes(hashlib.sha256(f"{seed}:{qid}".encode()).digest()[:8], "big") >> 1


def _drop_symbols(text: str) -> str:
    """Without the symbols that `normalize` keeps (£, °, dashes, ...): a span loses them at its ends, so the text it
    is looked up in must lose them too."""
    return "".join(c for c in text if c.isalnum() or c.isspace() or c in string.punctuation)


def agrees(question: str, answer: str, sample: str) -> bool:
    """The sample gives the same answer if both texts are equal after the section 4 normalisation, or if the
    claim of either (the section 4 answer span) occurs in the other as whole words. No gold answer is used."""
    if normalize(answer) == normalize(sample) != "":
        return True
    for claim_of, other in ((answer, sample), (sample, answer)):
        span = answer_span(question, claim_of)
        if span is not None and match_gold(_drop_symbols(other), [_drop_symbols(claim_of[slice(*span)])]) is not None:
            return True
    return False


def disagreement(question: str, answer: str, samples: list[str]) -> float:
    """Share of samples that do not agree with the model's main (greedy) answer."""
    if not samples:
        raise ValueError("no samples")
    return sum(not agrees(question, answer, s) for s in samples) / len(samples)


# ---------------------------------------------------------------- LLM judge

def judge_score(top: list[dict], correct_word: str, wrong_word: str) -> tuple[float | None, int]:
    """log P(wrong word) - log P(correct word) from the first reply token's top log-probabilities
    ([{token, logprob}, ...]). A token counts for a word if it is that word, capitalised or lowercase,
    with or without spaces around it. A word outside the list gets the smallest listed log-probability,
    an upper bound for it. -> (score, words outside the list); (None, 2) when both are."""
    if not top:
        raise ValueError("the server returned no log-probabilities")
    floor, logp, absent = min(t["logprob"] for t in top), [], 0
    for word in (wrong_word, correct_word):
        ps = [t["logprob"] for t in top if t["token"].strip() in {word.capitalize(), word.lower()}]
        absent += not ps
        logp.append(math.log(sum(math.exp(p) for p in ps)) if any(math.exp(p) > 0 for p in ps) else floor)
    return (None if absent == 2 else logp[0] - logp[1]), absent
