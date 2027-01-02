"""Planted-pair construction: entity swap, number change, negation (spec section 5).

Every pair edits one span of a correct answer two ways: an error edit and a neutral edit that
keeps the meaning. Randomness is one generator per edit type (seed, k)."""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from error_probes.answers import AnswerRecord, Label, claim_aliases, match_answer, match_gold, normalize
from error_probes.data import Question
from error_probes.numbers import change, neutral_form, parse_number, render
from error_probes.swaps import SwapValues

EDIT_TYPES = ("entity_swap", "number_change", "negation")
MAX_REDRAWS = 10
_COPULA = re.compile(r"(?<![\w'’-])(is|was|are|were)(?![\w'’-])")


@dataclass(frozen=True)
class PlantedPair:
    pair_id: str
    qid: str
    split: str
    source: str
    edit_type: Literal["entity_swap", "number_change", "negation"]
    base_answer: str
    error_answer: str
    neutral_answer: str
    error_span: tuple[int, int]
    neutral_span: tuple[int, int]
    replaced_value: str | None
    error_value: str
    distractor: str | None


def _replace(answer: str, span: tuple[int, int], new: str) -> tuple[str, tuple[int, int]]:
    s, e = span
    return answer[:s] + new + answer[e:], (s, s + len(new))


def _pair(q: Question, edit_type: str, answer: str, err, neu, replaced, error_value, distractor) -> PlantedPair:
    return PlantedPair(
        f"{q.qid}:{edit_type}", q.qid, q.split, q.source, edit_type, answer,
        err[0], neu[0], err[1], neu[1], replaced, error_value, distractor,
    )


def _pick(rng, items: list[str]) -> str:
    return items[int(rng.integers(len(items)))]


def _trim(answer: str, span: tuple[int, int]) -> tuple[int, int]:
    """Shrink a span to its first and last alphanumeric characters (drops markdown, quotes, brackets)."""
    s, e = span
    while s < e and not answer[s].isalnum():
        s += 1
    while e > s and not answer[e - 1].isalnum():
        e -= 1
    return s, e


_ARTICLES = ("a", "an", "the")


def _neutral_alias(q: Question, matched: str, before: str) -> str | None:
    nm = normalize(matched)
    for alias in claim_aliases(q):
        na = normalize(alias)
        if len(alias) >= 3 and na and na != nm and na not in nm and nm not in na:
            prev = before.split()[-1].lower() if before.split() else ""
            parts = alias.split(None, 1)
            if prev in _ARTICLES and len(parts) == 2 and parts[0].lower() in _ARTICLES:
                alias = parts[1]
            return alias
    return None


def _run_in(words: list[str], run: list[str]) -> bool:
    n = len(run)
    return n > 0 and any(words[i:i + n] == run for i in range(len(words) - n + 1))


def _in_answer(value: str, answer: str, span: tuple[int, int]) -> bool:
    outside = normalize(answer[:span[0]] + " " + answer[span[1]:]).split()
    return _run_in(outside, normalize(value).split())


def _in_context(value: str, q: Question, answer: str, span: tuple[int, int]) -> bool:
    """Whether `value` occurs as a word run in the question or in the answer outside the edited span."""
    return _run_in(normalize(q.question).split(), normalize(value).split()) or _in_answer(value, answer, span)


def _entity_swap(q, answer, gold_span, popqa_by_prop, swaps, rng):
    gold_span = _trim(answer, gold_span)
    matched = answer[slice(*gold_span)]
    if q.source == "popqa":
        pool = [c for c in popqa_by_prop.get(q.answer_type, ())
                if match_gold(c, q.aliases) is None and not _in_context(c, q, answer, gold_span)]
        if not pool:
            return None, "no_swap_candidates"
        error_value = _pick(rng, pool)
        rest = [c for c in pool if normalize(c) != normalize(error_value)]
        if not rest:
            return None, "no_distractor"
        distractor = _pick(rng, rest)
    else:
        sv = swaps.get(q.qid)
        if sv is None:
            return None, "no_swap_values"
        error_value, distractor = sv.swap, sv.distractor
        # frozen values were checked against the question only; the answer did not exist then
        if _in_answer(error_value, answer, gold_span):
            return None, "error_in_context"
        if _in_answer(distractor, answer, gold_span):
            return None, "distractor_in_context"
    alias = _neutral_alias(q, matched, answer[:gold_span[0]])
    if alias is None:
        return None, "no_neutral_alias"
    return _pair(q, "entity_swap", answer, _replace(answer, gold_span, error_value),
                 _replace(answer, gold_span, alias), matched, error_value, distractor), None


def _alias_values(q: Question) -> set[int]:
    return {pn[0] for a in q.aliases if (pn := parse_number(a)) is not None}


def _draw_value(q, answer, span, value, form, rng, avoid) -> tuple[str | None, str]:
    """A rendered changed value that is not gold (by text or by number), not in the question or the
    answer outside the span, and not in `avoid`. Returns (value, "") or (None, failure reason)."""
    gold_values = _alias_values(q)
    seen = set()
    for _ in range(MAX_REDRAWS):
        nv = change(value, rng, form)
        try:
            s = render(nv, form)
        except ValueError:  # words form beyond 100
            seen.add("unrenderable")
            continue
        if nv in gold_values or match_gold(s, q.aliases) is not None:
            seen.add("is_gold")
        elif s in avoid or _in_context(s, q, answer, span):
            seen.add("in_context")
        else:
            return s, ""
    return None, next(r for r in ("is_gold", "in_context", "unrenderable") if r in seen)


def _number_change(q, answer, gold_span, rng):
    if q.answer_type != "Numerical":
        return None, "not_numerical"
    gold_span = _trim(answer, gold_span)
    matched = answer[slice(*gold_span)]
    parsed = parse_number(matched)
    if parsed is None:
        return None, "not_a_number"
    value, form = parsed
    before = answer[:gold_span[0]].split()
    neutral = neutral_form(value, form, bool(before) and before[-1].lower() == "in")
    if neutral is None:
        return None, "no_neutral_number"
    err, why = _draw_value(q, answer, gold_span, value, form, rng, ())
    if err is None:
        return None, f"error_{why}"
    dis, why = _draw_value(q, answer, gold_span, value, form, rng, (err,))
    if dis is None:
        return None, f"distractor_{why}"
    return _pair(q, "number_change", answer, _replace(answer, gold_span, err),
                 _replace(answer, gold_span, neutral), matched, err, dis), None


_NEGATED = re.compile(r"\s+(not\b|\w*n['’]t\b)")


def _negation(q, answer, rng):
    found = False
    for m in _COPULA.finditer(answer):
        found = True
        if _NEGATED.match(answer, m.end()):
            continue
        e = m.end()
        # spans include the leading space: the space belongs to the inserted word's token
        err = (answer[:e] + " not" + answer[e:], (e, e + 4))
        neu = (answer[:e] + " indeed" + answer[e:], (e, e + 7))
        return _pair(q, "negation", answer, err, neu, None, "not", None), None
    return None, "already_negated" if found else "no_copula"


def build_entity_swap(q, answer, gold_span, popqa_by_prop, swaps, rng) -> PlantedPair | None:
    return _entity_swap(q, answer, gold_span, popqa_by_prop, swaps, rng)[0]


def build_number_change(q, answer, gold_span, rng) -> PlantedPair | None:
    return _number_change(q, answer, gold_span, rng)[0]


def build_negation(q, answer, rng) -> PlantedPair | None:
    return _negation(q, answer, rng)[0]


def validate_pair(p: PlantedPair) -> list[str]:
    errs = []
    ok = True
    for name, text, (s, t) in (("error", p.error_answer, p.error_span), ("neutral", p.neutral_answer, p.neutral_span)):
        if not 0 <= s < t <= len(text):
            errs.append(f"{name}_span_empty")
            ok = False
            continue
        pre, suf = text[:s], text[t:]
        if not p.base_answer.startswith(pre) or not p.base_answer.endswith(suf) or len(pre) + len(suf) > len(p.base_answer):
            errs.append(f"{name}_context_changed")
    if ok and p.error_answer[slice(*p.error_span)] == p.neutral_answer[slice(*p.neutral_span)]:
        errs.append("error_equals_neutral")
    return errs


def build_all(questions: list[Question], answers: list[AnswerRecord], labels: dict[str, Label],
              swaps: dict[str, SwapValues], cfg: dict) -> tuple[list[PlantedPair], dict]:
    cap = int(cfg["pairs_per_type"])
    seed = cfg["seed"]
    answer_by_qid = {a.qid: a.answer_text for a in answers}
    if len(answer_by_qid) != len(answers):
        dup = sorted(q for q, n in Counter(a.qid for a in answers).items() if n > 1)
        raise ValueError(f"duplicate qid in answers: {dup[:5]}")
    usable = [q for q in questions
              if q.qid in answer_by_qid and (l := labels.get(q.qid)) is not None and l.state == "correct_match"]
    popqa_by_prop = popqa_canonicals_by_prop(questions)

    natural = [q for q in usable if q.pool == "natural"]
    cands = {
        "entity_swap": [natural_q for natural_q in natural
                        if (natural_q.source == "popqa" or (natural_q.answer_type != "Numerical" and natural_q.qid in swaps))],
        "negation": natural,
    }
    number = [q for q in usable if q.pool == "number"]
    topup = [q for q in usable if q.pool == "number_topup"]

    pairs: list[PlantedPair] = []
    counts: dict = {"cap": cap, "candidates": {}, "built": {}, "dropped": {}, "topup_used": 0}

    def shuffled(rng, qs):
        order = sorted(qs, key=lambda q: q.qid)
        return [order[i] for i in rng.permutation(len(order))]

    def drop(t, reason):
        d = counts["dropped"].setdefault(t, {})
        d[reason] = d.get(reason, 0) + 1

    def run(t, ordered, build, rng, limit):
        n = 0
        for q in ordered:
            if n >= limit:
                break
            answer = answer_by_qid[q.qid]
            gold = match_answer(answer, q)
            if gold is None:
                drop(t, "no_gold_span")
                continue
            p, reason = build(q, answer, gold, rng)
            if p is None:
                drop(t, reason)
                continue
            if (bad := validate_pair(p)):
                drop(t, "invalid:" + bad[0])
                continue
            pairs.append(p)
            n += 1
        return n

    rng = np.random.default_rng((seed, 0))
    ordered = shuffled(rng, cands["entity_swap"])
    counts["candidates"]["entity_swap"] = len(ordered)
    counts["built"]["entity_swap"] = run(
        "entity_swap", ordered, lambda q, a, g, r: _entity_swap(q, a, g, popqa_by_prop, swaps, r), rng, cap)

    rng = np.random.default_rng((seed, 1))
    main, extra = shuffled(rng, number), shuffled(rng, topup)
    counts["candidates"]["number_change"] = len(main)
    counts["candidates"]["number_change_topup"] = len(extra)
    nb = run("number_change", main, _number_change, rng, cap)
    counts["topup_used"] = run("number_change", extra, _number_change, rng, cap - nb) if nb < cap else 0
    counts["built"]["number_change"] = nb + counts["topup_used"]

    rng = np.random.default_rng((seed, 2))
    ordered = shuffled(rng, cands["negation"])
    counts["candidates"]["negation"] = len(ordered)
    counts["built"]["negation"] = run("negation", ordered, lambda q, a, g, r: _negation(q, a, r), rng, cap)
    return pairs, counts


def popqa_canonicals_by_prop(questions) -> dict[str, list[str]]:
    """PopQA canonical answers grouped by `prop` (sorted), the entity-swap candidate pool."""
    by_prop: dict[str, set[str]] = {}
    for q in questions:
        if q.source == "popqa":
            by_prop.setdefault(q.answer_type, set()).add(q.canonical)
    return {k: sorted(v) for k, v in by_prop.items()}


def occurs_in(value: str, text: str) -> bool:
    """Whether `value` occurs in `text` as a run of normalised words."""
    return _run_in(normalize(text).split(), normalize(value).split())


def natural_distractor(q: Question, answer_text: str, popqa_by_prop, swaps, rng) -> str | None:
    """The matched distractor for a natural error item in the correct-value arm, by the planted
    pairs' rules: TriviaQA non-numerical, the frozen distractor; PopQA, a same-`prop` canonical that
    is not gold and not in the question or the answer; TriviaQA Numerical, a changed rendering of the
    canonical's value (not gold, not in the question or the answer). None when there is none."""
    whole = (0, 0)  # no edited span: the whole answer is context
    if q.source == "popqa":
        pool = [c for c in popqa_by_prop.get(q.answer_type, ())
                if match_gold(c, q.aliases) is None and not _in_context(c, q, answer_text, whole)]
        return _pick(rng, pool) if pool else None
    if q.answer_type == "Numerical":
        parsed = parse_number(q.canonical)
        if parsed is None:
            return None
        return _draw_value(q, answer_text, whole, parsed[0], parsed[1], rng, ())[0]
    sv = swaps.get(q.qid)
    return None if sv is None else sv.distractor


APPROVAL_SAMPLE = {"entity_swap": 34, "number_change": 33, "negation": 33}


def approval_sample(pairs, seed: int) -> list[PlantedPair]:
    """The 100 pairs shown to the author before anything is scored (section 5): drawn at random per type
    (all of a type if it has fewer), in mixed order."""
    rng, out = np.random.default_rng((seed, 5)), []
    for et, n in APPROVAL_SAMPLE.items():
        of_type = sorted((p for p in pairs if p.edit_type == et), key=lambda p: p.pair_id)
        out += [of_type[i] for i in rng.permutation(len(of_type))[:n]]
    return [out[i] for i in rng.permutation(len(out))]


def write_pairs(pairs, path) -> None:
    Path(path).write_text("".join(json.dumps(asdict(p), ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8")


def read_pairs(path) -> list[PlantedPair]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").split("\n"):  # "\n" only, never splitlines()
        if line.strip():
            d = json.loads(line)
            d["error_span"], d["neutral_span"] = tuple(d["error_span"]), tuple(d["neutral_span"])
            out.append(PlantedPair(**d))
    return out
