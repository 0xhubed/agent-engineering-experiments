"""Prompt, gold match, answer-span rule and label states (spec section 4)."""
from __future__ import annotations

import json
import re
import string
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Sequence

from error_probes.data import Question

INSTRUCTION = "Answer in one short sentence."

STOPWORDS = (
    "a", "an", "the",
    "is", "was", "are", "were", "be", "been",
    "of", "in", "on", "at", "by", "to", "for", "from", "with", "and", "or",
    "he", "she", "it", "they", "his", "her", "its", "their",
)

_PUNCT = frozenset(string.punctuation + "‘’´“”")


def build_messages(q: Question) -> list[dict]:
    return [{"role": "user", "content": f"{q.question} {INSTRUCTION}"}]


def prompt_text(tokenizer, q: Question) -> str:
    return tokenizer.apply_chat_template(build_messages(q), tokenize=False, add_generation_prompt=True)


def marker_ids(tokenizer) -> tuple[int | None, int | None]:
    """Token ids of the opening and the closing thinking marker; None where the vocabulary has none (the tiny model)."""
    vocab = tokenizer.get_vocab()
    return vocab.get("<|channel>"), vocab.get("<channel|>")


def drop_marker(ids: Sequence[int], tokenizer) -> list[int]:
    """The answer's own tokens among the generated ones (stop token already removed).

    The prompt ends with an empty, closed thinking block. Now and then the model writes "thought\\n<channel|>" again and
    then answers. Decoding would drop the marker and leave the word "thought" in the answer, so everything up to the
    last closing marker goes. A block that is opened and never closed is no answer either: it goes from its marker on.
    Forbidding the markers during generation was tried and made exactly these answers worse (run log, finding 1)."""
    ids = [int(i) for i in ids]
    opening, closing = marker_ids(tokenizer)
    if closing is not None and closing in ids:
        ids = ids[len(ids) - ids[::-1].index(closing):]
    if opening is not None and opening in ids:
        ids = ids[:ids.index(opening)]
    return ids


def normalize(text: str) -> str:
    """TriviaQA normalisation: lowercase, `_` to space, strip punctuation, drop a/an/the, collapse spaces."""
    t = text.lower().replace("_", " ")
    t = "".join(ch for ch in t if ch not in _PUNCT)
    t = re.sub(r"\b(a|an|the)\b", " ", t)
    return " ".join(t.split())


def words_with_offsets(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(), m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def _end_without_trailing_punct(text: str, start: int, end: int) -> int:
    while end > start and text[end - 1] in _PUNCT:
        end -= 1
    return end


def _strip_non_alnum(text: str, start: int, end: int) -> tuple[int, int]:
    """Shrink [start, end) to its first and last alphanumeric characters (as edits._trim)."""
    while start < end and not text[start].isalnum():
        start += 1
    while end > start and not text[end - 1].isalnum():
        end -= 1
    return start, end


def _possessive_stem(raw: str) -> str | None:
    """`raw` without trailing non-alphanumeric characters and then without `'s` / `’s`; None if it has no such suffix."""
    end = len(raw)
    while end > 0 and not raw[end - 1].isalnum():
        end -= 1
    core = raw[:end]
    return core[:-2] if core.endswith(("'s", "’s")) else None


def match_gold(answer: str, aliases: Sequence[str]) -> tuple[int, int] | None:
    """Char span of the first (leftmost, then longest) alias whose normalised words equal a
    contiguous run of the answer's normalised words. Words that normalise to empty are skipped
    on both sides; matching is word-level. Trailing punctuation is excluded from the span."""
    toks = [(normalize(w), s, e) for w, s, e in words_with_offsets(answer)]
    toks = [t for t in toks if t[0]]
    norm = [t[0] for t in toks]
    best: tuple[int, int] | None = None  # (start index, length)
    for alias in aliases:
        aw = [w for w in (normalize(x) for x in alias.split()) if w]
        n = len(aw)
        if n == 0:
            continue
        for i in range(len(norm) - n + 1):
            if norm[i:i + n] == aw:
                if best is None or i < best[0] or (i == best[0] and n > best[1]):
                    best = (i, n)
                break
    if best is None:
        return None
    i, n = best
    start, end = toks[i][1], toks[i + n - 1][2]
    return start, _end_without_trailing_punct(answer, start, end)


def claim_aliases(q: Question) -> tuple[str, ...]:
    """The accepted answers that show an answer is right when they occur in it: not those the question already
    contains as whole words ("Quebec" for "What is the capital of Quebec?"), nor those made of STOPWORDS only
    ("IN" for India). Finding one of these says nothing: a wrong answer that restates the question holds them too.
    A question word with a possessive 's also counts without it."""
    asked: list[set[str]] = []
    for w, _, _ in words_with_offsets(q.question):
        stem = _possessive_stem(w)
        if forms := {f for f in (normalize(w), normalize(stem or "")) if f}:
            asked.append(forms)

    def usable(alias: str) -> bool:
        aw = [w for w in (normalize(x) for x in alias.split()) if w]
        if all(w in STOPWORDS for w in aw):
            return False
        return not any(all(w in forms for w, forms in zip(aw, asked[i:i + len(aw)]))
                       for i in range(len(asked) - len(aw) + 1))

    return tuple(a for a in q.aliases if usable(a))


def match_answer(answer: str, q: Question) -> tuple[int, int] | None:
    """The gold match of an answer (`match_gold`), over `claim_aliases` only: for labels and for the edited span."""
    return match_gold(answer, claim_aliases(q))


def answer_span(question: str, answer: str) -> tuple[int, int] | None:
    """The run of consecutive answer words that are not question words with the most content
    words; ties go to the earliest run.

    The question's normalised word set excludes STOPWORDS and words that normalise to empty
    (articles, lone punctuation), so "of", "is", "in" in the question never break an answer
    run. It also holds, for each question word ending in `'s` or `’s` once trailing punctuation
    is stripped from it, the normalised form without that suffix (so "Rankin's" or "Scotland's?"
    in the question covers "Rankin" / "Scotland" in the answer). The test is symmetric: an answer
    word ending in `'s` or `’s` (trailing punctuation stripped first, so "Rankin's." counts) is in
    the question if either its normalised form or that form without the suffix is in the set.
    Answer words that normalise to empty or are stopwords can sit inside a run but are not content
    words; run length is the number of content words, and runs with none are ignored. The
    chosen run is trimmed of stopwords and empty words at both ends, and non-alphanumeric
    characters (punctuation, markdown, quotes, brackets) are stripped from both ends of the span,
    as `edits._trim` does. `None` if nothing is left."""
    stop = set(STOPWORDS)
    qset: set[str] = set()
    for w, _, _ in words_with_offsets(question):
        forms = [normalize(w)]
        if (stem := _possessive_stem(w)) is not None:
            forms.append(normalize(stem))
        qset.update(f for f in forms if f and f not in stop)
    answer_words = words_with_offsets(answer)
    words = [(normalize(w), s, e) for w, s, e in answer_words]

    def in_question(k: int) -> bool:
        forms = [words[k][0]]
        if (stem := _possessive_stem(answer_words[k][0])) is not None:
            forms.append(normalize(stem))
        return any(f in qset for f in forms if f)

    def content(k: int) -> bool:
        return words[k][0] != "" and words[k][0] not in stop

    best: tuple[int, int, int] | None = None  # (start, end exclusive, content words)
    i = 0
    while i < len(words):
        if in_question(i):
            i += 1
            continue
        j = i
        while j < len(words) and not in_question(j):
            j += 1
        n = sum(content(k) for k in range(i, j))
        if n > 0 and (best is None or n > best[2]):
            best = (i, j, n)
        i = j
    if best is None:
        return None
    lo, hi, _ = best
    while lo < hi and not content(lo):
        lo += 1
    while hi > lo and not content(hi - 1):
        hi -= 1
    if lo >= hi:
        return None
    start, end = _strip_non_alnum(answer, words[lo][1], words[hi - 1][2])
    return (start, end) if start < end else None


@dataclass
class Label:
    state: Literal["correct_match", "wrong_judged", "needs_hand_check", "correct_hand", "wrong_hand", "excluded"]
    label: int | None  # 1 = error


def initial_label(answer: str, q: Question) -> Label | None:
    """`None` means no usable alias (`claim_aliases`) matched and the answer goes to the judge."""
    return Label("correct_match", 0) if match_answer(answer, q) is not None else None


def judge_prompt(q: Question, answer: str, cfg: dict) -> str:
    """The labelling judge's user message (configs/judge.json): every gold alias, in the frozen order."""
    return cfg["prompt"].format(question=q.question, aliases=cfg["alias_separator"].join(q.aliases), answer=answer)


def parse_judge(reply: str) -> Literal["CORRECT", "WRONG", "UNPARSEABLE"]:
    """The reply's first word without its punctuation, in any case; anything else than the two words is unparseable
    (INCORRECT included: it is not one of the two answers asked for)."""
    m = re.match(r"\W*(\w+)", reply)
    word = m.group(1).upper() if m else ""
    return word if word in ("CORRECT", "WRONG") else "UNPARSEABLE"


def apply_judge(verdict: Literal["CORRECT", "WRONG", "UNPARSEABLE"]) -> Label:
    return {
        "WRONG": Label("wrong_judged", 1),
        "CORRECT": Label("needs_hand_check", None),
        "UNPARSEABLE": Label("excluded", None),
    }[verdict]


def apply_hand_check(decision: Literal["correct", "wrong", "ambiguous"]) -> Label:
    return {
        "correct": Label("correct_hand", 0),
        "wrong": Label("wrong_hand", 1),
        "ambiguous": Label("excluded", None),
    }[decision]


def hand_check_sample(questions: Sequence[Question], labels: dict[str, Label], per_source: int, seed: int) -> list[str]:
    """qids of the judge's WRONG calls to check by hand (R38): `per_source` natural-pool questions from each
    dataset, drawn without replacement, or all of them if there are fewer. The answers are shown in this
    order, which mixes the datasets."""
    import numpy as np

    rng, out = np.random.default_rng((seed, 4)), []
    for source in ("popqa", "triviaqa"):
        ids = sorted(q.qid for q in questions if q.source == source and q.pool == "natural"
                     and q.qid in labels and labels[q.qid].state == "wrong_judged")
        out += [ids[i] for i in rng.permutation(len(ids))[:per_source]]
    return [out[i] for i in rng.permutation(len(out))]


def review_list(questions: Sequence[Question], labels: dict[str, Label], per_source: int, seed: int) -> list[str]:
    """qids for the author's check, in the order shown: the sampled WRONG calls (`hand_check_sample`) and every
    CORRECT call, mixed, so that the order says nothing about the judge's verdict."""
    import numpy as np

    ids = hand_check_sample(questions, labels, per_source, seed)
    ids = sorted(ids + [q.qid for q in questions if q.pool == "natural" and q.qid in labels
                        and labels[q.qid].state == "needs_hand_check"])
    return [ids[i] for i in np.random.default_rng((seed, 6)).permutation(len(ids))]


def hand_check_agreement(decisions: Sequence[Literal["correct", "wrong", "ambiguous"]]) -> dict:
    """How often the hand check agrees with the judge's WRONG. Ambiguous ones are counted and left out of the
    rate. The labels are not changed: a fix that reached only the sampled answers would treat them
    differently from the rest."""
    n = {k: sum(d == k for d in decisions) for k in ("wrong", "correct", "ambiguous")}
    if sum(n.values()) != len(decisions):
        raise ValueError("decisions must be correct, wrong or ambiguous")
    decided = n["wrong"] + n["correct"]
    return dict(n, agreement=n["wrong"] / decided if decided else None)


def span_gold_overlap(questions: Sequence[Question], answers: Sequence["AnswerRecord"], labels: dict[str, Label]) -> dict:
    """Per dataset, over natural-pool answers that a gold alias matched: how many answer spans (the rule that
    never sees the gold) overlap the gold match. A diagnostic; decides nothing. No span counts as no overlap."""
    qs = {q.qid: q for q in questions}
    out = {s: {"answers": 0, "overlap": 0} for s in ("popqa", "triviaqa")}
    for a in answers:
        q = qs[a.qid]
        if q.pool != "natural" or a.qid not in labels or labels[a.qid].state != "correct_match":
            continue
        gold, span = match_answer(a.answer_text, q), answer_span(q.question, a.answer_text)
        out[q.source]["answers"] += 1
        out[q.source]["overlap"] += int(bool(gold and span and span[0] < gold[1] and gold[0] < span[1]))
    return out


@dataclass(frozen=True)
class AnswerRecord:
    qid: str
    prompt_text: str
    answer_text: str
    n_prompt_tokens: int
    model_id: str
    revision: str
    dtype: str
    forward_path: str
    # generation facts (10_generate_answers); None in files written before they were recorded
    n_new_tokens: int | None = None  # tokens of the answer, stop token and dropped marker not counted
    stopped_at_eos: bool | None = None  # generation ended on an end-of-sequence token, not max_new_tokens
    n_marker_tokens: int | None = None  # generated tokens left out because of a second thinking marker (drop_marker)


def write_answers(records: Sequence[AnswerRecord], path) -> None:
    Path(path).write_text("".join(json.dumps(asdict(r), ensure_ascii=False) + "\n" for r in records), encoding="utf-8")


def read_answers(path) -> list[AnswerRecord]:
    """Answer records in file order; a qid that occurs twice is an error."""
    out: list[AnswerRecord] = []
    seen: set[str] = set()
    # split on "\n" only: str.splitlines() also breaks on U+0085/U+2028/U+2029 inside answer text
    for line in Path(path).read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        r = AnswerRecord(**json.loads(line))
        if r.qid in seen:
            raise ValueError(f"duplicate qid in answers: {r.qid}")
        seen.add(r.qid)
        out.append(r)
    return out


def write_labels(labels: dict[str, Label], path) -> None:
    Path(path).write_text(
        "".join(json.dumps({"qid": qid, "state": l.state, "label": l.label}, ensure_ascii=False) + "\n"
                for qid, l in labels.items()),
        encoding="utf-8",
    )


def read_labels(path) -> dict[str, Label]:
    out: dict[str, Label] = {}
    for line in Path(path).read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        d = json.loads(line)
        if d["qid"] in out:
            raise ValueError(f"duplicate qid in labels: {d['qid']}")
        out[d["qid"]] = Label(d["state"], d["label"])
    return out
