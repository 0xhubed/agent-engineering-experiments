"""Inputs of the J++ fit and of the smoke run (plan task 1): pinned fit prompts, readout items, smoke questions."""
import hashlib
import json
import re
from pathlib import Path

import pytest

from error_probes.answers import normalize
from error_probes.data import load_popqa, load_triviaqa, read_frozen
from error_probes.swaps import read_swaps, swap_questions, validate

ROOT = Path(__file__).resolve().parent.parent


def smoke():
    return read_frozen(ROOT / "data/smoke/questions.jsonl")


def test_fit_prompts_match_manifest():
    raw = (ROOT / "data/frozen/fit_prompts.json").read_bytes()
    m = json.loads((ROOT / "data/frozen/fit_prompts_manifest.json").read_text())
    prompts = json.loads(raw)
    assert len(prompts) == m["count"] == 1000 and all(len(p.strip()) >= m["min_chars"] == 600 for p in prompts)
    assert m["sha256"] == hashlib.sha256(raw).hexdigest() and m["sha256"].startswith("8dc1795b2656e4a2")
    assert (m["dataset"], m["config"], m["split"]) == ("Salesforce/wikitext", "wikitext-103-raw-v1", "train")
    assert re.fullmatch(r"[0-9a-f]{40}", m["revision"])


def test_readout_items_count():
    n = {s: len(json.loads((ROOT / f"data/jlens/evaluations/lens-eval-{s}.json").read_text())["items"])
         for s in ("association", "multihop", "multilingual", "poetry", "typo", "order-ops")}
    assert n == {"association": 102, "multihop": 93, "multilingual": 107, "poetry": 98, "typo": 96, "order-ops": 55}


def test_smoke_questions_have_the_planned_shape():
    qs = smoke()
    assert sorted(q.qid for q in qs) == sorted(f"smoke:{i}" for i in range(1, 13))
    by = {k: [q for q in qs if (q.source, q.pool) == k] for k in
          (("popqa", "natural"), ("triviaqa", "natural"), ("triviaqa", "number"))}
    assert [len(v) for v in by.values()] == [4, 4, 4]
    assert len({q.answer_type for q in by["popqa", "natural"]}) == 1  # they supply each other's swap values
    assert {q.split for q in qs} == {"dev", "heldout"}
    swaps = read_swaps(ROOT / "data/smoke/swaps.jsonl")
    need = swap_questions(qs)
    assert {q.qid for q in need} == set(swaps) and not [e for q in need for e in validate(swaps[q.qid], q)]


def test_smoke_questions_are_in_neither_dataset():
    ours = {normalize(q.question) for q in smoke()}
    frozen = read_frozen(ROOT / "data/frozen/questions.jsonl")
    assert not ours & {normalize(q.question) for q in frozen} and not {q.qid for q in smoke()} & {q.qid for q in frozen}
    raw = ROOT / "data/raw"
    if not (raw / "PopQA/test.tsv").exists():
        pytest.skip("raw datasets not downloaded; checked against the frozen set only")
    whole = load_popqa(raw / "PopQA/test.tsv") + load_triviaqa(sorted((raw / "trivia_qa/rc.nocontext").glob("*.parquet")), "all")
    assert not ours & {normalize(q.question) for q in whole}


def test_smoke_answers_give_pairs_of_every_type():
    """With the answers the model should give, every edit type can be built."""
    from error_probes.answers import AnswerRecord, initial_label
    from error_probes.edits import build_all

    qs = smoke()
    says = {"smoke:1": "The Eiffel Tower is located in France.", "smoke:2": "The Colosseum is located in Italy.",
            "smoke:3": "The Brandenburg Gate is in Germany.", "smoke:4": "The Acropolis is in Greece."}
    ans = [AnswerRecord(q.qid, "", says.get(q.qid, f"The answer is {q.canonical}."), 0, "m", "r", "d", "f") for q in qs]
    labels = {a.qid: l for a, q in zip(ans, qs) if (l := initial_label(a.answer_text, q)) is not None}
    assert "smoke:4" not in labels  # its accepted answers are wrong on purpose
    _, counts = build_all(qs, ans, labels, read_swaps(ROOT / "data/smoke/swaps.jsonl"), {"pairs_per_type": 334, "seed": 1})
    assert counts["built"]["entity_swap"] >= 4 and counts["built"]["number_change"] >= 3 and counts["built"]["negation"] >= 6
