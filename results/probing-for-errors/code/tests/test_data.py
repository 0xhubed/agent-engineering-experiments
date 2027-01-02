import json
from collections import Counter

import pytest

from error_probes.data import Question, build_frozen, eligible, read_frozen, write_frozen

CFG = {"seed": 7, "natural_per_source": 20, "dev_fraction": 0.6, "topup_size": 10}


def q(qid, text, canon="x", typ="WikipediaEntity", source="triviaqa"):
    return Question(qid, source, text, canon, (canon,), typ, "", "")


def tables():
    popqa = [q(f"popqa:{i}", f"pq {i}", "ans", "occupation", "popqa") for i in range(60)]
    val = [q(f"tqa:v{i}", f"vq {i}", "ans", "Numerical" if i % 3 == 0 else "FreeForm") for i in range(90)]
    train = [q(f"tqa:t{i}", f"tq {i}", "7", "Numerical" if i % 2 == 0 else "FreeForm") for i in range(60)]
    return popqa, val, train


def test_eligible_rejects_long_and_empty():
    assert eligible(q("a", "t", "one two three four five six seven eight"))
    assert not eligible(q("a", "t", "one two three four five six seven eight nine"))
    assert not eligible(q("a", "t", ""))
    assert not eligible(q("a", "t", "   "))


def test_duplicates_dropped_first_kept():
    popqa, val, train = tables()
    val[5] = q("tqa:first", "dup text", "ans", "FreeForm")
    val[6] = q("tqa:second", "dup text", "ans", "FreeForm")
    out = build_frozen(popqa, val, train, CFG)
    ids = {x.qid for x in out}
    assert "tqa:second" not in ids
    # first kept in original order: it is either selected or not, never replaced by the duplicate
    assert len({x.question for x in out}) == len(out)


def test_natural_pool_size_and_disjoint_from_number_pool():
    popqa, val, train = tables()
    out = build_frozen(popqa, val, train, CFG)
    by = Counter((x.source, x.pool) for x in out)
    assert by[("popqa", "natural")] == 20
    assert by[("triviaqa", "natural")] == 20
    nat = {x.qid for x in out if x.pool == "natural"}
    num = [x for x in out if x.pool == "number"]
    assert num and all(x.qid not in nat for x in num)
    assert all(x.answer_type == "Numerical" and x.qid.startswith("tqa:v") for x in num)
    expected = {x.qid for x in val if x.answer_type == "Numerical"} - nat
    assert {x.qid for x in num} == expected
    top = [x for x in out if x.pool == "number_topup"]
    assert len(top) == 10 and all(x.answer_type == "Numerical" and x.qid.startswith("tqa:t") for x in top)


def test_split_fraction_per_group():
    popqa, val, train = tables()
    out = build_frozen(popqa, val, train, CFG)
    groups = Counter((x.source, x.pool) for x in out)
    dev = Counter((x.source, x.pool) for x in out if x.split == "dev")
    for g, n in groups.items():
        assert dev[g] == round(0.6 * n)
    assert all(x.split in ("dev", "heldout") for x in out)


def test_freeze_is_deterministic(tmp_path):
    popqa, val, train = tables()
    cfg = {**CFG, "sources": {"x": 1}, "licences": {"popqa": "MIT"}}
    m = []
    for d in ("a", "b"):
        out = build_frozen(popqa, val, train, cfg)
        m.append(write_frozen(out, tmp_path / d, cfg))
    assert (tmp_path / "a/questions.jsonl").read_bytes() == (tmp_path / "b/questions.jsonl").read_bytes()
    assert m[0] == m[1]
    assert (tmp_path / "a/manifest.json").read_bytes() == (tmp_path / "b/manifest.json").read_bytes()
    assert read_frozen(tmp_path / "a/questions.jsonl") == sorted(build_frozen(popqa, val, train, cfg), key=lambda x: x.qid)
    lines = (tmp_path / "a/questions.jsonl").read_text().splitlines()
    assert list(json.loads(lines[0]).keys()) == ["qid", "source", "question", "canonical", "aliases", "answer_type", "pool", "split"]
    assert [json.loads(l)["qid"] for l in lines] == sorted(json.loads(l)["qid"] for l in lines)


def test_public_index_has_no_text_and_catches_changes():
    """R39: the committed index matches the frozen set, holds ids and hashes only, and notices any difference."""
    import json
    from dataclasses import replace
    from pathlib import Path

    from error_probes.data import frozen_index, index_mismatches, read_frozen

    root = Path(__file__).resolve().parent.parent
    if not (root / "data/frozen/questions.jsonl").exists():
        pytest.skip("public snapshot: run scripts/04_public_data.py rebuild first")
    qs = read_frozen(root / "data/frozen/questions.jsonl")
    index = [json.loads(line) for line in (root / "data/public/questions_index.jsonl").read_text().splitlines()]
    assert index == frozen_index(qs) and len(index) == 3824
    assert all(set(r) == {"qid", "source", "pool", "split", "sha256"} for r in index)
    assert index_mismatches(qs, index) == []
    assert index_mismatches([replace(qs[0], question=qs[0].question + " ")] + qs[1:], index) == [qs[0].qid]
    assert index_mismatches(qs[1:], index) == [qs[0].qid]
    assert index_mismatches(qs, index[:-1]) == [qs[-1].qid]
