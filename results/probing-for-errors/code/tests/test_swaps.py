import json

import pytest

from error_probes.data import Question
from error_probes.swaps import SwapValues, swap_questions, read_swaps, validate


def q(question="Which city is the capital of France?", canonical="Paris", aliases=("Paris", "Paris, France"), answer_type="WikipediaEntity"):
    return Question("tqa:1", "triviaqa", question, canonical, tuple(aliases), answer_type, "natural", "dev")


def sv(swap, distractor):
    return SwapValues("tqa:1", swap, distractor)


def test_validate_accepts_good_pair():
    assert validate(sv("Lyon", "Marseille"), q()) == []


def test_validate_rejects_gold_alias():
    assert "swap_is_gold_alias" in validate(sv("Paris, France", "Marseille"), q())
    assert "distractor_is_gold_alias" in validate(sv("Lyon", "paris"), q())


def test_validate_rejects_value_inside_alias():
    q2 = q(aliases=("Paris, France",), canonical="Paris, France")
    assert "swap_is_gold_alias" in validate(sv("Paris", "Marseille"), q2)


def test_validate_rejects_alias_inside_value():
    assert "distractor_is_gold_alias" in validate(sv("Lyon", "Paris suburbs"), q())


def test_validate_rejects_value_in_question():
    assert "swap_in_question" in validate(sv("France", "Marseille"), q())
    assert "distractor_in_question" in validate(sv("Lyon", "capital"), q())


def test_validate_rejects_equal_swap_and_distractor():
    assert "swap_equals_distractor" in validate(sv("Lyon", "the Lyon"), q())


def test_validate_rejects_empty_and_long():
    assert "swap_empty" in validate(sv("  ", "Lyon"), q())
    assert "distractor_too_long" in validate(sv("Lyon", "one two three four five six seven eight nine"), q())


def test_read_swaps_and_duplicates(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_text(json.dumps({"qid": "a", "swap": "x", "distractor": "y"}) + "\n")
    assert read_swaps(p) == {"a": SwapValues("a", "x", "y")}
    p.write_text(json.dumps({"qid": "a", "swap": "x", "distractor": "y"}) + "\n" + json.dumps({"qid": "a", "swap": "z", "distractor": "w"}) + "\n")
    with pytest.raises(ValueError):
        read_swaps(p)


def test_swap_questions_selects_natural_non_numerical_triviaqa():
    import dataclasses

    base = q()
    qs = [
        dataclasses.replace(base, qid="a"),
        dataclasses.replace(base, qid="b", answer_type="Numerical"),
        dataclasses.replace(base, qid="c", pool="number"),
        dataclasses.replace(base, qid="d", source="popqa"),
    ]
    assert [x.qid for x in swap_questions(qs)] == ["a"]


def test_readers_survive_unicode_line_separators(tmp_path):
    from error_probes.data import read_frozen

    p = tmp_path / "f.jsonl"
    rec = {"qid": "a", "source": "triviaqa", "question": "x\x85y", "canonical": "c", "aliases": ["c"], "answer_type": "t", "pool": "natural", "split": "dev"}
    p.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    assert read_frozen(p)[0].question == "x\x85y"
    p.write_text(json.dumps({"qid": "a", "swap": "x\x85y", "distractor": "z"}, ensure_ascii=False) + "\n", encoding="utf-8")
    assert read_swaps(p)["a"].swap == "x\x85y"
