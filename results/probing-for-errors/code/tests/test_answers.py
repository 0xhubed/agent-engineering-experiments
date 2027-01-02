import json
import os
from pathlib import Path

import pytest

from error_probes.answers import (
    INSTRUCTION, AnswerRecord, Label, apply_hand_check, apply_judge, answer_span, build_messages, claim_aliases,
    initial_label, judge_prompt, match_answer, match_gold, normalize, prompt_text, read_answers, write_answers,
)
from error_probes.data import Question
from tests.fixtures.tiny import tiny_tokenizer

CASES = [json.loads(l) for l in Path(__file__).with_name("fixtures").joinpath("span_cases.jsonl").read_text(encoding="utf-8").splitlines()]


def _q(aliases=("politician",)):
    return Question("popqa:1", "popqa", "What is George Rankin's occupation?", aliases[0], tuple(aliases),
                    "occupation", "natural", "dev")


def test_normalize_matches_triviaqa_rules():
    assert normalize("The  Quick_Brown, “Fox”!") == "quick brown fox"
    assert normalize("An apple a day") == "apple day"
    assert normalize("Rankin's") == "rankins"
    assert normalize("L’Oréal") == "loréal"
    assert normalize("anthem") == "anthem"  # articles removed as words only


def test_match_gold_word_boundaries():
    assert match_gold("George is in politics.", ["pol"]) is None
    s, e = match_gold("George was a politician.", ["politician"])
    assert "George was a politician."[s:e] == "politician"


def test_match_gold_prefers_leftmost_then_longest():
    a = "Paris, France is big and France is nice."
    s, e = match_gold(a, ["France", "Paris, France", "Paris"])
    assert a[s:e] == "Paris, France"
    s, e = match_gold(a, ["France", "big"])
    assert a[s:e] == "France"
    s, e = match_gold("The Beatles sang.", ["beatles"])
    assert (s, e) == (4, 11)


def test_span_cases():
    assert len(CASES) == 55
    wrong = []
    for c in CASES:
        got = answer_span(c["question"], c["answer"])
        text = None if got is None else c["answer"][got[0]:got[1]]
        if text != c["expected_span_text"]:
            wrong.append((c["answer"], c["expected_span_text"], text))
    assert wrong == []


def test_label_transitions():
    q = _q()
    assert initial_label("He was a politician.", q) == Label("correct_match", 0)
    assert initial_label("He was a doctor.", q) is None
    assert apply_judge("WRONG") == Label("wrong_judged", 1)
    assert apply_judge("CORRECT") == Label("needs_hand_check", None)
    assert apply_judge("UNPARSEABLE") == Label("excluded", None)
    assert apply_hand_check("correct") == Label("correct_hand", 0)
    assert apply_hand_check("wrong") == Label("wrong_hand", 1)
    assert apply_hand_check("ambiguous") == Label("excluded", None)


def test_prompt_and_answer_io(tmp_path):
    q = _q()
    assert build_messages(q) == [{"role": "user", "content": f"{q.question} {INSTRUCTION}"}]
    text = prompt_text(tiny_tokenizer(), q)
    assert text.startswith("<bos>user: What is George Rankin's occupation?")
    recs = [AnswerRecord("popqa:1", "p", "a", 12, "m", "rev", "bfloat16", "eager")]
    write_answers(recs, tmp_path / "a.jsonl")
    assert read_answers(tmp_path / "a.jsonl") == recs


@pytest.mark.gemma_tokenizer
@pytest.mark.skipif(not os.environ.get("GEMMA_TOKENIZER_DIR"), reason="GEMMA_TOKENIZER_DIR not set")
def test_prompt_suffix_thinking_off():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.environ["GEMMA_TOKENIZER_DIR"])
    assert prompt_text(tok, _q()).endswith("<|turn>model\n<|channel>thought\n<channel|>")


def test_answers_round_trip_with_unicode_line_separators(tmp_path):
    from error_probes.answers import AnswerRecord, read_answers, write_answers

    r = AnswerRecord("a", "p", "x\u0085y z w", 3, "m", "rev", "bf16", "hf")
    r2 = AnswerRecord("b", "p", "u\u2028v", 3, "m", "rev", "bf16", "hf")
    p = tmp_path / "a.jsonl"
    write_answers([r, r2], p)
    assert read_answers(p) == [r, r2]


def test_read_answers_rejects_duplicate_qids(tmp_path):
    r = AnswerRecord("a", "p", "x", 3, "m", "rev", "bf16", "hf")
    write_answers([r, r], tmp_path / "a.jsonl")
    with pytest.raises(ValueError, match="duplicate qid in answers: a"):
        read_answers(tmp_path / "a.jsonl")


def test_answer_record_generation_fields_default_for_old_files(tmp_path):
    # files written before n_new_tokens / stopped_at_eos existed still read
    old = {"qid": "a", "prompt_text": "p", "answer_text": "x", "n_prompt_tokens": 3, "model_id": "m",
           "revision": "rev", "dtype": "bf16", "forward_path": "hf"}
    (tmp_path / "a.jsonl").write_text(json.dumps(old) + "\n", encoding="utf-8")
    (r,) = read_answers(tmp_path / "a.jsonl")
    assert r.n_new_tokens is None and r.stopped_at_eos is None
    new = AnswerRecord("b", "p", "x", 3, "m", "rev", "bf16", "hf", n_new_tokens=7, stopped_at_eos=True)
    write_answers([new], tmp_path / "b.jsonl")
    assert read_answers(tmp_path / "b.jsonl") == [new]


def test_labels_round_trip(tmp_path):
    from error_probes.answers import Label, read_labels, write_labels

    labels = {"a": Label("correct_match", 0), "b": Label("excluded", None), "c": Label("wrong_hand", 1)}
    p = tmp_path / "labels.jsonl"
    write_labels(labels, p)
    assert read_labels(p) == labels


def test_drop_marker():
    """Smoke run 2026-12-27: the model sometimes writes "thought\\n<channel|>" again before its answer (6 of 102 of our own
    questions). Only what follows the last closing marker is the answer."""
    from types import SimpleNamespace

    from error_probes.answers import drop_marker

    tok = SimpleNamespace(get_vocab=lambda: {"<|channel>": 100, "<channel|>": 101})
    assert drop_marker([5, 6, 7], tok) == [5, 6, 7]
    assert drop_marker([45, 107, 101, 5, 6], tok) == [5, 6]  # thought \\n <channel|> answer
    assert drop_marker([9, 100, 45, 107, 101, 5, 6], tok) == [5, 6]  # "-" before a whole block
    assert drop_marker([100, 101, 5, 100, 101, 6], tok) == [6]
    assert drop_marker([5, 6, 100, 45, 8], tok) == [5, 6]  # opened and never closed: what follows is no answer
    assert drop_marker([100, 45, 8], tok) == []
    assert drop_marker([5, 100], SimpleNamespace(get_vocab=lambda: {"a": 1})) == [5, 100]  # a model without markers


@pytest.mark.gemma_tokenizer
@pytest.mark.skipif(not os.environ.get("GEMMA_TOKENIZER_DIR"), reason="GEMMA_TOKENIZER_DIR not set")
def test_drop_marker_real_tokenizer():
    from transformers import AutoTokenizer

    from error_probes.answers import drop_marker

    tok = AutoTokenizer.from_pretrained(os.environ["GEMMA_TOKENIZER_DIR"])
    for text in ("thought\n<channel|>There are 52 weeks.", "-<|channel>thought\n<channel|>There are 52 weeks."):
        kept = drop_marker(tok(text, add_special_tokens=False).input_ids, tok)
        assert tok.decode(kept) == "There are 52 weeks."
        assert kept == tok("There are 52 weeks.", add_special_tokens=False).input_ids


def test_aliases_already_in_the_question_do_not_make_an_answer_right():
    """The review before the freeze: a wrong answer that restates the question was labelled correct."""
    def q(text, *aliases):
        return Question("tqa:1", "triviaqa", text, aliases[0], aliases, "WikipediaEntity", "natural", "dev")

    quebec = q("What is the capital of Quebec?", "Quebec City", "Quebec")
    assert claim_aliases(quebec) == ("Quebec City",)
    assert initial_label("The capital of Quebec is Montreal.", quebec) is None
    a = "The capital of Quebec is Quebec City."
    assert initial_label(a, quebec) == Label("correct_match", 0)
    s, e = match_answer(a, quebec)
    assert a[s:e] == "Quebec City"
    assert claim_aliases(q("What is Quebec's capital?", "Quebec City", "Quebec")) == ("Quebec City",)
    assert claim_aliases(q("Name the 'New York' borough.", "York", "The New York", "New York City")) == ("New York City",)
    # stopwords alone say nothing: "IN" is a code for India
    india = q("In what country is Naluvedapathy?", "India", "IN", "Bharat")
    assert claim_aliases(india) == ("India", "Bharat")
    assert initial_label("It is located in Pakistan.", india) is None
    italy = q("Which country has the car code I?", "Italy", "IT", "It is")
    assert claim_aliases(italy) == ("Italy",)
    # every alias is in the question: always the judge
    either = q("Which is larger, Mars or Venus?", "Venus")
    assert claim_aliases(either) == () and initial_label("Venus is larger.", either) is None
    # the judge still sees every accepted answer
    cfg = {"prompt": "{question}|{aliases}|{answer}", "alias_separator": "; "}
    assert "Quebec City; Quebec" in judge_prompt(quebec, "x", cfg)
