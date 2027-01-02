"""Sampling-disagreement and LLM-judge baselines, the hand-check sample and the span/gold diagnostic (R36-R38)."""
import hashlib
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import torch

from error_probes import analysis, baselines
from error_probes.answers import (AnswerRecord, Label, hand_check_agreement, hand_check_sample, span_gold_overlap)
from error_probes.data import Question
from tests.test_gpu_scripts import script_main, synthetic_inputs

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- agreement between two answers

@pytest.mark.parametrize("answer, sample, same", [
    ("The author of Lust is Elfriede Jelinek.", "Elfriede Jelinek wrote it.", True),
    ("The author of Lust is Elfriede Jelinek.", "The author of Lust is Thomas Bernhard.", False),
    ("The author of Lust is Jelinek.", "The author of Lust is Elfriede Jelinek.", True),  # the shorter claim is in the longer
    ("The author of Lust is Elfriede Jelinek.", "The author of Lust is Jelinek.", True),  # and the other way round
    ("The author of Lust is Jel.", "The author of Lust is Jelinek.", False),  # whole words only
    ("The author of Lust is Elfriede Jelinek.", "", False),
    ("It cost £100.", "It cost £100.", True),  # symbols that the normalisation keeps
    ("It cost £100.", "Yes, it cost 100 then.", True),
    ("It was 20°.", "About 20° then.", True),
    ("It was 20°.", "About 30° then.", False),
])
def test_agrees(answer, sample, same):
    assert baselines.agrees("Who is the author of Lust?", answer, sample) is same


def test_disagreement_is_the_share_of_other_answers():
    q, a = "Who is the author of Lust?", "The author of Lust is Elfriede Jelinek."
    other = "The author of Lust is Thomas Bernhard."
    assert baselines.disagreement(q, a, [a, a, other, other, other]) == 0.6
    assert baselines.disagreement(q, a, [a] * 5) == 0.0
    with pytest.raises(ValueError, match="no samples"):
        baselines.disagreement(q, a, [])


# ---------------------------------------------------------------- judge score

def _top(**p):
    return [{"token": k.replace("_", " "), "logprob": math.log(v)} for k, v in p.items()]


def test_judge_score_sums_forms_and_points_to_errors():
    s, absent = baselines.judge_score(_top(No=0.5, no=0.1, _Yes=0.2, Maybe=0.1), "Yes", "No")
    assert absent == 0 and s == pytest.approx(math.log(0.6 / 0.2))
    assert baselines.judge_score(_top(Yes=0.9, No=0.05), "Yes", "No")[0] < 0  # confident "correct" scores low


def test_judge_score_missing_words():
    s, absent = baselines.judge_score(_top(Yes=0.9, Maybe=0.01), "Yes", "No")
    assert absent == 1 and s == pytest.approx(math.log(0.01 / 0.9))  # the smallest listed probability bounds "No"
    assert baselines.judge_score(_top(Maybe=0.9, Nope=0.1), "Yes", "No") == (None, 2)
    with pytest.raises(ValueError, match="no log-probabilities"):
        baselines.judge_score([], "Yes", "No")


# ---------------------------------------------------------------- scripts

def _captured(d: Path) -> list[dict]:
    """items.jsonl as capture writes it, for the synthetic inputs of test_gpu_scripts (first 6 questions)."""
    from error_probes.answers import read_answers, read_labels
    from error_probes.capture import build_items
    from error_probes.data import read_frozen
    from error_probes.edits import read_pairs
    from tests.fixtures.tiny import tiny_tokenizer

    synthetic_inputs(d)
    qs = read_frozen(d / "frozen/questions.jsonl")[:6]
    keep = {q.qid for q in qs}
    items, _ = build_items(qs, [a for a in read_answers(d / "answers.jsonl") if a.qid in keep], read_labels(d / "labels.jsonl"),
                           [p for p in read_pairs(d / "pairs.jsonl") if p.qid in keep], {}, tiny_tokenizer(), 1)
    (d / "capture").mkdir()
    inputs = {"questions": d / "frozen/questions.jsonl", "answers": d / "answers.jsonl", "pairs": d / "pairs.jsonl",
              "p_true_config": ROOT / "configs/p_true.json"}
    (d / "capture/stamp.json").write_text(json.dumps(
        {"inputs": {k: {"sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for k, p in inputs.items()}}))
    (d / "capture/items.jsonl").write_text("".join(json.dumps(i.row()) + "\n" for i in items))
    # each item's own answer text, cut from the text capture forwards: prompt + answer + <eos>
    text = {q.qid: q.question for q in qs}
    assert len(set(text.values())) == len(qs)  # a mixed-up question would show
    return [dict(i.row(), answer=i.text[i.prompt_len:-len("<eos>")], question=text[i.qid]) for i in items]


def _rows(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def test_samples_leave_out_a_second_thinking_marker(tmp_path, monkeypatch):
    """The samples are cleaned like the answers, or each one with a marker would count as disagreeing."""
    from error_probes import answers

    _captured(tmp_path)
    monkeypatch.setattr(answers, "drop_marker", lambda ids, tok: [])
    script_main("15_sampling_baseline.py", "--tiny", "--capture", tmp_path / "capture", "--questions",
                tmp_path / "frozen/questions.jsonl", "--answers", tmp_path / "answers.jsonl", "--samples",
                tmp_path / "samples.jsonl", monkeypatch=monkeypatch)
    assert {s for r in _rows(tmp_path / "samples.jsonl") for s in r["samples"]} == {""}


def test_sampling_script_tiny(tmp_path, monkeypatch):
    items = _captured(tmp_path)
    args = ["--tiny", "--capture", tmp_path / "capture", "--questions", tmp_path / "frozen/questions.jsonl",
            "--answers", tmp_path / "answers.jsonl", "--samples", tmp_path / "samples.jsonl"]
    seen, scored = [], {}
    from tests.fixtures.tiny import tiny_gemma4_unified, tiny_tokenizer
    real_generate, real_disagreement = type(tiny_gemma4_unified()).generate, baselines.disagreement

    def spy_generate(self, **kw):
        seen.append((tiny_tokenizer().decode(kw["input_ids"][0]), torch.initial_seed(), kw))
        return real_generate(self, **kw)

    def spy_disagreement(question, answer, samples):
        scored[question] = (answer, samples)
        return len(scored) / 10  # a different score per question

    with monkeypatch.context() as m:
        m.setattr(type(tiny_gemma4_unified()), "generate", spy_generate)
        m.setattr(baselines, "disagreement", spy_disagreement)
        script_main("15_sampling_baseline.py", *args, monkeypatch=monkeypatch)
        spied = {r["item_id"]: r["score"] for r in _rows(tmp_path / "capture/scores_sampling_disagreement.jsonl")}
    natural = [i for i in items if i["kind"] == "natural"]
    drawn = {s["qid"]: s["samples"] for s in _rows(tmp_path / "samples.jsonl")}
    assert len(set(spied.values())) == len(natural)
    for it in natural:  # each item is scored on its own question, answer and samples
        assert scored[it["question"]] == (it["answer"], drawn[it["qid"]])
        assert spied[it["item_id"]] == (list(scored).index(it["question"]) + 1) / 10
    for _, _, kw in seen:
        assert (kw["do_sample"], kw["temperature"], kw["top_p"], kw["top_k"], kw["num_return_sequences"]) == (True, 1.0, 1.0, 0, 5)
        assert kw["max_new_tokens"] == 64
    assert len({s for _, s, _ in seen}) == len(natural)  # one seed per question
    script_main("15_sampling_baseline.py", *args, "--resume", monkeypatch=monkeypatch, no_model=True)  # scores only
    samples = _rows(tmp_path / "samples.jsonl")
    assert [s["qid"] for s in samples] == sorted(i["qid"] for i in natural)
    assert all(len(s["samples"]) == 5 for s in samples)
    assert any(len(set(s["samples"])) > 1 for s in samples)  # sampled, not greedy
    out = tmp_path / "capture/scores_sampling_disagreement.jsonl"
    rows = _rows(out)
    assert {r["item_id"] for r in rows} == {i["item_id"] for i in natural}
    assert {(r["method"], r["layer"], r["window"]) for r in rows} == {("sampling_disagreement", None, "answer")}
    by_qid = {s["qid"]: s["samples"] for s in samples}
    q = natural[0]
    assert next(r["score"] for r in rows if r["item_id"] == q["item_id"]) == baselines.disagreement(
        q["question"], q["answer"], by_qid[q["qid"]])
    first, scores = (tmp_path / "samples.jsonl").read_text(), out.read_text()
    with pytest.raises(SystemExit, match="pass --resume"):
        script_main("15_sampling_baseline.py", *args, monkeypatch=monkeypatch, no_model=True)
    # interrupted after two questions: the rest comes out the same, whatever the order
    (tmp_path / "samples.jsonl").write_text("".join(first.splitlines(keepends=True)[:2]))
    script_main("15_sampling_baseline.py", *args, "--resume", monkeypatch=monkeypatch)
    assert (tmp_path / "samples.jsonl").read_text() == first and out.read_text() == scores
    # samples drawn with other settings are refused
    cfg = dict(json.loads((ROOT / "configs/sampling.json").read_text()), temperature=0.5)
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    with pytest.raises(SystemExit, match="other settings"):
        script_main("15_sampling_baseline.py", *args, "--resume", "--config", tmp_path / "cfg.json",
                    monkeypatch=monkeypatch, no_model=True)
    (tmp_path / "answers.jsonl").write_text((tmp_path / "answers.jsonl").read_text() + "\n")
    with pytest.raises(SystemExit, match="not the answers file that capture read"):
        script_main("15_sampling_baseline.py", *args, "--resume", monkeypatch=monkeypatch, no_model=True)


@pytest.fixture
def judge_server():
    """A stand-in for the vLLM server: P(No) depends on the prompt's length, so a mixed-up item would show."""
    state = {"requests": [], "logprobs": True, "model": "qwen3.8-27b", "root": "unsloth/Qwen3.8-27B-NVFP4", "no_yes": None}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _send(self, obj):
            body = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send({"data": [{"id": state["model"], "root": state["root"]}]})

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append(req)
            no = _p_no(req["messages"][0]["content"])
            top = [{"token": "No", "logprob": math.log(no)}, {"token": "Yes", "logprob": math.log(1 - no)}]
            if req["messages"][0]["content"] == state["no_yes"]:
                top[1]["token"] = "Maybe"
            self._send({"choices": [{"logprobs": {"content": [{"top_logprobs": top}]} if state["logprobs"] else None}]})

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1", state
    srv.shutdown()


def _p_no(content: str) -> float:
    return (sum(map(ord, content)) % 97 + 1) / 100


def test_sampling_time_leaves_out_the_model_load(tmp_path, monkeypatch):
    """The smoke run's seconds per question are scaled up to 3,000 questions; the load happens once."""
    import time

    from error_probes import runtime

    _captured(tmp_path)
    load, clock = runtime.load_model, [0.0]

    def slow(a):
        clock[0] += 1000
        return load(a)

    monkeypatch.setattr(runtime, "load_model", slow)
    monkeypatch.setattr(time, "time", lambda: clock[0])
    script_main("15_sampling_baseline.py", "--tiny", "--capture", tmp_path / "capture", "--questions",
                tmp_path / "frozen/questions.jsonl", "--answers", tmp_path / "answers.jsonl", "--samples",
                tmp_path / "samples.jsonl", monkeypatch=monkeypatch)
    assert json.loads((tmp_path / "capture/stamp_sampling_disagreement.json").read_text())["seconds"] < 1000


def test_judge_script_scores_every_item(tmp_path, monkeypatch, judge_server):
    url, state = judge_server
    items = _captured(tmp_path)
    args = ["--base-url", url, "--capture", tmp_path / "capture", "--questions", tmp_path / "frozen/questions.jsonl",
            "--answers", tmp_path / "answers.jsonl", "--pairs", tmp_path / "pairs.jsonl"]
    script_main("16_llm_judge_baseline.py", *args, monkeypatch=monkeypatch)
    rows = {r["item_id"]: r for r in _rows(tmp_path / "capture/scores_llm_judge.jsonl")}
    assert set(rows) == {i["item_id"] for i in items} and {i["kind"] for i in items} == set(analysis.KINDS)
    prompt = json.loads((ROOT / "configs/p_true.json").read_text())["prompt"]
    for it in items:
        no = _p_no(prompt.format(question=it["question"], answer=it["answer"]))
        assert rows[it["item_id"]]["score"] == pytest.approx(math.log(no / (1 - no))), it["item_id"]
    req = state["requests"][0]
    assert (req["max_tokens"], req["temperature"], req["top_logprobs"]) == (1, 0, 20)
    assert req["chat_template_kwargs"] == {"enable_thinking": False} and req["logprobs"] is True
    stamp = json.loads((tmp_path / "capture/stamp_llm_judge.json").read_text())
    assert stamp["items"] == len(items) and stamp["without_score"] == stamp["one_word_missing"] == 0
    state["no_yes"] = prompt.format(question=items[0]["question"], answer=items[0]["answer"])
    script_main("16_llm_judge_baseline.py", *args, monkeypatch=monkeypatch)
    stamp = json.loads((tmp_path / "capture/stamp_llm_judge.json").read_text())
    assert stamp["one_word_missing"] == 1 and stamp["without_score"] == 0
    state["logprobs"] = False
    with pytest.raises(SystemExit, match="no log-probabilities"):
        script_main("16_llm_judge_baseline.py", *args, monkeypatch=monkeypatch)
    state["root"] = "someone/else"
    with pytest.raises(SystemExit, match="is someone/else, not unsloth"):
        script_main("16_llm_judge_baseline.py", *args, monkeypatch=monkeypatch)
    state["model"] = "another"
    with pytest.raises(SystemExit, match="not qwen3.8-27b"):
        script_main("16_llm_judge_baseline.py", *args, monkeypatch=monkeypatch)
    (tmp_path / "pairs.jsonl").write_text((tmp_path / "pairs.jsonl").read_text() + "\n")
    with pytest.raises(SystemExit, match="not the pairs file that capture read"):
        script_main("16_llm_judge_baseline.py", *args, monkeypatch=monkeypatch)


# ---------------------------------------------------------------- hand check and diagnostic

def _q(i, source="popqa", pool="natural"):
    return Question(f"{source}:{pool}:{i:04d}", source, "Who is the author of Lust?", "Elfriede Jelinek",
                    ("Elfriede Jelinek",), "author", pool, "dev")


def test_hand_check_sample():
    qs = [_q(i, s) for s in ("popqa", "triviaqa") for i in range(300)] + [_q(i, "triviaqa", "number") for i in range(300)]
    labels = {q.qid: Label("wrong_judged", 1) if i % 2 else Label("correct_match", 0) for i, q in enumerate(qs)}
    got = hand_check_sample(qs, labels, 100, 7)
    assert len(got) == len(set(got)) == 200
    assert sum(q.startswith("popqa:natural") for q in got) == sum(q.startswith("triviaqa:natural") for q in got) == 100
    assert all(labels[q].state == "wrong_judged" for q in got)
    assert got == hand_check_sample(qs[::-1], labels, 100, 7) != hand_check_sample(qs, labels, 100, 8)
    assert len({q.split(":")[0] for q in got[:20]}) == 2  # shown mixed, not one dataset after the other
    few = {q: l for q, l in labels.items() if not q.startswith("popqa") or q < "popqa:natural:0020"}
    assert len(hand_check_sample(qs, few, 100, 7)) == 110  # 10 left in PopQA: all of them


def test_hand_check_agreement():
    assert hand_check_agreement(["wrong"] * 9 + ["correct"] + ["ambiguous"] * 5) == {
        "wrong": 9, "correct": 1, "ambiguous": 5, "agreement": 0.9}
    assert hand_check_agreement([])["agreement"] is None
    with pytest.raises(ValueError):
        hand_check_agreement(["maybe"])


def test_span_gold_overlap():
    qs = [_q(0), _q(1), _q(2), _q(3, "triviaqa", "number")]
    texts = ["The author of Lust is Elfriede Jelinek.",
             "Elfriede Jelinek, whose controversial provocative experimental novels divided the critics, author of Lust.",
             "Thomas Bernhard.", "Elfriede Jelinek."]
    answers = [AnswerRecord(q.qid, "", t, 0, "m", "r", "d", "f") for q, t in zip(qs, texts)]
    labels = {q.qid: Label("correct_match", 0) for q in qs} | {qs[2].qid: Label("wrong_judged", 1)}
    got = span_gold_overlap(qs, answers, labels)
    assert got == {"popqa": {"answers": 2, "overlap": 2}, "triviaqa": {"answers": 0, "overlap": 0}}
    lone = [AnswerRecord(qs[0].qid, "", "Lust author Elfriede Jelinek, the Lust author: seven other long words follow here now",
                         0, "m", "r", "d", "f")]
    assert span_gold_overlap(qs, lone, labels)["popqa"] == {"answers": 1, "overlap": 0}


# ---------------------------------------------------------------- labelling judge and pair approval

def test_labelling_judge_prompt_and_reply_rule():
    from error_probes.answers import judge_prompt, parse_judge

    cfg = json.loads((ROOT / "configs/judge.json").read_text())
    q = Question("popqa:1", "popqa", "Who wrote Lust?", "Elfriede Jelinek", ("Elfriede Jelinek", "E. Jelinek"), "author",
                 "natural", "dev")
    text = judge_prompt(q, "It was {Jelinek}.", cfg)
    assert "Accepted answers: Elfriede Jelinek; E. Jelinek\n" in text and "Answer given: It was {Jelinek}.\n" in text
    assert cfg["chat_template_kwargs"] == {"enable_thinking": False}
    base = json.loads((ROOT / "configs/llm_judge.json").read_text())
    assert all(cfg[k] == base[k] for k in ("model", "revision", "served_name"))
    for reply, want in (("CORRECT", "CORRECT"), (" **Wrong**.", "WRONG"), ("correct, because", "CORRECT"),
                        ("INCORRECT", "UNPARSEABLE"), ("The answer is WRONG", "UNPARSEABLE"), ("", "UNPARSEABLE"),
                        ("<think>", "UNPARSEABLE")):
        assert parse_judge(reply) == want, reply


def test_approval_sample():
    from error_probes.edits import PlantedPair, approval_sample

    pairs = [PlantedPair(f"q{i}:{et}", f"q{i}", "dev", "popqa", et, "a", "b", "c", (0, 1), (0, 1), None, "b", None)
             for et, n in (("entity_swap", 300), ("number_change", 20), ("negation", 300)) for i in range(n)]
    got = approval_sample(pairs, 1)
    n = lambda et, rows: sum(p.edit_type == et for p in rows)  # noqa: E731
    assert (n("entity_swap", got), n("number_change", got), n("negation", got)) == (34, 20, 33)
    assert len({p.pair_id for p in got}) == 87 and n("entity_swap", got[:30]) < 30
    assert got == approval_sample(pairs[::-1], 1) != approval_sample(pairs, 2)
