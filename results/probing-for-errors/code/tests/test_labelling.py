"""11_label.py: judge, review page, finish (plan task 4), against a stand-in for the judge server."""
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from error_probes import judge_client, review
from error_probes.answers import AnswerRecord, judge_prompt, read_answers, read_labels, write_answers
from error_probes.data import Question, read_frozen, write_frozen
from tests.test_gpu_scripts import script_main

ROOT = Path(__file__).resolve().parent.parent
CFG = json.loads((ROOT / "configs/judge.json").read_text())


def _questions():
    """Per dataset 6 natural questions; 4 number-pool ones. The model's answer to number i:
    natural 0-1 matched, 2-4 wrong, 5 a paraphrase the judge calls CORRECT; number 0-2 matched, 3 not."""
    out, says = [], {}
    for s in ("popqa", "triviaqa"):
        for i in range(6):
            q = Question(f"{s}:{i}", s, f"who wrote book {i} of {s} ?", "Jane Roe", ("Jane Roe", "J. Roe"), "author", "natural",
                         "dev")
            out.append(q)
            says[q.qid] = "It was Jane Roe." if i < 2 else "It was John Poe." if i < 5 else "It was Ms Roe, first name Jane."
    for i in range(4):
        q = Question(f"tqa:n{i}", "triviaqa", f"how many legs has insect {i} ?", "6", ("6", "six"), "Numerical", "number", "dev")
        out.append(q)
        says[q.qid] = "It has 6 legs." if i < 3 else "It has 9 legs."
    return out, says


@pytest.fixture
def server(monkeypatch):
    state = {"prompts": [], "drop": 0, "die_after": None, "reply": lambda p: "CORRECT" if "first name" in p else "WRONG",
             "root": CFG["model"]}
    lock = threading.Lock()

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
            self._send({"data": [{"id": CFG["served_name"], "root": state["root"]}]})

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                if state["drop"] > 0 or (state["die_after"] is not None and len(state["prompts"]) >= state["die_after"]):
                    state["drop"] -= 1
                    self.close_connection = True
                    self.connection.close()  # no answer: what a link drop looks like
                    return
                p = req["messages"][0]["content"]
                state["prompts"].append(p)
                state["last"] = req
            self._send({"choices": [{"message": {"content": state["reply"](p)}}]})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(judge_client, "WAITS", (0.01,) * 6)
    yield f"http://127.0.0.1:{srv.server_port}/v1", state
    srv.shutdown()


@pytest.fixture
def run(tmp_path, monkeypatch):
    qs, says = _questions()
    write_frozen(qs, tmp_path / "frozen")
    write_answers([AnswerRecord(q.qid, "", says[q.qid], 0, "m", "r", "d", "f") for q in qs], tmp_path / "answers.jsonl")

    def go(mode, *args):
        return script_main("11_label.py", mode, "--questions", tmp_path / "frozen/questions.jsonl", "--answers",
                           tmp_path / "answers.jsonl", "--out", tmp_path / "labels", "--labels", tmp_path / "labels.jsonl",
                           *args, monkeypatch=monkeypatch)
    return go


def items(tmp_path):
    return review.read_rows(tmp_path / "labels/review_items.jsonl")


def test_waits_cover_a_link_drop():
    assert sum(judge_client.WAITS) >= 30 and len(judge_client.WAITS) >= 6


def test_judge_survives_short_outage_and_resumes(tmp_path, run, server):
    url, state = server
    state["drop"] = 2
    state["die_after"] = 3
    with pytest.raises(SystemExit, match="chat/completions"):  # the server stays away: the run ends, its answers stay
        run("judge", "--base-url", url, "--workers", "1")
    assert len((tmp_path / "labels/judge.jsonl").read_text().splitlines()) == 3
    state["die_after"], state["drop"] = None, 2
    run("judge", "--base-url", url)
    rows = [json.loads(l) for l in (tmp_path / "labels/judge.jsonl").read_text().splitlines()]
    assert len(rows) == 8 and len({r["qid"] for r in rows}) == 8
    assert len(state["prompts"]) == len(set(state["prompts"])) == 8  # nobody was asked twice


def test_only_natural_unmatched_go_to_the_judge(tmp_path, run, server):
    url, state = server
    run("judge", "--base-url", url)
    qs = {q.qid: q for q in read_frozen(tmp_path / "frozen/questions.jsonl")}
    ans = {a.qid: a.answer_text for a in read_answers(tmp_path / "answers.jsonl")}
    want = {f"{s}:{i}" for s in ("popqa", "triviaqa") for i in range(2, 6)}
    assert set(state["prompts"]) == {judge_prompt(qs[q], ans[q], CFG) for q in want}
    r = state["last"]
    assert (r["temperature"], r["max_tokens"], r["chat_template_kwargs"]) == (0, 8, {"enable_thinking": False})


def test_unparseable_is_asked_once_more_then_excluded(tmp_path, run, server):
    url, state = server
    state["reply"] = lambda p: "Hmm" if "book 2 of popqa" in p else "WRONG"
    run("judge", "--base-url", url)
    rows = {json.loads(l)["qid"]: json.loads(l) for l in (tmp_path / "labels/judge.jsonl").read_text().splitlines()}
    assert rows["popqa:2"]["replies"] == ["Hmm", "Hmm"] and rows["popqa:2"]["verdict"] == "UNPARSEABLE"
    assert rows["popqa:3"]["replies"] == ["WRONG"]
    run("review")
    run("finish", "--code", review.encode("labels", items(tmp_path), ["wrong"] * len(items(tmp_path))))
    assert read_labels(tmp_path / "labels.jsonl")["popqa:2"].state == "excluded"
    assert json.loads((tmp_path / "labels/summary.json").read_text())["judge_unparseable"] == 1


def test_judge_refuses_answers_that_changed(tmp_path, run, server):
    url, _ = server
    run("judge", "--base-url", url)
    a = tmp_path / "answers.jsonl"
    a.write_text(a.read_text().replace("John Poe", "John Doe"))
    with pytest.raises(SystemExit, match="another answer"):
        run("judge", "--base-url", url)
    with pytest.raises(SystemExit, match="another answer"):
        run("review")


def test_incomplete_answers_file_is_refused(tmp_path, run, server):
    url, _ = server
    a = tmp_path / "answers.jsonl"
    whole = a.read_text()
    a.write_text("".join(whole.splitlines(keepends=True)[:-2]))  # fetched before generation was done
    for mode in (["judge", "--base-url", url], ["review"], ["finish", "--code", "x"]):
        with pytest.raises(SystemExit, match="2 questions without an answer"):
            run(*mode)
    a.write_text(whole)
    run("judge", "--base-url", url)


def test_review_hides_the_verdict(tmp_path, run, server):
    url, _ = server
    run("judge", "--base-url", url)
    run("review")
    rows = items(tmp_path)
    assert len(rows) == 8 and all(set(r) == {"id", "question", "aliases", "answer"} for r in rows)
    text = (tmp_path / "labels/review_items.jsonl").read_text()
    data = (tmp_path / "labels/review.html").read_text().split('id="rows">', 1)[1].split("</script>", 1)[0]
    for t in (text, data):
        assert not re.search(r"wrong|correct|needs_hand|judge", t, re.I)


def test_review_list_mixes_both_kinds():
    from error_probes.answers import Label, review_list

    qs = [Question(f"{s}:{i:04d}", s, "?", "x", ("x",), "t", "natural", "dev") for s in ("popqa", "triviaqa") for i in range(300)]
    labels = {q.qid: Label("needs_hand_check", None) if q.qid.endswith("7") else Label("wrong_judged", 1) for q in qs}
    got = review_list(qs, labels, 100, 1)
    calls = [labels[q].state == "needs_hand_check" for q in got]
    assert len(got) == len(set(got)) == 260 and sum(calls) == 60
    assert 5 <= sum(calls[:130]) <= 55  # not one block after the other
    assert got == review_list(qs[::-1], labels, 100, 1) != review_list(qs, labels, 100, 2)


def _decide(tmp_path, fn):
    rows = items(tmp_path)
    return review.encode("labels", rows, [fn(r["id"]) for r in rows])


def test_finish_does_not_change_sampled_wrong_labels(tmp_path, run, server):
    url, _ = server
    run("judge", "--base-url", url)
    run("review")
    d = {"popqa:2": "correct", "popqa:3": "ambiguous", "popqa:5": "correct", "triviaqa:5": "ambiguous"}
    run("finish", "--code", _decide(tmp_path, lambda q: d.get(q, "wrong")))
    labels = read_labels(tmp_path / "labels.jsonl")
    assert {labels[f"{s}:{i}"].state for s in ("popqa", "triviaqa") for i in (2, 3, 4)} == {"wrong_judged"}
    assert labels["popqa:5"].state == "correct_hand" and labels["triviaqa:5"].state == "excluded"
    assert {labels[q].state for q in ("popqa:0", "tqa:n0", "tqa:n2")} == {"correct_match"} and "tqa:n3" not in labels
    s = json.loads((tmp_path / "labels/summary.json").read_text())
    assert s["agreement"]["popqa"] == {"wrong": 1, "correct": 1, "ambiguous": 1, "agreement": 0.5}
    assert s["agreement"]["triviaqa"]["agreement"] == 1.0 and s["agreement"]["pooled"]["agreement"] == 0.8
    assert s["states"]["popqa/natural"] == {"correct_hand": 1, "correct_match": 2, "wrong_judged": 3}
    assert s["states"]["triviaqa/number"] == {"correct_match": 3, "not_matched": 1}


def test_finish_refuses_incomplete(tmp_path, run, server):
    url, _ = server
    run("judge", "--base-url", url)
    run("review")
    with pytest.raises(SystemExit, match="1 of 8 .*open"):
        run("finish", "--code", _decide(tmp_path, lambda q: None if q == "popqa:5" else "wrong"))
    j = tmp_path / "labels/judge.jsonl"
    whole = j.read_text()
    j.write_text("".join(whole.splitlines(keepends=True)[:-1]))
    for mode in (["review"], ["finish", "--code", _decide(tmp_path, lambda q: "wrong")]):
        with pytest.raises(SystemExit, match="1 natural answers without a verdict"):
            run(*mode)
    assert not (tmp_path / "labels.jsonl").exists()


def test_labels_accepted_by_capture_and_pairs(tmp_path, run, server):
    from error_probes.capture import check_labels
    from error_probes.edits import build_all

    url, _ = server
    run("judge", "--base-url", url)
    run("review")
    run("finish", "--code", _decide(tmp_path, lambda q: "wrong"))
    qs, ans = read_frozen(tmp_path / "frozen/questions.jsonl"), read_answers(tmp_path / "answers.jsonl")
    labels = read_labels(tmp_path / "labels.jsonl")
    check_labels(qs, ans, labels)
    _, counts = build_all(qs, ans, labels, {}, {"pairs_per_type": 334, "seed": 1})
    assert counts["built"]["number_change"] == 3
