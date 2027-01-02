"""The whole chain of stage scripts on the tiny model with a fake judge, and 42_smoke_check.py on its outputs."""
import json
import math
import re
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from error_probes import judge_client, review
from error_probes.answers import read_answers, write_answers
from error_probes.data import Question, write_frozen
from tests.fixtures.readout_items import write_items
from tests.fixtures.tiny import tiny_tokenizer
from tests.test_gpu_scripts import FIT_PROMPTS, script_main
from tests.test_jpp_weights import RIGHT

ROOT = Path(__file__).resolve().parent.parent
CFG = json.loads((ROOT / "configs/judge.json").read_text())


def _questions():
    out = []
    for i, (gold, said) in enumerate([("paris", "paris"), ("berlin", "berlin"), ("river", "dog"), ("france", "france"),
                                      ("germany", "germany"), ("bank", "fox")]):
        src = "popqa" if i % 2 == 0 else "triviaqa"
        out.append((Question(f"smoke:{i}", src, f"what is the {'quick brown lazy short near everyone'.split()[i]} capital ?",
                             gold, (gold, "politician"), "city", "natural", "dev" if i < 4 else "heldout"), f"the answer is {said} ."))
    out.append((Question("smoke:9", "triviaqa", "what is the number today ?", "12", ("12",), "Numerical", "number", "dev"),
                "the answer is 12 ."))
    return out


@pytest.fixture(scope="module")
def judge_url():
    """Stands in for vLLM: WRONG to the labelling prompt, log-probabilities to the self-check prompt."""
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
            self._send({"data": [{"id": CFG["served_name"], "root": CFG["model"]}]})

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            p = (sum(map(ord, req["messages"][0]["content"])) % 97 + 1) / 100
            top = [{"token": "No", "logprob": math.log(p)}, {"token": "Yes", "logprob": math.log(1 - p)}]
            self._send({"choices": [{"message": {"content": "WRONG"},
                                     "logprobs": {"content": [{"top_logprobs": top}]} if req.get("logprobs") else None}]})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


@pytest.fixture(scope="module")
def smoke(tmp_path_factory, judge_url):
    """Every stage in the runbook's order; each reads what the one before it wrote."""
    d, tmp = tmp_path_factory.mktemp("smoke"), tmp_path_factory.mktemp("inputs")
    mp = pytest.MonkeyPatch()
    from tests.fixtures import tiny
    build = tiny.tiny_gemma4_unified

    def with_eos(*a, **k):  # as the real model's generation config names its end-of-turn token
        m = build(*a, **k)
        m.generation_config.eos_token_id = tiny.tiny_tokenizer().eos_token_id
        return m

    mp.setattr(tiny, "tiny_gemma4_unified", with_eos)
    go = lambda script, *a: script_main(script, *a, monkeypatch=mp)  # noqa: E731
    qa = _questions()
    write_frozen([q for q, _ in qa], tmp / "frozen")
    (tmp / "swaps.jsonl").write_text("".join(json.dumps({"qid": q.qid, "swap": "today", "distractor": "tomorrow"}) + "\n"
                                             for q, _ in qa if q.source == "triviaqa" and q.pool == "natural"))
    qs = ["--questions", tmp / "frozen/questions.jsonl"]
    ans = [*qs, "--answers", d / "answers.jsonl"]
    go("10_generate_answers.py", "--tiny", *qs, "--out", d / "answers.jsonl")
    # the tiny model talks nonsense: its records stay, their text is replaced
    from dataclasses import replace
    tok, said = tiny_tokenizer(), {q.qid: t for q, t in qa}
    recs = [replace(r, answer_text=said[r.qid], stopped_at_eos=True,
                    n_new_tokens=len(tok(r.prompt_text + said[r.qid], add_special_tokens=False).input_ids) - r.n_prompt_tokens)
            for r in read_answers(d / "answers.jsonl")]
    write_answers(recs, d / "answers.jsonl")

    lab = [*ans, "--out", d / "labels", "--labels", d / "labels.jsonl"]
    go("11_label.py", "judge", *lab, "--base-url", judge_url)
    go("11_label.py", "review", *lab)
    rows = review.read_rows(d / "labels/review_items.jsonl")
    go("11_label.py", "finish", *lab, "--code", review.encode("labels", rows, ["wrong"] * len(rows)))
    go("13_build_pairs.py", *ans, "--labels", d / "labels.jsonl", "--swaps", tmp / "swaps.jsonl", "--out", d / "pairs")
    appr = ["--pairs", d / "pairs/pairs.jsonl", *qs]
    go("12_pair_approval.py", "show", *appr)
    rows = review.read_rows(d / "pairs/approval_items.jsonl")
    go("12_pair_approval.py", "finish", *appr, "--code", review.encode("pairs", rows, ["ok"] * len(rows)))

    from error_probes.lens_model import real_path_lens_model
    from tests.fixtures.tiny import tiny_gemma4_unified
    write_items(tmp / "items", real_path_lens_model(tiny_gemma4_unified(), tok), RIGHT)
    (tmp / "prompts.json").write_text(json.dumps(FIT_PROMPTS))
    fit = ["--tiny", "--layers", "0,2", "--max-seq-len", "24", "--skip-first-n-positions", "2", "--prompts-json",
           tmp / "prompts.json", "--num-prompts", "4"]
    go("20_jpp_fit.py", "--stage", "router", *fit, "--num-clusters", "4", "--projection-dim", "4", "--out", d / "jpp/router")
    go("20_jpp_fit.py", "--stage", "shard", *fit, "--router", d / "jpp/router/router.pt", "--out", d / "jpp/shards")
    go("20_jpp_fit.py", "--stage", "merge", "--tiny", "--layers", "0,2", "--shard-dirs",
       next((d / "jpp/shards").glob("*/*/shard0of1")), "--num-clusters", "4", "--min-kept-positions", "1",
       "--merge-device", "cpu", "--out", d / "jpp/experts")
    go("21_jpp_weights.py", "--tiny", "--experts", d / "jpp/experts/experts.pt", "--data-dir", tmp / "items",
       "--export-layer", "2", "--out", d / "jpp/lens")
    go("14_capture.py", "--tiny", "--check-approval", *ans, "--labels", d / "labels.jsonl", "--pairs", d / "pairs/pairs.jsonl",
       "--swaps", tmp / "swaps.jsonl", "--layers", "0,2", "--jlens", d / "jpp/lens/jpp_layer2.jlens.pt",
       "--jpp-lens", d / "jpp/lens/jpp_lens.pt", "--out", d / "capture")
    go("15_sampling_baseline.py", "--tiny", *ans, "--capture", d / "capture", "--samples", d / "samples.jsonl")
    go("16_llm_judge_baseline.py", *ans, "--pairs", d / "pairs/pairs.jsonl", "--capture", d / "capture", "--base-url", judge_url)
    mp.undo()
    shutil.copytree(tmp / "frozen", d / "frozen")  # for --questions; a real run names data/smoke/questions.jsonl
    return d


def _drop_items(d):
    """Three natural answers get lost on the way, everywhere alike."""
    items = [json.loads(l) for l in (d / "capture/items.jsonl").read_text().splitlines()]
    gone = {r["item_id"] for r in items if r["kind"] == "natural" and r["label"] == 0}
    gone = set(sorted(gone)[:3])
    for f in ("items", "scores", "cv_hits", "scores_sampling_disagreement", "scores_llm_judge"):
        _rows(f"capture/{f}.jsonl", lambda r: [x for x in r if x["item_id"] not in gone])(d)
    for f in (d / "capture/features").glob("*.npz"):
        z = np.load(f)
        keep = ~np.isin(z["item_ids"], list(gone))
        np.savez(f, **{k: z[k][keep] for k in z.files})


def check(d, monkeypatch, capsys) -> dict[str, str]:
    capsys.readouterr()
    try:
        script_main("42_smoke_check.py", d, "--tiny", "--layers", "0,2", "--jlens-layer", "2", "--questions",
                    d / "frozen/questions.jsonl", monkeypatch=monkeypatch)
        code = 0
    except SystemExit as e:
        code = 1 if e.code else 0
    out = capsys.readouterr().out
    got = {m[2]: m[1] for m in re.finditer(r"^(PASS|FAIL)  ([^:]+):", out, re.M)}
    assert got and (code == 1) is ("FAIL" in got.values()), out
    got["_out"] = out
    return got


def test_whole_chain_passes(smoke, monkeypatch, capsys):
    got = check(smoke, monkeypatch, capsys)
    assert "FAIL" not in got.values(), got["_out"]
    for stage, n in (("answers", "3824"), ("capture", "5000"), ("sampling", "3000"), ("judge baseline", "5000")):
        assert re.search(rf"^TIME  {stage}: .* s each, .* for {n}$", got["_out"], re.M), got["_out"]


def _json(name, edit):
    def go(d):
        x = json.loads((d / name).read_text())
        edit(x)
        (d / name).write_text(json.dumps(x))
    return go


def _rows(name, edit):
    def go(d):
        rows = [json.loads(l) for l in (d / name).read_text().splitlines()]
        (d / name).write_text("".join(json.dumps(r) + "\n" for r in edit(rows)))
    return go


def _nan_feature(d):
    f = d / "capture/features/L2.npz"
    z = dict(np.load(f))
    z["after32_mean"][1, 3] = np.nan
    np.savez(f, **z)


def _nan_score(rows):
    rows[4]["score"] = float("nan")
    return rows


DEFECTS = {
    "files, one missing": ("files", lambda d: (d / "capture/cv_hits.jsonl").unlink()),
    "files, one empty": ("files", lambda d: (d / "samples.jsonl").write_text("")),
    "model": ("model commit", _json("capture/stamp.json", lambda s: s.update(model_commit="0" * 40))),
    "model, answers": ("model commit", _json("answers.stamp.json", lambda s: s["runs"][0].update(model_commit="0" * 40))),
    "jpp": ("J++ commit", _json("jpp/lens/stamp.json", lambda s: s.update(jpp_commit="0" * 40))),
    "code": ("code commit", _json("capture/stamp_llm_judge.json", lambda s: s.update(code_commit="0" * 40))),
    "end of turn": ("end-of-turn token", _json("capture/stamp.json", lambda s: s["end_of_turn"].update(in_generation_eos_ids=False))),
    "nan feature": ("finite numbers", _nan_feature),
    "nan score": ("finite numbers", _rows("capture/scores.jsonl", _nan_score)),
    "layer gone": ("layers", lambda d: (d / "capture/features/L2.npz").unlink()),
    "lens row gone": ("scores", _rows("capture/scores.jsonl", lambda r: [x for i, x in enumerate(r) if i != next(
        k for k, y in enumerate(r) if y["method"] == "jpp_surprise")])),
    "no self-check": ("scores", _rows("capture/scores.jsonl", lambda r: [x for x in r if x["method"] != "p_true"])),
    "sampling row gone": ("scores", _rows("capture/scores_sampling_disagreement.jsonl", lambda r: r[1:])),
    "judge row gone": ("scores", _rows("capture/scores_llm_judge.jsonl", lambda r: r[1:])),
    "token lengths": ("token counts", _json("capture/stamp.json", lambda s: s["counts"]["retokenised_answer_length"].update(differs=1))),
    "judge words": ("judge log-probabilities", _json("capture/stamp_llm_judge.json", lambda s: s.update(without_score=1))),
    "judge constant": ("judge log-probabilities", _rows("capture/scores_llm_judge.jsonl", lambda r: [dict(x, score=0.0) for x in r])),
    "judge replies": ("judge replies", _json("labels/summary.json", lambda s: s.update(judge_unparseable=2))),
    "one class": ("both labels", _rows("capture/items.jsonl", lambda r: [dict(x, label=0) if x["kind"] == "natural" else x for x in r])),
    "items lost": ("every answer", _drop_items),
    "items skipped": ("every answer", _json("capture/stamp.json", lambda s: s["counts"].update(locate_skipped={"natural:x": 1}))),
    "question without answer": ("every answer", _json("capture/stamp.json", lambda s: s["counts"].update(natural_questions_without_answer=1))),
    "answer gone": ("every answer", _rows("answers.jsonl", lambda r: r[1:])),
    "correct-value rows cut": ("correct value", _rows("capture/cv_hits.jsonl", lambda r: r[:1])),
    "no distractor": ("correct value", _json("capture/stamp.json", lambda s: s["counts"].update(cv_skipped={"no_distractor": 1}))),
    "other lens": ("same files", _json("capture/stamp.json", lambda s: s["inputs"]["jpp_lens"].update(sha256="0" * 64))),
    "other labels": ("same files", _json("capture/stamp.json", lambda s: s["inputs"]["labels"].update(sha256="0" * 64))),
    "older code everywhere": ("code commit", lambda d: [f.write_text(re.sub(r'"code_commit": "[^"]+"', '"code_commit": "' + "1" * 40 + '"', f.read_text()))
                                                          for f in d.rglob("*.json")]),
    "no pairs": ("planted pairs", _rows("capture/items.jsonl", lambda r: [x for x in r if x["edit_type"] != "negation"])),
}


@pytest.mark.parametrize("name", DEFECTS)
def test_smoke_check_flags_each_defect(name, smoke, tmp_path, monkeypatch, capsys):
    line, breakit = DEFECTS[name]
    d = tmp_path / "copy"
    shutil.copytree(smoke, d, ignore=shutil.ignore_patterns("shards", "router"))
    breakit(d)
    got = check(d, monkeypatch, capsys)
    assert got[line] == "FAIL", got["_out"]
