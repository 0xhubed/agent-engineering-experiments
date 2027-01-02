"""The GPU stage scripts, driven end to end with --tiny (CPU, fp32) and --dry-run."""
import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from error_probes import analysis
from error_probes.answers import AnswerRecord, Label, read_answers, write_answers, write_labels
from error_probes.data import Question, read_frozen, write_frozen
from error_probes.edits import PlantedPair, write_pairs
from error_probes.lens_model import FORWARD_PATH

ROOT = Path(__file__).resolve().parent.parent
JPP_COMMIT = "d7efc0de372e20589e899188c0cfe8434acc63ec"
FIT_PROMPTS = [
    "the quick brown fox jumps over the lazy dog near the river bank today and tomorrow .",
    "paris is the capital of france and berlin is the capital of germany as everyone knows well .",
    "the lazy dog jumps over the quick brown fox near the river bank and paris is the capital .",
    "berlin is the capital of germany and everyone knows the fox jumps over the dog today .",
]


def run(script, *args, env=None):
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
                       cwd=ROOT, capture_output=True, text=True, env=env or os.environ.copy())
    assert p.returncode == 0, p.stdout + p.stderr
    return p.stdout


def script_main(script, *args, monkeypatch, no_model=False):
    """Run a stage script's main() in this process (no interpreter start-up). With no_model, loading model
    weights fails the test, which is how the preflight tests show they stop before any model load."""
    import importlib.util

    from error_probes import runtime

    spec = importlib.util.spec_from_file_location(f"stage_{Path(script).stem}", ROOT / "scripts" / script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    def boom(*_a, **_k):
        raise AssertionError("model loaded")

    with monkeypatch.context() as m:
        if no_model:
            m.setattr(runtime, "load_model", boom)
        m.setattr(sys, "argv", [script, *map(str, args)])
        return mod.main()


# ---------------------------------------------------------------- 10_generate_answers

def test_generate_answers_tiny(tmp_path):
    qs = [Question("popqa:1", "popqa", "what is george rankin occupation ?", "politician", ("politician",),
                   "occupation", "natural", "dev"),
          Question("tqa:1", "triviaqa", "what is the capital of france ?", "paris", ("paris",),
                   "WikipediaEntity", "natural", "heldout")]
    write_frozen(qs, tmp_path / "frozen")
    out = tmp_path / "answers.jsonl"
    stdout = run("10_generate_answers.py", "--tiny", "--questions", tmp_path / "frozen/questions.jsonl", "--out", out)
    assert "2 answers" in stdout
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert [r["qid"] for r in rows] == ["popqa:1", "tqa:1"]
    assert set(rows[0]) == {"qid", "prompt_text", "answer_text", "n_prompt_tokens", "model_id", "revision", "dtype",
                            "forward_path", "n_new_tokens", "stopped_at_eos", "n_marker_tokens"}
    gen = json.loads((ROOT / "configs/generation.json").read_text())
    for r in rows:
        assert isinstance(r["n_new_tokens"], int) and isinstance(r["stopped_at_eos"], bool)
        assert 0 <= r["n_new_tokens"] + r["stopped_at_eos"] <= gen["max_new_tokens"]
    recs = read_answers(out)
    from tests.fixtures.tiny import tiny_tokenizer
    from error_probes.answers import prompt_text
    tok = tiny_tokenizer()
    for r, q in zip(recs, qs):
        assert r.prompt_text == prompt_text(tok, q)
        assert r.n_prompt_tokens == len(tok(r.prompt_text, add_special_tokens=False).input_ids)
        assert r.forward_path == FORWARD_PATH and r.model_id == "tiny" and r.dtype == "float32"
        assert r.answer_text == r.answer_text.strip()


def test_generate_answers_refuses_existing_output_and_resumes(tmp_path, monkeypatch):
    qs = [Question(f"popqa:{i}", "popqa", "what is george rankin occupation ?", "politician", ("politician",),
                   "occupation", "natural", "dev") for i in range(3)]
    write_frozen(qs, tmp_path / "frozen")
    out = tmp_path / "answers.jsonl"
    common = ["--tiny", "--questions", tmp_path / "frozen/questions.jsonl", "--out", out]
    script_main("10_generate_answers.py", *common, "--limit", "1", monkeypatch=monkeypatch)
    first = out.read_text()
    assert [r.qid for r in read_answers(out)] == ["popqa:0"]
    with pytest.raises(SystemExit, match="pass --resume"):
        script_main("10_generate_answers.py", *common, monkeypatch=monkeypatch, no_model=True)
    script_main("10_generate_answers.py", *common, "--resume", monkeypatch=monkeypatch)
    assert out.read_text().startswith(first)  # appended, the first record untouched
    assert [r.qid for r in read_answers(out)] == ["popqa:0", "popqa:1", "popqa:2"]
    stamp = json.loads((tmp_path / "answers.stamp.json").read_text())
    assert [r["answers"] for r in stamp["runs"]] == [1, 2] and all(r["code_commit"] for r in stamp["runs"])
    out.write_text(out.read_text() + '{"qid": "popqa:9"')  # interrupted mid-line
    with pytest.raises(SystemExit, match="incomplete"):
        script_main("10_generate_answers.py", *common, "--resume", monkeypatch=monkeypatch, no_model=True)


def test_generate_refuses_dataset_questions_before_freeze(tmp_path, monkeypatch):
    """No answer to a frozen question before the freeze (the guard runs before any model load). The text here is
    this repository's own, so once it says FROZEN the test checks the opposite."""
    from error_probes import runtime

    frozen = read_frozen(ROOT / "data/frozen/questions.jsonl")[:1]
    write_frozen(frozen, tmp_path / "frozen")
    args = ["--questions", tmp_path / "frozen/questions.jsonl", "--out", tmp_path / "a.jsonl"]
    is_frozen = any(l.startswith("**Status: FROZEN") for l in (ROOT / "docs/preregistration.md").read_text().split("\n"))
    with pytest.raises(AssertionError if is_frozen else SystemExit, match="model loaded" if is_frozen else "not frozen"):
        script_main("10_generate_answers.py", *args, monkeypatch=monkeypatch, no_model=True)
    with pytest.raises(AssertionError, match="model loaded"):  # smoke questions get as far as the model
        script_main("10_generate_answers.py", "--questions", ROOT / "data/smoke/questions.jsonl", "--out",
                    tmp_path / "b.jsonl", monkeypatch=monkeypatch, no_model=True)


def test_answers_leave_out_a_second_thinking_marker(tmp_path, monkeypatch):
    """The tiny model's own third token plays the closing marker: text and token count are those of the rest."""
    from error_probes import answers

    q = Question("popqa:1", "popqa", "what is george rankin occupation ?", "politician", ("politician",),
                 "occupation", "natural", "dev")
    write_frozen([q], tmp_path / "frozen")
    from tests.fixtures.tiny import tiny_gemma4_unified, tiny_tokenizer
    tok, real, seen = tiny_tokenizer(), type(tiny_gemma4_unified()).generate, []

    def spy(self, **kw):
        out = real(self, **kw)
        out[0, kw["input_ids"].shape[1] + 2] = 11
        seen.append(out[0, kw["input_ids"].shape[1]:].tolist())
        return out

    monkeypatch.setattr(type(tiny_gemma4_unified()), "generate", spy)
    monkeypatch.setattr(answers, "marker_ids", lambda _tok: (None, 11))
    script_main("10_generate_answers.py", "--tiny", "--questions", tmp_path / "frozen/questions.jsonl", "--out",
                tmp_path / "a.jsonl", monkeypatch=monkeypatch)
    r = read_answers(tmp_path / "a.jsonl")[0]
    body = seen[0][:-1] if r.stopped_at_eos else seen[0]
    last = max(i for i, t in enumerate(body) if t == 11)
    assert last >= 2 and r.answer_text == tok.decode(body[last + 1:], skip_special_tokens=True).strip()
    assert (r.n_marker_tokens, r.n_new_tokens) == (last + 1, len(body) - last - 1)
    assert json.loads((tmp_path / "a.stamp.json").read_text())["runs"][0]["answers_with_marker"] == 1


# ---------------------------------------------------------------- 20_jpp_fit

@pytest.fixture(scope="module")
def jpp_run(tmp_path_factory):
    d = tmp_path_factory.mktemp("jpp")
    (d / "prompts.json").write_text(json.dumps(FIT_PROMPTS))
    common = ["--tiny", "--layers", "0,2", "--max-seq-len", "24", "--skip-first-n-positions", "2"]
    run("20_jpp_fit.py", "--stage", "router", *common, "--prompts-json", d / "prompts.json",
        "--num-clusters", "2", "--projection-dim", "4", "--out", d / "router")
    stdout = run("20_jpp_fit.py", "--stage", "shard", *common, "--prompts-json", d / "prompts.json", "--num-prompts", "4",
                 "--router", d / "router/router.pt", "--jacobian-rows-per-pass", "16", "--out", d / "shard")
    shard_dir = Path(stdout.strip().splitlines()[-1])
    run("20_jpp_fit.py", "--stage", "merge", "--tiny", "--layers", "0,2", "--shard-dirs", shard_dir,
        "--num-clusters", "2", "--min-kept-positions", "1", "--merge-device", "cpu", "--out", d / "merge")
    return d, shard_dir


def test_jpp_fit_tiny_router_shard_merge(jpp_run):
    from workspace_lens.fitting.condense_experts import ExpertJacobians

    d, shard_dir = jpp_run
    assert (d / "router/router.pt").exists()
    experts = ExpertJacobians.load(str(d / "merge/experts.pt"))
    assert experts.layers == [0, 2] and experts.experts_L_dict_EFN[2].shape == (2, 64, 64)
    for stamp, stage in ((d / "router/stamp.json", "router"), (shard_dir / "stamp.json", "shard"),
                         (d / "merge/stamp.json", "merge")):
        s = json.loads(stamp.read_text())
        assert s["stage"] == stage and s["jpp_commit"] == JPP_COMMIT and s["forward_path"] == FORWARD_PATH
        assert s["layers"] == [0, 2] and s["model_id"] == "tiny" and "args" in s
        assert "model_commit" in s and s["model_commit"] is None  # tiny: no hub commit
    lens = experts.combine({L: torch.full((2,), 0.5) for L in (0, 2)}, checkpoint_name="uniform")
    assert torch.allclose(lens.jacobians_L_dict_FN[2], experts.experts_L_dict_EFN[2].float().mean(0), atol=1e-6)


def test_merge_takes_every_shard_exactly_once(jpp_run, tmp_path, monkeypatch, capsys):
    """A shard that was restarted, never finished or never run must not go into the experts unnoticed."""
    d, _ = jpp_run
    fit = ["20_jpp_fit.py", "--stage", "shard", "--tiny", "--layers", "0,2", "--max-seq-len", "24", "--skip-first-n-positions",
           "2", "--prompts-json", d / "prompts.json", "--num-prompts", "4", "--num-shards", "2", "--router",
           d / "router/router.pt", "--jacobian-rows-per-pass", "16", "--out", tmp_path / "s"]
    for i in (0, 1):
        script_main(*fit, "--shard-idx", i, monkeypatch=monkeypatch)
    day = next((tmp_path / "s").glob("*/error_probes_jpp"))
    s0, s1 = day / "shard0of2", day / "shard1of2"

    def merge(*dirs):
        script_main("20_jpp_fit.py", "--stage", "merge", "--tiny", "--layers", "0,2", "--num-clusters", "2",
                    "--min-kept-positions", "1", "--merge-device", "cpu", "--out", tmp_path / "m", "--shard-dirs", *dirs,
                    monkeypatch=monkeypatch)
    old = tmp_path / "s/2026-01-01/error_probes_jpp/shard0of2"
    shutil.copytree(s0, old)
    with pytest.raises(SystemExit, match="shard 0 .*twice"):
        merge(old, s0, s1)
    with pytest.raises(SystemExit, match="missing: 1"):
        merge(s0)
    (old / "stamp.json").unlink()  # it died before its end: checkpoints, but no stamp
    with pytest.raises(SystemExit, match="did not finish"):
        merge(old, s1)
    stamp = json.loads((s1 / "stamp.json").read_text())
    (s1 / "stamp.json").write_text(json.dumps(dict(stamp, num_prompts=3)))
    with pytest.raises(SystemExit, match="different settings"):
        merge(s0, s1)
    (s0 / "stamp.json").write_text(json.dumps(dict(json.loads((s0 / "stamp.json").read_text()), num_prompts=6)))
    (s1 / "stamp.json").write_text(json.dumps(dict(stamp, num_prompts=6)))
    with pytest.raises(SystemExit, match="4 prompts, not 6"):  # a finished stamp beside another run's checkpoint
        merge(s0, s1)
    assert not (tmp_path / "m").exists()
    for s in (s0, s1):
        (s / "stamp.json").write_text(json.dumps(dict(json.loads((s / "stamp.json").read_text()), num_prompts=4)))
    merge(s0, s1)
    assert "2 shards, 4 prompts" in capsys.readouterr().out


def test_jpp_fit_dry_run_tiny(tmp_path):
    (tmp_path / "p.json").write_text(json.dumps(FIT_PROMPTS))
    out = run("20_jpp_fit.py", "--stage", "router", "--tiny", "--dry-run", "--layers", "0,2", "--prompts-json",
              tmp_path / "p.json", "--max-seq-len", "24", "--skip-first-n-positions", "2", "--out", tmp_path / "r")
    assert "4 prompts" in out and "storage estimate" in out and "free space on the --out filesystem" in out
    assert not (tmp_path / "r").exists()


def test_jpp_fit_refuses_unpinned_jpp_commit(tmp_path, monkeypatch):
    from error_probes import runtime

    monkeypatch.setattr(runtime, "installed_jpp_commit", lambda: "0" * 40)
    with pytest.raises(SystemExit, match="the pin is " + JPP_COMMIT):
        script_main("20_jpp_fit.py", "--stage", "merge", "--tiny", "--dry-run", "--shard-dirs", tmp_path,
                    "--out", tmp_path / "m", monkeypatch=monkeypatch, no_model=True)


# ---------------------------------------------------------------- 14_capture

def tiny_question(i: int) -> str:
    """A different question per index, in the tiny vocabulary, none of its extra words in an answer."""
    w = ["quick", "brown", "jumps", "over", "lazy", "near", "short", "sentence"]
    return f"what is george rankin {w[i % 8]} {w[i // 8]} occupation ?"


def synthetic_inputs(d: Path) -> dict:
    """Enough tiny-vocabulary items for grouped 5-fold CV: 60 questions, both sources, all three edit types."""
    words = ["politician", "fox", "dog", "river", "bank", "berlin"]
    qs, answers, labels, pairs, swaps = [], [], {}, [], []
    from tests.fixtures.tiny import tiny_tokenizer
    from error_probes.answers import prompt_text
    tok = tiny_tokenizer()
    for i in range(60):
        src = "popqa" if i % 2 == 0 else "triviaqa"
        qid = f"{'popqa' if src == 'popqa' else 'tqa'}:{i:03d}"
        canon = words[i % len(words)]
        other = words[(i + 1) % len(words)]
        atype = "occupation" if src == "popqa" else ("Numerical" if i % 6 == 1 else "WikipediaEntity")
        if atype == "Numerical":
            canon, other = "12", "15"
        split = "dev" if i % 5 < 3 else "heldout"
        q = Question(qid, src, tiny_question(i), canon, (canon,), atype, "natural", split)
        qs.append(q)
        wrong = (i // 2) % 2 == 1
        ans = f"the answer is {other if wrong else canon} and everyone knows ."
        answers.append(AnswerRecord(qid, prompt_text(tok, q), ans, 0, "tiny", "none", "float32", FORWARD_PATH))
        labels[qid] = Label("wrong_judged", 1) if wrong else Label("correct_match", 0)
        if src == "triviaqa" and atype != "Numerical":
            swaps.append({"qid": qid, "swap": "germany", "distractor": "france"})
        base = f"the answer is {canon} and everyone knows ."
        s = len("the answer is ")
        sw = "germany" if canon != "germany" else "france"
        pairs.append(PlantedPair(f"{qid}:entity_swap", qid, split, src, "entity_swap", base,
                                 base.replace(canon, sw, 1), base.replace(canon, "today", 1),
                                 (s, s + len(sw)), (s, s + 5), canon, sw, "tomorrow"))
        e = base.index(" is") + 3
        pairs.append(PlantedPair(f"{qid}:negation", qid, split, src, "negation", base,
                                 base[:e] + " not" + base[e:], base[:e] + " indeed" + base[e:],
                                 (e, e + 4), (e, e + 7), None, "not", None))
        if src == "triviaqa":
            nb = "the answer is 12 and everyone knows ."
            pairs.append(PlantedPair(f"{qid}:number_change", qid, split, src, "number_change", nb,
                                     nb.replace("12", "15"), nb.replace("12", "twelve"),
                                     (s, s + 2), (s, s + 6), "12", "15", "17"))
    write_frozen(qs, d / "frozen")
    write_answers(answers, d / "answers.jsonl")
    write_labels(labels, d / "labels.jsonl")
    write_pairs(pairs, d / "pairs.jsonl")
    (d / "swaps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in swaps))
    return {"questions": len(qs), "pairs": len(pairs)}


def lens_files(jpp_run, d: Path) -> tuple[Path, Path]:
    from workspace_lens.fitting.condense_experts import ExpertJacobians

    experts = ExpertJacobians.load(str(jpp_run[0] / "merge/experts.pt"))
    jpp = experts.combine({L: torch.full((2,), 0.5) for L in experts.layers}, checkpoint_name="uniform")
    jpp.save(str(d / "jpp.pt"), dtype=torch.float32)
    experts.pooled_lens(checkpoint_name="pooled").save(str(d / "jlens.pt"), dtype=torch.float32)
    return d / "jpp.pt", d / "jlens.pt"


def capture_args(d: Path, **override) -> list:
    args = {"--questions": d / "frozen/questions.jsonl", "--answers": d / "answers.jsonl", "--labels": d / "labels.jsonl",
            "--pairs": d / "pairs.jsonl", "--swaps": d / "swaps.jsonl", "--layers": "0,2", "--out": d / "capture"}
    args.update(override)
    return ["--tiny"] + [x for k, v in args.items() if v is not None for x in (k, v)]


def _check_output_baselines(d: Path, items: list, scores: list) -> None:
    """The self-check and entropy rows belong to their own item: recomputed from the inputs for a natural
    answer, a planted error and a planted neutral, on the tiny model called directly."""
    from error_probes.edits import read_pairs
    from tests.fixtures.tiny import tiny_gemma4_unified, tiny_tokenizer

    m, tok = tiny_gemma4_unified(), tiny_tokenizer()
    pt = json.loads((ROOT / "configs/p_true.json").read_text())
    answers = {a.qid: a for a in read_answers(d / "answers.jsonl")}
    questions = {q.qid: q.question for q in read_frozen(d / "frozen/questions.jsonl")}
    got = {(s["item_id"], s["method"], s["window"]): s["score"] for s in scores}
    pair = [p for p in read_pairs(d / "pairs.jsonl") if p.edit_type == "entity_swap"][3]
    nat = next(i for i in items if i["kind"] == "natural" and i["qid"] != pair.qid)["qid"]
    cases = [(f"{nat}:natural", nat, answers[nat].answer_text), (f"{pair.pair_id}:error", pair.qid, pair.error_answer),
             (f"{pair.pair_id}:neutral", pair.qid, pair.neutral_answer)]

    def log_probs(text):
        ids = torch.tensor([tok(text, add_special_tokens=False).input_ids])
        with torch.no_grad():
            return torch.log_softmax(m(input_ids=ids, use_cache=False).logits[0], -1)

    seen = []
    for item_id, qid, answer in cases:
        chat = [{"role": "user", "content": pt["prompt"].format(question=questions[qid], answer=answer)}]
        p = log_probs(tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True))[-1].exp()
        yes, no = (sum(p[tok.convert_tokens_to_ids(w)] for w in ws) for ws in (("yes", "Yes"), ("no", "No")))
        seen.append(torch.log(no / yes).item())
        assert got[(item_id, "p_true", "answer")] == pytest.approx(seen[-1], abs=1e-4), item_id
        prompt = answers[qid].prompt_text
        lp = log_probs(prompt + answer + "<eos>")
        n = len(tok(prompt, add_special_tokens=False).input_ids)
        ent = -(lp.exp() * lp).sum(-1)[n - 1:-2]  # read before each answer token; <eos> is not one
        assert got[(item_id, "output_max_entropy", "answer")] == pytest.approx(ent.max().item(), abs=1e-4), item_id
        assert got[(item_id, "output_mean_entropy", "answer")] == pytest.approx(ent.mean().item(), abs=1e-4), item_id
    assert min(abs(a - b) for i, a in enumerate(seen) for b in seen[:i]) > 1e-3  # a mixed-up item would show


def after_sizes(items: list) -> dict:
    """after32 window size per kind: every position after the last span token, up to 32."""
    out = {}
    for i in items:
        out.setdefault(i["kind"], []).append(min(32, i["n_tokens"] - 1 - i["span_tokens"][-1]))
    return out


def test_capture_script_tiny_writes_analysis_inputs(tmp_path, jpp_run):
    n = synthetic_inputs(tmp_path)
    _rewrite_jsonl(tmp_path / "answers.jsonl", lambda rows: [dict(rows[0], stopped_at_eos=False)] + rows[1:])
    qs = read_frozen(tmp_path / "frozen/questions.jsonl")
    write_frozen(qs + [replace(qs[0], qid="popqa:999", question="who ?")], tmp_path / "frozen")  # never answered
    jpp, jlens = lens_files(jpp_run, tmp_path)
    out = tmp_path / "capture"
    (out / "activations").mkdir(parents=True)
    stale = out / "activations/99999.pt"
    stale.write_bytes(b"stale")
    (out / "stamp.json").write_text("{}")
    stdout = run("14_capture.py", *capture_args(tmp_path), "--jpp-lens", jpp, "--jlens", jlens, "--save-activations",
                 "--overwrite")
    assert "items" in stdout and "re-tokenised length differs from n_new_tokens: 0 of 60 (60 without" in stdout
    assert not stale.exists() and (out / "activations/00000.pt").exists()
    items = [json.loads(l) for l in (out / "items.jsonl").read_text().splitlines()]
    assert len(items) == n["questions"] + 2 * n["pairs"]
    assert {i["kind"] for i in items} == {"natural", "planted_error", "planted_neutral"}
    z = np.load(out / "features/L2.npz")
    assert z["span_mean"].shape == (len(items), 64) and list(z["item_ids"]) == [i["item_id"] for i in items]
    scores = [json.loads(l) for l in (out / "scores.jsonl").read_text().splitlines()]
    keys = {(s["method"], s["layer"], s["window"]) for s in scores}
    assert keys == ({("output_surprise", None, w) for w in ("span", "after32")} | {("p_true", None, "answer")}
                    | {(f"output_{k}_entropy", None, w) for k in ("max", "mean") for w in ("span", "after32", "answer")}
                    | {(m, L, w) for m in ("logit_lens_surprise", "jlens_surprise", "jpp_surprise")
                       for L in (0, 2) for w in ("span", "after32")})
    assert len(scores) == len(keys) * len(items)
    _check_output_baselines(tmp_path, items, scores)
    cv = [json.loads(l) for l in (out / "cv_hits.jsonl").read_text().splitlines()]
    label = {i["item_id"]: i for i in items}
    assert cv and all(label[r["item_id"]]["label"] == 1 for r in cv)
    assert not any(label[r["item_id"]]["edit_type"] == "negation" for r in cv)
    assert {r["lens"] for r in cv} == {"jpp", "jlens", "logit_lens"}
    stamp = json.loads((out / "stamp.json").read_text())
    assert stamp["forward_path"] == FORWARD_PATH and stamp["layers"] == [0, 2]
    assert set(stamp["lenses"]) == {"jpp", "jlens", "logit_lens"} and len(stamp["lenses"]["jpp"]["sha256"]) == 64
    assert stamp["lenses"]["jpp"]["format"] == "BaseLens.save" and stamp["lenses"]["jpp"]["file_dtypes"] == ["float32"]
    import hashlib
    assert set(stamp["inputs"]) == {"questions", "answers", "labels", "pairs", "swaps", "data_config", "p_true_config",
                                    "jlens",
                                    "jpp_lens"}
    for v in stamp["inputs"].values():
        assert v["sha256"] == hashlib.sha256(Path(v["path"]).read_bytes()).hexdigest()
    assert stamp["end_of_turn"]["text"] == "<eos>" and stamp["end_of_turn"]["appended_after_answer"] is True
    c = stamp["counts"]
    assert c["answers_cut_at_max_new_tokens"] == 1 and c["natural_questions_without_answer"] == 1
    assert c["span_overlaps_gold_match"] == {"popqa": {"answers": 15, "overlap": 15}, "triviaqa": {"answers": 15, "overlap": 15}}
    assert c["after32_tokens"] == {k: [min(v), int(np.median(v)), max(v)] for k, v in after_sizes(items).items()}
    assert stamp["jpp_commit"] == JPP_COMMIT and stamp["model_commit"] is None and stamp["revision"] == "none"

    cfg = json.loads((ROOT / "configs/analysis.json").read_text())
    cfg.update(layers=[0, 2], jlens_layer=2)
    cfg["bootstrap"] = dict(cfg["bootstrap"], n=200)
    results = analysis.run(out, cfg)
    assert results["counts"]["dev/natural/popqa"]["items"] > 0


def test_capture_dry_run_tiny_with_stand_in_answers(tmp_path):
    synthetic_inputs(tmp_path)
    out = run("14_capture.py", "--tiny", "--dry-run", "--stand-in-answers", "--questions",
              tmp_path / "frozen/questions.jsonl", "--answers", tmp_path / "missing.jsonl", "--pairs",
              tmp_path / "pairs.jsonl", "--layers", "0,2", "--out", tmp_path / "cap")
    assert "stand-in answers" in out and "storage estimate" in out and "d_model 64" in out
    assert "free space on the --out filesystem" in out and "end-of-turn token '<eos>' appended" in out
    assert not (tmp_path / "cap").exists()


# ---------------------------------------------------------------- 14_capture preflight (before any model load)

@pytest.mark.parametrize("flag", ["--answers", "--labels", "--pairs", "--swaps", "--jpp-lens"])
def test_capture_preflight_missing_input(tmp_path, monkeypatch, flag):
    synthetic_inputs(tmp_path)
    with pytest.raises(SystemExit, match=f"missing input files: {flag} "):
        script_main("14_capture.py", *capture_args(tmp_path, **{flag: tmp_path / "nope.jsonl"}),
                    monkeypatch=monkeypatch, no_model=True)


def test_capture_dry_run_needs_answers_or_stand_in_flag(tmp_path, monkeypatch):
    synthetic_inputs(tmp_path)
    with pytest.raises(SystemExit, match="missing input files: --answers "):
        script_main("14_capture.py", "--dry-run", *capture_args(tmp_path, **{"--answers": tmp_path / "nope.jsonl"}),
                    monkeypatch=monkeypatch, no_model=True)
    with pytest.raises(SystemExit, match="--stand-in-answers is for --dry-run only"):
        script_main("14_capture.py", "--stand-in-answers", *capture_args(tmp_path), monkeypatch=monkeypatch,
                    no_model=True)


def _rewrite_jsonl(path: Path, fn) -> None:
    rows = [json.loads(l) for l in path.read_text().split("\n") if l.strip()]
    path.write_text("".join(json.dumps(r) + "\n" for r in fn(rows)))


def test_capture_preflight_labels_and_duplicates(tmp_path, monkeypatch):
    synthetic_inputs(tmp_path)
    labels = tmp_path / "labels.jsonl"
    orig = labels.read_text()
    _rewrite_jsonl(labels, lambda rows: [dict(r, state="needs_hand_check", label=None) if r["qid"] == "popqa:004"
                                         else r for r in rows if r["qid"] != "tqa:001"])
    with pytest.raises(SystemExit, match=r"2 natural-pool answers without a resolved label \(first: "
                                         r"popqa:004 \(needs_hand_check\), tqa:001 \(missing\)\)"):
        script_main("14_capture.py", *capture_args(tmp_path), monkeypatch=monkeypatch, no_model=True)
    labels.write_text(orig + orig.split("\n")[0] + "\n")
    with pytest.raises(SystemExit, match="duplicate qid in labels"):
        script_main("14_capture.py", *capture_args(tmp_path), monkeypatch=monkeypatch, no_model=True)
    labels.write_text(orig)
    answers = tmp_path / "answers.jsonl"
    answers.write_text(answers.read_text() + answers.read_text().split("\n")[0] + "\n")
    with pytest.raises(SystemExit, match="duplicate qid in answers"):
        script_main("14_capture.py", *capture_args(tmp_path), monkeypatch=monkeypatch, no_model=True)


def test_capture_preflight_refuses_answers_from_another_model(tmp_path, monkeypatch):
    synthetic_inputs(tmp_path)
    _rewrite_jsonl(tmp_path / "answers.jsonl", lambda rows: [dict(r, revision="abc") if r["qid"] == "popqa:002" else r
                                                            for r in rows])
    with pytest.raises(SystemExit, match=r"1 answers were generated by another model or revision than tiny@none "
                                         r"\(first: popqa:002\)"):
        script_main("14_capture.py", *capture_args(tmp_path), monkeypatch=monkeypatch, no_model=True)


def test_capture_preflight_validates_lens_target_block(tmp_path, monkeypatch):
    from workspace_lens.config import LensConfig
    from workspace_lens.lenses.jacobian_lens import JacobianLens

    synthetic_inputs(tmp_path)
    conf = LensConfig(hf_model_name="tiny", checkpoint_name="t", source_layers=[0, 2], d_model=64,
                      relative_end_transport_layer=-2)
    JacobianLens({0: torch.eye(64), 2: torch.eye(64)}, config=conf).save(str(tmp_path / "j.pt"))
    with pytest.raises(SystemExit, match="does not target the last block"):
        script_main("14_capture.py", *capture_args(tmp_path), "--jpp-lens", tmp_path / "j.pt", monkeypatch=monkeypatch,
                    no_model=True)


def test_capture_refuses_existing_outputs_without_overwrite(tmp_path, monkeypatch):
    synthetic_inputs(tmp_path)
    (tmp_path / "capture/features").mkdir(parents=True)
    (tmp_path / "capture/features/L0.npz").write_bytes(b"old")
    with pytest.raises(SystemExit, match="already holds capture outputs.*pass --overwrite"):
        script_main("14_capture.py", *capture_args(tmp_path), monkeypatch=monkeypatch, no_model=True)


# ---------------------------------------------------------------- real tokenizer dry runs

@pytest.mark.gemma_tokenizer
@pytest.mark.skipif(not os.environ.get("GEMMA_TOKENIZER_DIR"), reason="GEMMA_TOKENIZER_DIR not set")
def test_dry_run_real_tokenizer(tmp_path):
    qs = read_frozen(ROOT / "data/frozen/questions.jsonl")[:20]
    write_frozen(qs, tmp_path / "frozen")
    qpath = tmp_path / "frozen/questions.jsonl"
    out = run("10_generate_answers.py", "--dry-run", "--questions", qpath, "--out", tmp_path / "a.jsonl")
    assert "20 prompts" in out and "max prompt tokens" in out
    out = run("14_capture.py", "--dry-run", "--stand-in-answers", "--questions", qpath, "--answers",
              tmp_path / "none.jsonl", "--pairs", tmp_path / "none.jsonl", "--out", tmp_path / "cap")
    print(out)
    assert "stand-in answers" in out and "storage estimate" in out and "end-of-turn token '<turn|>' appended" in out
    assert "self-check prompts: " in out
    assert "layers 12" in out and "d_model 3840" in out and "free space on the --out filesystem" in out
    assert not (tmp_path / "a.jsonl").exists() and not (tmp_path / "cap").exists()


def test_run_dgx_guard():
    sh = ROOT / "scripts/run_dgx.sh"
    subprocess.run(["bash", "-n", str(sh)], check=True)
    text = sh.read_text()
    assert "docker ps --format" in text and "104857600" in text and "error-probes:gpu" in text
    assert os.access(sh, os.X_OK)


def _fake_docker(tmp_path, ps_status: int, ps_output: str = "") -> dict:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "docker.log"
    (bin_dir / "docker").write_text(
        "#!/usr/bin/env bash\n"
        f'echo "$*" >> "{log}"\n'
        f'if [[ "$1" == ps ]]; then printf "%s" "{ps_output}"; exit {ps_status}; fi\n'
        "exit 0\n")
    (bin_dir / "docker").chmod(0o755)
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 200000000 kB\nMemAvailable: 150000000 kB\n")
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", MEMINFO=str(meminfo))
    return {"env": env, "log": log}


def test_run_dgx_fails_closed_when_docker_ps_fails(tmp_path):
    fake = _fake_docker(tmp_path, ps_status=1)
    p = subprocess.run(["bash", str(ROOT / "scripts/run_dgx.sh"), "scripts/14_capture.py"], env=fake["env"],
                       capture_output=True, text=True)
    assert p.returncode != 0 and "docker ps failed" in p.stderr
    assert not any(l.startswith("run") for l in fake["log"].read_text().splitlines())


def test_run_dgx_refuses_while_a_container_runs(tmp_path):
    fake = _fake_docker(tmp_path, ps_status=0, ps_output="other")
    p = subprocess.run(["bash", str(ROOT / "scripts/run_dgx.sh"), "scripts/14_capture.py"], env=fake["env"],
                       capture_output=True, text=True)
    assert p.returncode != 0 and "another Docker container" in p.stderr


def test_run_dgx_runs_as_the_calling_user(tmp_path):
    fake = _fake_docker(tmp_path, ps_status=0)
    p = subprocess.run(["bash", str(ROOT / "scripts/run_dgx.sh"), "scripts/14_capture.py", "--dry-run"],
                       env=fake["env"], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    run_line = next(l for l in fake["log"].read_text().splitlines() if l.startswith("run"))
    assert f"--user {os.getuid()}:{os.getgid()}" in run_line
    assert run_line.endswith("python scripts/14_capture.py --dry-run")
