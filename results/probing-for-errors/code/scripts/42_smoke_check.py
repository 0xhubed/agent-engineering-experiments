"""Checks a finished smoke run (pre-registration, section 11): every stage on the 12 hand-written questions.

  42_smoke_check.py outputs/smoke

prints one PASS or FAIL line per check and, from the stamps, the seconds each stage needs per answer or item and
what that means for the full run. Exit code 1 if a check fails. Reads files only: no model, no GPU.
"""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from error_probes import analysis, runtime
from error_probes.data import read_frozen
from error_probes.edits import APPROVAL_SAMPLE

FULL = {"answers": 3824, "labelling judge": 3000, "capture": 5000, "sampling": 3000, "judge baseline": 5000}


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


class Run:
    def __init__(self, d: Path, questions, layers, jlens_layer, model_commit, tiny):
        self.d, self.questions, self.layers, self.jlens_layer = d, questions, layers, jlens_layer
        self.model_commit, self.tiny = model_commit, tiny

    def stamp(self, name):
        return json.loads((self.d / name).read_text(encoding="utf-8"))

    def files(self):
        need = ["answers.jsonl", "answers.stamp.json", "labels/judge.jsonl", "labels/judge.stamp.json", "labels/summary.json",
                "labels.jsonl", "pairs/pairs.jsonl", "pairs/approval.json", "jpp/experts/experts.pt", "jpp/experts/stamp.json",
                "jpp/lens/jpp_lens.pt", f"jpp/lens/jpp_layer{self.jlens_layer}.jlens.pt", "jpp/lens/recall.csv",
                "jpp/lens/stamp.json", "samples.jsonl", "capture/items.jsonl", "capture/scores.jsonl", "capture/cv_hits.jsonl",
                "capture/stamp.json", "capture/scores_sampling_disagreement.jsonl", "capture/stamp_sampling_disagreement.json",
                "capture/scores_llm_judge.jsonl", "capture/stamp_llm_judge.json"]
        bad = [n for n in need if not (self.d / n).is_file() or not (self.d / n).stat().st_size]
        return not bad, f"missing or empty: {', '.join(bad)}" if bad else f"{len(need)} there"

    def model(self):
        got = {r["model_commit"] for r in self.stamp("answers.stamp.json")["runs"]}
        got |= {self.stamp(n)["model_commit"] for n in ("jpp/lens/stamp.json", "capture/stamp.json",
                                                        "capture/stamp_sampling_disagreement.json")}
        return got == {self.model_commit}, f"{sorted(map(str, got))}"

    def jpp(self):
        got = {self.stamp(n)["jpp_commit"] for n in ("jpp/experts/stamp.json", "jpp/lens/stamp.json", "capture/stamp.json")}
        return got == {runtime.JPP_COMMIT}, f"{sorted(map(str, got))}"

    def code(self):
        got = {r["code_commit"] for r in self.stamp("answers.stamp.json")["runs"]}
        got |= {self.stamp(n)["code_commit"] for n in (
            "labels/judge.stamp.json", "labels/summary.json", "jpp/lens/stamp.json", "capture/stamp.json",
            "capture/stamp_sampling_disagreement.json", "capture/stamp_llm_judge.json")}
        here = runtime.code_commit()
        clean = self.tiny or re.fullmatch(r"[0-9a-f]{40}", here) is not None
        return got == {here} and clean, f"{sorted(got)}; this checkout {here}"

    def every_answer(self):
        """Nothing lost on the way: every question answered, every natural answer and every pair captured."""
        items, c = rows(self.d / "capture/items.jsonl"), self.stamp("capture/stamp.json")["counts"]
        lost = {"questions without an answer": len({q.qid for q in self.questions} ^ {r["qid"] for r in rows(self.d / "answers.jsonl")}),
                "natural answers not captured": len({q.qid for q in self.questions if q.pool == "natural"}
                                                    ^ {r["qid"] for r in items if r["kind"] == "natural"}),
                "pairs not captured": len({r["pair_id"] for r in rows(self.d / "pairs/pairs.jsonl")}
                                          ^ {r["pair_id"] for r in items if r["kind"] != "natural"}),
                "skipped for want of a label or span": sum(c["natural_skipped"].values()),
                "not located": sum(c["locate_skipped"].values()),
                "natural questions without an answer": c["natural_questions_without_answer"]}
        return not any(lost.values()), ", ".join(f"{v} {k}" for k, v in lost.items() if v) or (
            f"{len(self.questions)} questions, {len(items)} items")

    def correct_value(self):
        """Hits for every error item in the arm, at every layer of every lens."""
        items = rows(self.d / "capture/items.jsonl")
        skipped = self.stamp("capture/stamp.json")["counts"]["cv_skipped"]
        errors = {r["item_id"] for r in items if r["label"] == 1 and r["edit_type"] != "negation"}
        want = {(m, l) for m in ("logit_lens", "jpp") for l in self.layers} | {("jlens", self.jlens_layer)}
        got: dict[tuple, Counter] = {}
        for r in rows(self.d / "capture/cv_hits.jsonl"):
            got.setdefault((r["lens"], r["layer"]), Counter())[r["item_id"]] += 1
        n = len(errors) - sum(skipped.values())
        ok = (n > 0 and set(got) == want and "no_distractor" not in skipped
              and all(len(c) == n and max(c.values()) == 1 and set(c) <= errors for c in got.values()))
        return ok, f"{n} of {len(errors)} error items in the arm, left out {skipped}; {len(got)} of {len(want)} lens layers"

    def same_files(self):
        """Capture read the files that lie here, the fitted J++ lens among them."""
        inputs = self.stamp("capture/stamp.json")["inputs"]
        here = {"answers": "answers.jsonl", "labels": "labels.jsonl", "pairs": "pairs/pairs.jsonl", "jpp_lens": "jpp/lens/jpp_lens.pt"}
        bad = [k for k, f in here.items() if inputs[k]["sha256"] != hashlib.sha256((self.d / f).read_bytes()).hexdigest()]
        return not bad, f"capture read other {', '.join(bad)}" if bad else ", ".join(here)

    def end_of_turn(self):
        e = self.stamp("capture/stamp.json")["end_of_turn"]
        return e["in_generation_eos_ids"] is True, f"{e['text']!r} (id {e['id']}), generation stops at {e['generation_eos_ids']}"

    def finite(self):
        bad = []
        for f in sorted((self.d / "capture/features").glob("*.npz")):
            z = np.load(f)
            bad += [f"{f.name}:{w}" for w in analysis.WINDOWS.values() if not np.isfinite(z[w]).all()]
        for f in sorted((self.d / "capture").glob("scores*.jsonl")):
            bad += [f.name] if any(not np.isfinite(r["score"]) for r in rows(f)) else []
        return not bad, f"not finite: {', '.join(bad)}" if bad else "features and scores"

    def layer_files(self):
        items = {r["item_id"] for r in rows(self.d / "capture/items.jsonl")}
        bad = []
        for l in self.layers:
            f = self.d / f"capture/features/L{l}.npz"
            if not f.is_file():
                bad.append(f"no {f.name}")
                continue
            z = np.load(f)
            if sorted(z["item_ids"].tolist()) != sorted(items) or any(len(z[w]) != len(items) for w in analysis.WINDOWS.values()):
                bad.append(f"{f.name} does not hold every item")
        return not bad, "; ".join(bad) if bad else f"{len(self.layers)} layers, {len(items)} items each"

    def scores(self):
        kind = {r["item_id"]: r["kind"] for r in rows(self.d / "capture/items.jsonl")}
        got: dict[tuple, Counter] = {}
        for f in sorted((self.d / "capture").glob("scores*.jsonl")):
            for r in rows(f):
                got.setdefault((r["method"], r["layer"], r["window"]), Counter())[r["item_id"]] += 1
        both = ("span", "after32")
        want = {(m, None, w) for m in ("output_max_entropy", "output_mean_entropy") for w in (*both, "answer")}
        want |= {("output_surprise", None, w) for w in both} | {("p_true", None, "answer"), ("llm_judge", None, "answer"),
                                                                ("sampling_disagreement", None, "answer")}
        want |= {(f"{m}_surprise", l, w) for m in ("logit_lens", "jpp") for l in self.layers for w in both}
        want |= {("jlens_surprise", self.jlens_layer, w) for w in both}
        bad = []
        for key in sorted(want, key=str):
            ids = {i for i, k in kind.items() if key[0] != "sampling_disagreement" or k == "natural"}
            c = got.get(key, Counter())
            if set(c) != ids or max(c.values(), default=0) > 1:
                bad.append(f"{key}: {len(ids & set(c))} of {len(ids)} items")
        return not bad, "; ".join(bad[:5]) if bad else f"{len(want)} methods, layers and windows, every item once"

    def token_counts(self):
        r = self.stamp("capture/stamp.json")["counts"]["retokenised_answer_length"]
        return r["differs"] == 0 and r["unknown"] == 0, f"{r}"

    def judge_logprobs(self):
        s = self.stamp("capture/stamp_llm_judge.json")
        values = {r["score"] for r in rows(self.d / "capture/scores_llm_judge.jsonl")}
        return s["without_score"] == 0 and len(values) > 1, (
            f"{s['without_score']} items without a score, {s['one_word_missing']} with one word outside the top 20, "
            f"{len(values)} different values")

    def judge_replies(self):
        s = self.stamp("labels/summary.json")
        return s["judge_unparseable"] == 0 and bool(s["judge_verdicts"]), f"{s['judge_verdicts']}"

    def both_labels(self):
        c = Counter(r["label"] for r in rows(self.d / "capture/items.jsonl") if r["kind"] == "natural")
        return bool(c[0] and c[1]), f"{c[0]} right, {c[1]} wrong"

    def pairs(self):
        c = Counter(r["edit_type"] for r in rows(self.d / "capture/items.jsonl") if r["kind"] != "natural")
        return all(c[t] for t in APPROVAL_SAMPLE), f"{ {t: c[t] // 2 for t in APPROVAL_SAMPLE} }"

    def times(self):
        """(stage, seconds, answers or items)."""
        runs = self.stamp("answers.stamp.json")["runs"]
        yield "answers", sum(r["seconds"] for r in runs), sum(r["answers"] for r in runs)
        s = self.stamp("labels/judge.stamp.json")
        yield "labelling judge", s["seconds"], s["asked_now"]
        s = self.stamp("capture/stamp.json")
        yield "capture", s["seconds"], sum(s["items"].values())
        s = self.stamp("capture/stamp_sampling_disagreement.json")
        yield "sampling", s["seconds"], s["sampled_now"]
        s = self.stamp("capture/stamp_llm_judge.json")
        yield "judge baseline", s["seconds"], s["items"]


CHECKS = [("files", Run.files), ("model commit", Run.model), ("J++ commit", Run.jpp), ("code commit", Run.code),
          ("same files", Run.same_files), ("every answer", Run.every_answer), ("correct value", Run.correct_value),
          ("end-of-turn token", Run.end_of_turn), ("finite numbers", Run.finite), ("layers", Run.layer_files),
          ("scores", Run.scores), ("token counts", Run.token_counts), ("judge log-probabilities", Run.judge_logprobs),
          ("judge replies", Run.judge_replies), ("both labels", Run.both_labels), ("planted pairs", Run.pairs)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cfg = json.loads((runtime.ROOT / "configs/analysis.json").read_text(encoding="utf-8"))
    ap.add_argument("dir", type=Path)
    ap.add_argument("--questions", default=runtime.ROOT / "data/smoke/questions.jsonl", type=Path)
    ap.add_argument("--layers", default=",".join(map(str, cfg["layers"])))
    ap.add_argument("--jlens-layer", type=int, default=cfg["jlens_layer"])
    ap.add_argument("--tiny", action="store_true", help="tests: outputs of the tiny model, code not committed")
    a = ap.parse_args()
    run = Run(a.dir, read_frozen(a.questions), runtime.parse_layers(a.layers), a.jlens_layer, None if a.tiny else runtime.model_pin()["revision"], a.tiny)
    failed = 0
    for name, fn in CHECKS:
        try:
            ok, detail = fn(run)
        except (OSError, KeyError, ValueError, TypeError) as e:  # a broken file fails its own line, not the others
            ok, detail = False, f"{type(e).__name__}: {e}"
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    try:
        for stage, seconds, n in run.times():
            if n:
                each = seconds / n
                print(f"TIME  {stage}: {each:.2f} s each, {each * FULL[stage] / 3600:.1f} h for {FULL[stage]}")
    except (OSError, KeyError, ValueError) as e:
        print(f"TIME  not available: {type(e).__name__}: {e}")
    if failed:
        sys.exit(f"{failed} of {len(CHECKS)} checks failed")
    print("smoke run complete")


if __name__ == "__main__":
    main()
