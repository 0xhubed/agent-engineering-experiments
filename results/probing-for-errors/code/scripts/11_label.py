"""Labels for the model's answers (pre-registration, section 4), in three steps.

  judge --base-url U   asks the judge about every natural-sample answer that no accepted answer matches; appends
                       each verdict to <out>/judge.jsonl and always continues an existing file. An unparseable
                       reply is asked for once more. Number-pool answers are not judged: only matched ones are used.
  review               writes <out>/review.html, the author's page: up to 200 WRONG calls and every CORRECT call in
                       one mixed list that does not say what the judge said; and <out>/review_items.jsonl
  finish --code CODE   reads the page's code and writes --labels and <out>/summary.json (label counts, agreement).
                       A decision on a WRONG call counts for the agreement only and never changes that label.
"""
import argparse
import hashlib
import json
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from error_probes import judge_client, review, runtime
from error_probes.answers import (apply_hand_check, apply_judge, hand_check_agreement, initial_label, judge_prompt,
                                  parse_judge, read_answers, review_list, write_labels)
from error_probes.data import read_frozen

ROOT = runtime.ROOT


def prompt_hash(cfg: dict, prompt: str) -> str:
    return hashlib.sha256(json.dumps([cfg["model"], cfg["revision"], prompt]).encode()).hexdigest()[:16]


def read_verdicts(path: Path, prompts: dict[str, str], cfg: dict) -> dict[str, dict]:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):
        sys.exit(f"{path}: the last line is incomplete; remove it and run again")
    out = {}
    for line in text.split("\n"):
        if line:
            r = json.loads(line)
            if r["qid"] in out:
                sys.exit(f"{path}: duplicate qid {r['qid']}")
            if r["qid"] not in prompts or r["prompt_sha256"] != prompt_hash(cfg, prompts[r["qid"]]):
                sys.exit(f"{path}: the verdict on {r['qid']} is for another answer, prompt or judge")
            out[r["qid"]] = r
    return out


def judge(a, cfg, prompts) -> None:
    path = a.out / "judge.jsonl"
    done = read_verdicts(path, prompts, cfg)
    todo = [q for q in sorted(prompts) if q not in done]
    served = judge_client.check_server(a.base_url, cfg)
    a.out.mkdir(parents=True, exist_ok=True)
    lock, t0 = threading.Lock(), time.time()

    def ask(qid):
        replies = []
        while True:
            replies.append(judge_client.chat(a.base_url, cfg, prompts[qid])["message"]["content"] or "")
            verdict = parse_judge(replies[-1])
            if verdict != "UNPARSEABLE" or len(replies) > cfg["retries_on_unparseable"]:
                break
        row = {"qid": qid, "replies": replies, "verdict": verdict, "prompt_sha256": prompt_hash(cfg, prompts[qid])}
        with lock:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()

    with path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(a.workers) as ex:
        jobs = [ex.submit(ask, q) for q in todo]
        try:
            for i, j in enumerate(as_completed(jobs)):
                j.result()
                if (i + 1) % 200 == 0:
                    print(f"judged {i + 1} / {len(todo)} ({time.time() - t0:.0f} s)", flush=True)
        except BaseException:
            ex.shutdown(cancel_futures=True)  # the answers on the way are still written
            raise
    stamp = {"config": cfg, "served": served, "code_commit": runtime.code_commit(), "asked_now": len(todo),
             "seconds": round(time.time() - t0, 1), "created_at": runtime.now()}
    (a.out / "judge.stamp.json").write_text(json.dumps(stamp, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    n = Counter(r["verdict"] for r in read_verdicts(path, prompts, cfg).values())
    print(f"{len(todo)} answers judged now, {len(done)} before: {dict(sorted(n.items()))}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("judge", "review", "finish"))
    ap.add_argument("--questions", default=ROOT / "data/frozen/questions.jsonl", type=Path)
    ap.add_argument("--answers", default=ROOT / "outputs/answers.jsonl", type=Path)
    ap.add_argument("--config", default=ROOT / "configs/judge.json", type=Path)
    ap.add_argument("--out", default=ROOT / "outputs/labels", type=Path)
    ap.add_argument("--labels", default=ROOT / "outputs/labels.jsonl", type=Path)
    ap.add_argument("--base-url", help="judge: e.g. http://hubed-dgx:8000/v1")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--code", help="finish: the code from the page")
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    questions = {q.qid: q for q in read_frozen(a.questions)}
    answers = {r.qid: r.answer_text for r in read_answers(a.answers)}
    if missing := [q for q in answers if q not in questions]:
        sys.exit(f"{len(missing)} answers to questions that are not in {a.questions} (first: {missing[0]})")
    if open_ := sorted(set(questions) - set(answers)):
        sys.exit(f"{len(open_)} questions without an answer in {a.answers} (first: {', '.join(open_[:3])}); fetch the "
                 "finished file")
    first = {qid: initial_label(text, questions[qid]) for qid, text in answers.items()}
    prompts = {qid: judge_prompt(questions[qid], answers[qid], cfg) for qid, label in first.items()
               if label is None and questions[qid].pool == "natural"}
    if a.mode == "judge":
        if not a.base_url:
            sys.exit("--base-url is required for judge")
        judge(a, cfg, prompts)
        return

    verdicts = read_verdicts(a.out / "judge.jsonl", prompts, cfg)
    if open_ := sorted(set(prompts) - set(verdicts)):
        sys.exit(f"{len(open_)} natural answers without a verdict (first: {', '.join(open_[:3])}); run judge again")
    labels = {qid: label for qid, label in first.items() if label is not None}
    labels.update({qid: apply_judge(r["verdict"]) for qid, r in verdicts.items()})
    ids = review_list(list(questions.values()), labels, cfg["hand_check_wrong_per_source"], cfg["hand_check_seed"])
    rows = [{"id": q, "question": questions[q].question, "aliases": list(questions[q].aliases), "answer": answers[q]}
            for q in ids]
    if a.mode == "review":
        review.write_rows(rows, a.out / "review_items.jsonl")
        (a.out / "review.html").write_text(review.page("labels", rows), encoding="utf-8")
        print(f"{len(rows)} answers to check -> {a.out / 'review.html'}")
        return

    if not a.code:
        sys.exit("--code is required for finish")
    try:
        decisions = dict(zip(ids, review.decode("labels", rows, a.code)))
    except ValueError as e:
        sys.exit(str(e))
    if still := sum(d is None for d in decisions.values()):
        sys.exit(f"{still} of {len(ids)} answers are still open")
    sampled = [q for q in ids if labels[q].state == "wrong_judged"]
    agreement = {s: hand_check_agreement([decisions[q] for q in sampled if s in (questions[q].source, "pooled")])
                 for s in ("popqa", "triviaqa", "pooled")}
    called_correct = [q for q in ids if labels[q].state == "needs_hand_check"]
    labels.update({q: apply_hand_check(decisions[q]) for q in called_correct})
    states: dict[str, Counter] = {}
    for qid in answers:
        q = questions[qid]
        states.setdefault(f"{q.source}/{q.pool}", Counter())[labels[qid].state if qid in labels else "not_matched"] += 1
    write_labels(dict(sorted(labels.items())), a.labels)
    summary = {"states": {k: dict(sorted(v.items())) for k, v in sorted(states.items())}, "agreement": agreement,
               "judge_verdicts": dict(Counter(r["verdict"] for r in verdicts.values())),
               "judge_unparseable": sum(r["verdict"] == "UNPARSEABLE" for r in verdicts.values()),
               "checked": {"wrong_calls": len(sampled), "correct_calls": len(called_correct)}, "code": a.code.strip(),
               "answers_sha256": hashlib.sha256(a.answers.read_bytes()).hexdigest(),
               "labels_sha256": hashlib.sha256(a.labels.read_bytes()).hexdigest(),
               "code_commit": runtime.code_commit(), "created_at": runtime.now()}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{len(labels)} labels -> {a.labels}")
    for k, v in summary["states"].items():
        print(f"  {k}: {v}")
    print(f"agreement with the judge's WRONG: {agreement}")


if __name__ == "__main__":
    main()
