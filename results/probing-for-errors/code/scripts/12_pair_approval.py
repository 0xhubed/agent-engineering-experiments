"""The author's approval of 100 planted pairs before anything is scored (pre-registration, section 5).

  show                 draws the sample (edits.approval_sample) and writes, beside --pairs, approval_items.jsonl and
                       approval.html, the page to check it on
  finish --code CODE   reads the page's code and writes approval.json: per type shown, rejected, rate, and whether
                       at most 10% were rejected. Exit code 1 if a type fails: correct its rule, build the pairs
                       again, show a new sample. 14_capture.py refuses pairs without a passed approval.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from error_probes import review, runtime
from error_probes.data import read_frozen
from error_probes.edits import APPROVAL_SAMPLE, approval_sample, read_pairs

ROOT = runtime.ROOT
MAX_REJECTED = 0.10


def cut(text: str, span) -> list[str]:
    return [text[:span[0]], text[span[0]:span[1]], text[span[1]:]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("show", "finish"))
    ap.add_argument("--pairs", default=ROOT / "outputs/pairs/pairs.jsonl", type=Path)
    ap.add_argument("--questions", default=ROOT / "data/frozen/questions.jsonl", type=Path)
    ap.add_argument("--config", default=ROOT / "configs/data.json", type=Path)
    ap.add_argument("--code", help="finish: the code from the page")
    a = ap.parse_args()
    seed = json.loads(a.config.read_text(encoding="utf-8"))["seed"]
    question = {q.qid: q.question for q in read_frozen(a.questions)}
    sample = approval_sample(read_pairs(a.pairs), seed)
    rows = [{"id": p.pair_id, "question": question[p.qid], "error": cut(p.error_answer, p.error_span),
             "neutral": cut(p.neutral_answer, p.neutral_span)} for p in sample]
    out = a.pairs.parent
    if a.mode == "show":
        review.write_rows(rows, out / "approval_items.jsonl")
        (out / "approval.html").write_text(review.page("pairs", rows), encoding="utf-8")
        print(f"{len(rows)} pairs to check -> {out / 'approval.html'}")
        return
    if not a.code:
        sys.exit("--code is required for finish")
    try:
        decisions = review.decode("pairs", rows, a.code)
    except ValueError as e:
        sys.exit(str(e))
    if still := sum(d is None for d in decisions):
        sys.exit(f"{still} of {len(rows)} pairs are still open")
    types = {}
    for t in APPROVAL_SAMPLE:
        d = [x for p, x in zip(sample, decisions) if p.edit_type == t]
        if d:
            rejected = d.count("reject")
            types[t] = {"shown": len(d), "rejected": rejected, "rate": rejected / len(d),
                        "passed": rejected <= MAX_REJECTED * len(d) + 1e-9}
    result = {"types": types, "passed": all(v["passed"] for v in types.values()),
              "rejected_pairs": [p.pair_id for p, x in zip(sample, decisions) if x == "reject"], "code": a.code.strip(),
              "pairs_sha256": hashlib.sha256(a.pairs.read_bytes()).hexdigest(), "created_at": runtime.now()}
    (out / "approval.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for t, v in types.items():
        print(f"{t}: {v['rejected']} of {v['shown']} rejected ({v['rate']:.1%}){'' if v['passed'] else ' - MORE THAN 10%'}")
    if not result["passed"]:
        sys.exit("not approved: correct the rule of the failed type, build the pairs again and show a new sample")
    print("approved")


if __name__ == "__main__":
    main()
