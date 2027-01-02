"""Validate data/frozen/triviaqa_swaps.jsonl against the frozen questions; non-zero exit on any problem."""
import sys
from pathlib import Path

from error_probes.data import read_frozen
from error_probes.swaps import read_swaps, swap_questions, validate

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    qs = swap_questions(read_frozen(ROOT / "data/frozen/questions.jsonl"))
    by_qid = {q.qid: q for q in qs}
    try:
        swaps = read_swaps(ROOT / "data/frozen/triviaqa_swaps.jsonl")
    except (OSError, ValueError, KeyError) as e:
        print(f"cannot read swaps: {e}")
        return 1
    missing = sorted(set(by_qid) - set(swaps))
    unexpected = sorted(set(swaps) - set(by_qid))
    failures = {}
    for qid, sv in sorted(swaps.items()):
        if qid in by_qid and (reasons := validate(sv, by_qid[qid])):
            failures[qid] = reasons
            print(f"{qid}: {', '.join(reasons)}")
    for qid in missing:
        print(f"{qid}: missing")
    for qid in unexpected:
        print(f"{qid}: unexpected")
    print(f"{len(swaps)} swaps, {len(failures)} invalid, {len(missing)} missing, {len(unexpected)} unexpected")
    return 1 if failures or missing or unexpected else 0


if __name__ == "__main__":
    sys.exit(main())
