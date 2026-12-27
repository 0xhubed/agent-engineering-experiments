"""Rebuild the frozen question set of pre-registration 09 from its public sources, and check it.

    uv run --no-project --with numpy --with pandas --with pyarrow --with huggingface_hub python rebuild_questions.py

Downloads the PopQA and TriviaQA files at the pinned revisions (configs/data.json), builds the set with the harness
code (question_set.py, an unchanged copy) and compares every question with its hash in questions_index.jsonl. Only if
all match, it writes questions.jsonl, the file whose SHA-256 the pre-registration names. Neither dataset states a
licence for its data, so the questions are not in this repository; please do not commit the output.
"""
import argparse
import json
import sys
from pathlib import Path

from question_set import build_from_sources, index_mismatches, write_frozen

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=HERE / "raw", type=Path, help="download directory")
    ap.add_argument("--out", default=HERE / "rebuilt", type=Path, help="directory for questions.jsonl")
    a = ap.parse_args()
    index = [json.loads(line) for line in (HERE / "questions_index.jsonl").read_text(encoding="utf-8").splitlines()]
    cfg = json.loads((HERE / "configs/data.json").read_text(encoding="utf-8"))
    questions = build_from_sources(cfg, a.raw)
    if bad := index_mismatches(questions, index):
        sys.exit(f"{len(bad)} questions differ from the index (first: {', '.join(bad[:5])}); nothing written")
    m = write_frozen(questions, a.out, cfg)
    print(f"{m['total']} questions match the index -> {a.out / 'questions.jsonl'} (SHA-256 {m['questions_sha256']})")


if __name__ == "__main__":
    main()
