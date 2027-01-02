"""The question set without its texts, and back (R39).

Neither dataset states a licence for its data, so the public repository holds ids and hashes only:

  export   data/frozen/questions.jsonl -> data/public/questions_index.jsonl: qid, source, pool, split and the
           SHA-256 of the question's frozen line. No question, answer or alias.
  rebuild  downloads the pinned source files, builds the question set again and writes it to
           data/frozen/questions.jsonl only if every line matches the index.
"""
import argparse
import json
import sys
from pathlib import Path

from error_probes.data import build_from_sources, frozen_index, index_mismatches, read_frozen, write_frozen

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("export", "rebuild"))
    ap.add_argument("--frozen", default=ROOT / "data/frozen", type=Path, help="directory of questions.jsonl")
    ap.add_argument("--index", default=ROOT / "data/public/questions_index.jsonl", type=Path)
    ap.add_argument("--raw", default=ROOT / "data/raw", type=Path, help="download directory")
    ap.add_argument("--config", default=ROOT / "configs/data.json", type=Path)
    a = ap.parse_args()
    if a.mode == "export":
        rows = frozen_index(read_frozen(a.frozen / "questions.jsonl"))
        a.index.parent.mkdir(parents=True, exist_ok=True)
        a.index.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        print(f"{len(rows)} ids and hashes -> {a.index}")
        return
    index = [json.loads(line) for line in a.index.read_text(encoding="utf-8").splitlines()]
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    questions = build_from_sources(cfg, a.raw)
    if bad := index_mismatches(questions, index):
        sys.exit(f"{len(bad)} questions differ from the index (first: {', '.join(bad[:5])}); nothing written")
    m = write_frozen(questions, a.frozen, cfg)
    print(f"{m['total']} questions match the index -> {a.frozen / 'questions.jsonl'} (SHA-256 {m['questions_sha256']})")


if __name__ == "__main__":
    main()
