"""Build planted pairs from frozen questions, answers and labels; writes pairs.jsonl and pair_counts.json."""
import argparse
import json
from pathlib import Path

from error_probes.answers import read_answers, read_labels
from error_probes.data import read_frozen
from error_probes.edits import build_all, write_pairs
from error_probes.swaps import read_swaps

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=ROOT / "data/frozen/questions.jsonl")
    ap.add_argument("--answers", default=ROOT / "outputs/answers.jsonl")
    ap.add_argument("--labels", default=ROOT / "outputs/labels.jsonl")
    ap.add_argument("--swaps", default=ROOT / "data/frozen/triviaqa_swaps.jsonl")
    ap.add_argument("--config", default=ROOT / "configs/data.json")
    ap.add_argument("--out", default=ROOT / "outputs/pairs")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    pairs, counts = build_all(
        read_frozen(a.questions), read_answers(a.answers), read_labels(a.labels), read_swaps(a.swaps), cfg)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_pairs(pairs, out / "pairs.jsonl")
    (out / "pair_counts.json").write_text(json.dumps(counts, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{len(pairs)} pairs -> {out}; built {counts['built']}")


if __name__ == "__main__":
    main()
