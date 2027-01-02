"""Write outputs/swap_requests/batch_NN.jsonl (100 questions each) for swap/distractor generation."""
import json
from pathlib import Path

from error_probes.data import read_frozen
from error_probes.swaps import swap_questions

ROOT = Path(__file__).resolve().parent.parent
BATCH = 100


def main():
    qs = swap_questions(read_frozen(ROOT / "data/frozen/questions.jsonl"))
    out = ROOT / "outputs/swap_requests"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("batch_*.jsonl"):
        old.unlink()
    n_batches = 0
    for i in range(0, len(qs), BATCH):
        rows = [{"qid": q.qid, "question": q.question, "canonical": q.canonical, "answer_type": q.answer_type} for q in qs[i:i + BATCH]]
        (out / f"batch_{i // BATCH:02d}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        n_batches += 1
    print(f"{len(qs)} questions in {n_batches} batches -> {out}")


if __name__ == "__main__":
    main()
