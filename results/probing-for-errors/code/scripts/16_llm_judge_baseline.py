"""After capture: another model asked whether each answer is correct -> scores_llm_judge.jsonl (R37).

Same prompt and same two words as the self-check (configs/p_true.json), sent to a vLLM server with an
OpenAI-compatible API (configs/llm_judge.json names the model). One token is requested, thinking off; the
score is log P(No) - log P(Yes) from the returned top log-probabilities (baselines.judge_score). Every
captured item is scored, natural and planted. An item whose reply holds neither word among them gets no
score and is counted in stamp_llm_judge.json. Needs no GPU in this process.
"""
import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from error_probes import baselines, judge_client, runtime
from error_probes.answers import read_answers
from error_probes.data import read_frozen
from error_probes.edits import read_pairs

ROOT = runtime.ROOT
METHOD = "llm_judge"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", required=True, help="e.g. http://localhost:8000/v1")
    ap.add_argument("--capture", default=ROOT / "outputs/capture", type=Path)
    ap.add_argument("--questions", default=ROOT / "data/frozen/questions.jsonl", type=Path)
    ap.add_argument("--answers", default=ROOT / "outputs/answers.jsonl", type=Path)
    ap.add_argument("--pairs", default=ROOT / "outputs/pairs/pairs.jsonl", type=Path)
    ap.add_argument("--config", default=ROOT / "configs/llm_judge.json", type=Path)
    ap.add_argument("--p-true-config", default=ROOT / "configs/p_true.json", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    pt = json.loads(a.p_true_config.read_text(encoding="utf-8"))
    baselines.check_inputs(a.capture, questions=a.questions, answers=a.answers, pairs=a.pairs, p_true_config=a.p_true_config)
    items = baselines.read_items(a.capture)
    question = {q.qid: q.question for q in read_frozen(a.questions)}
    answer = baselines.answers_by_item(items, read_answers(a.answers), read_pairs(a.pairs))
    served = judge_client.check_server(a.base_url, cfg)

    def score(it):
        content = pt["prompt"].format(question=question[it["qid"]], answer=answer[it["item_id"]])
        r = judge_client.chat(a.base_url, cfg, content, logprobs=True, top_logprobs=cfg["top_logprobs"])
        tokens = (r.get("logprobs") or {}).get("content") or []
        if not tokens:
            raise SystemExit("the server returned no log-probabilities (check its speculative-decoding settings)")
        return baselines.judge_score(tokens[0]["top_logprobs"], pt["correct_word"], pt["wrong_word"])

    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        got = dict(zip((it["item_id"] for it in items), ex.map(score, items)))
    scores = {i: s for i, (s, _) in got.items() if s is not None}
    out = a.capture / f"scores_{METHOD}.jsonl"
    baselines.write_scores(out, METHOD, scores)
    stamp = {"config": cfg, "code_commit": runtime.code_commit(), "served": served, "items": len(items),
             "without_score": len(items) - len(scores), "one_word_missing": sum(n == 1 for _, n in got.values()),
             "p_true_config_sha256": hashlib.sha256(a.p_true_config.read_bytes()).hexdigest(),
             "seconds": round(time.time() - t0, 1)}
    (a.capture / f"stamp_{METHOD}.json").write_text(json.dumps(stamp, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{len(scores)} of {len(items)} items scored -> {out}")


if __name__ == "__main__":
    main()
