"""GPU stage 3 (spec section 9): greedy answers to the frozen questions -> AnswerRecord JSONL.

Every frozen question is answered (natural, number and top-up pools: planted number changes are
built from the number pools' correct answers). One question per `hf_model.generate` call (greedy,
`max_new_tokens` from configs/generation.json), which runs the full model and so forwards through
`hf_model.model`, the real path. Throughput assumption (not measured): ~2-4 s per question on the
bf16 12B, so roughly 2-4 hours for ~3,800 questions. `--dry-run` builds every prompt and prints
counts and the longest prompt, tokenizer only.

Each record is appended to --out as soon as it is produced, with `n_new_tokens` (the answer's tokens, without
the stop token), `n_marker_tokens` (left out before it: a second thinking marker, answers.drop_marker) and
`stopped_at_eos` (generation ended on one of the generation config's EOS ids rather than at max_new_tokens). An
existing --out is an error unless --resume is given; --resume skips the qids already in it (same model,
revision, dtype and forward path, or it refuses). <out>.stamp.json lists the runs that wrote the file (code
commit, answers, answers with a marker, seconds). Before the pre-registration is frozen, questions of the frozen
set are refused (runtime.require_frozen).
"""
import argparse
import json
from dataclasses import asdict
import sys
import time
from collections import Counter
from pathlib import Path

from error_probes import answers, runtime
from error_probes.answers import INSTRUCTION, AnswerRecord, prompt_text, read_answers
from error_probes.data import read_frozen
from error_probes.lens_model import FORWARD_PATH

ROOT = runtime.ROOT


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    runtime.add_common_args(ap)
    ap.add_argument("--questions", default=ROOT / "data/frozen/questions.jsonl")
    ap.add_argument("--config", default=ROOT / "configs/generation.json")
    ap.add_argument("--out", default=ROOT / "outputs/answers.jsonl")
    ap.add_argument("--limit", type=int, default=None, help="first N questions (qid order)")
    ap.add_argument("--resume", action="store_true", help="continue an existing --out, skipping qids already in it")
    a = ap.parse_args()
    runtime.resolve(a)
    gen = json.loads(Path(a.config).read_text(encoding="utf-8"))
    if gen["instruction"] != INSTRUCTION or gen["do_sample"]:
        sys.exit("configs/generation.json disagrees with answers.INSTRUCTION or asks for sampling")
    questions = sorted(read_frozen(a.questions), key=lambda q: q.qid)[: a.limit]

    if a.dry_run:
        tok = runtime.load_tokenizer(a)
        lens = [len(tok(prompt_text(tok, q), add_special_tokens=False).input_ids) for q in questions]
        pools = Counter(f"{q.source}/{q.pool}/{q.split}" for q in questions)
        print(f"dry run ({a.model}): {len(questions)} prompts; max prompt tokens {max(lens)}, "
              f"mean {sum(lens) / len(lens):.1f}; max_new_tokens {gen['max_new_tokens']}")
        for k, v in sorted(pools.items()):
            print(f"  {k}: {v}")
        return

    if not a.tiny:
        runtime.require_frozen(q.qid for q in questions)
    out_path = Path(a.out)
    done: set[str] = set()
    if out_path.exists():
        if not a.resume:
            sys.exit(f"{out_path} exists; pass --resume to continue it")
        text = out_path.read_text(encoding="utf-8")
        if text and not text.endswith("\n"):
            sys.exit(f"{out_path}: the last line is incomplete; remove it and resume")
        try:
            prev = read_answers(out_path)
        except ValueError as e:
            sys.exit(f"{out_path}: {e}")
        other = [r.qid for r in prev if (r.model_id, r.revision, r.dtype, r.forward_path)
                 != (a.model, a.revision, a.dtype, FORWARD_PATH)]
        if other:
            sys.exit(f"{out_path}: {len(other)} records from another model/revision/dtype/forward path "
                     f"(first: {', '.join(other[:5])})")
        done = {r.qid for r in prev}
    todo = [q for q in questions if q.qid not in done]

    import torch

    hf_model, tok = runtime.load_model(a)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos = hf_model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [] if eos is None else [eos])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0, with_marker = time.time(), 0
    with out_path.open("a", encoding="utf-8") as f:
        for i, q in enumerate(todo):
            prompt = prompt_text(tok, q)
            enc = tok(prompt, add_special_tokens=False, return_tensors="pt").to(a.device)
            with torch.inference_mode():
                out = hf_model.generate(**enc, do_sample=False, max_new_tokens=gen["max_new_tokens"],
                                        pad_token_id=pad)
            new = out[0, enc["input_ids"].shape[1]:]
            stopped = bool(len(new)) and int(new[-1]) in eos
            body = new[:-1].tolist() if stopped else new.tolist()
            kept = answers.drop_marker(body, tok)
            with_marker += int(len(kept) != len(body))
            answer = tok.decode(kept, skip_special_tokens=True).strip()
            r = AnswerRecord(q.qid, prompt, answer, int(enc["input_ids"].shape[1]), a.model, a.revision, a.dtype,
                             FORWARD_PATH, n_new_tokens=len(kept), stopped_at_eos=stopped,
                             n_marker_tokens=len(body) - len(kept))
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
            f.flush()
            if (i + 1) % 100 == 0:
                print(f"answered {i + 1} / {len(todo)} ({time.time() - t0:.0f} s)", flush=True)
    stamp_path = out_path.with_suffix(".stamp.json")
    runs = json.loads(stamp_path.read_text(encoding="utf-8"))["runs"] if done and stamp_path.exists() else []
    runs.append({"answers": len(todo), "answers_with_marker": with_marker, "seconds": round(time.time() - t0, 1),
                 "code_commit": runtime.code_commit(), "model_id": a.model, "model_commit": a.model_commit,
                 "created_at": runtime.now()})
    stamp_path.write_text(json.dumps({"runs": runs}, indent=2) + "\n", encoding="utf-8")
    print(f"{len(todo)} answers -> {out_path} ({len(done)} already there; {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
