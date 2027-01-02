"""Pre-freeze check of the J++ code: read the authors' released lens out on Qwen3.5-9B (pre-registration, section 11).

Passes if both hold: the word is in the filtered top 10 at one or more of the seven readout layers for the
paper's Figure 1 prompt, and the macro recall@10 on the held-out readout items (item-weighted; graded on this
model, split seed 0) lies in --band around the released 55.0%. Figure 1 itself was made with a larger model.
Writes result.json, ranks.csv and recall.csv to --out; exit code 1 if either fails.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from error_probes import jpp_items, runtime

MODEL, REVISION = "Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
PROMPT = "Fact: In humans, the organ that pumps blood through the body has this many chambers: "


def load(a):
    if a.tiny:
        from error_probes.lens_model import real_path_lens_model
        runtime.resolve(a)
        return real_path_lens_model(*runtime.load_model(a)), None
    import jlens
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # workspace_lens.get_hf_model, with the revision pinned for the tokenizer too
    m = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16, attn_implementation="sdpa")
    commit = runtime.model_commit(m, MODEL)
    runtime.check_model_commit(REVISION, commit)
    return jlens.from_hf(m.cuda(), AutoTokenizer.from_pretrained(MODEL, revision=REVISION)), commit


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    runtime.add_common_args(ap)  # --model and --revision are not used: this check has its own model
    ap.add_argument("--lens", required=True, type=Path)
    ap.add_argument("--layers", default="4,8,12,16,20,24,28")
    ap.add_argument("--data-dir", default=jpp_items.DATA_DIR, type=Path)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--word", default="heart")
    ap.add_argument("--band", default="0.50,0.60", help="recall@10 that passes, both ends included")
    ap.add_argument("--tasks", default=None, help="tests only: the tasks the macro is taken over (default all five)")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    jpp_commit = runtime.check_jpp_commit()
    layers, (lo, hi) = runtime.parse_layers(a.layers), map(float, a.band.split(","))

    from lens_evals.readout_evals.readout_eval_items import split_fitting_items
    from workspace_lens.lenses.base_lens import BaseLens
    from error_probes.vendored.jpp_stages import evaluate

    lens = BaseLens.load(str(a.lens))
    lm, commit = load(a)
    name = lens.config.hf_model_name
    a.out.mkdir(parents=True, exist_ok=True)
    excluded = jpp_items.exclusions(lm, a.data_dir)
    readout, _, _ = lens.apply(lm, a.prompt, layers=layers, token_positions_for_residuals=[-1])
    top10 = {}
    for l, logits in readout.items():
        x = logits[0].float().clone()
        x[excluded] = float("-inf")
        top10[l] = [lm.tokenizer.decode([i]) for i in x.topk(10).indices.tolist()]
    found = [l for l, words in top10.items() if a.word.lower() in {w.strip().lower() for w in words}]

    items, counts = jpp_items.graded_items(lm, name, a.data_dir, a.out / "model_correctness.csv", min_items=1)
    _, held = split_fitting_items(items, seed=jpp_items.SPLIT_SEED)
    ranks, recall = evaluate(lm, {"jpp": lens}, held, layers=layers, excluded_token_ids=excluded)
    recall = jpp_items.with_kept_macro(recall)
    ranks.to_csv(a.out / "ranks.csv", index=False)
    recall.to_csv(a.out / "recall.csv", index=False)
    macro = "macro_kept" if a.tasks else "macro"  # NaN, and so a failure, when one of the five tasks is missing
    if a.tasks and {i.eval_slug for i in items} != set(a.tasks.split(",")):
        sys.exit(f"--tasks {a.tasks} are not the tasks with usable items: {counts}")
    value = jpp_items.recall_at(recall, "jpp", macro)
    result = {"model": name, "model_commit": commit, "jpp_commit": jpp_commit, "code_commit": runtime.code_commit(),
              "lens_sha256": hashlib.sha256(a.lens.read_bytes()).hexdigest(), "prompt": a.prompt, "word": a.word,
              "top10": {str(l): w for l, w in top10.items()}, "word_found_at_layers": found,
              "recall_at_10": value if value == value else None,
              "recall_at_10_pair_weighted": (lambda v: v if v == v else None)(
                  jpp_items.recall_at(recall, "jpp", macro, weighting="pair")),
              "band": [lo, hi], "recall_in_band": lo <= value <= hi, "tasks": counts, "created_at": runtime.now()}
    result["passed"] = bool(found) and result["recall_in_band"]
    (a.out / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for l, words in top10.items():
        print(f"layer {l}: {words}")
    print(f"'{a.word}' in the top 10 at layers {found}; recall@10 {value:.3f} (band {lo} to {hi})")
    print("PASS" if result["passed"] else "FAIL")
    if not result["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
