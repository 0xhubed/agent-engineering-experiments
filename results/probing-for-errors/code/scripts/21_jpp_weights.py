"""J++ expert weights and the readout check of the fitted lens (pre-registration, section 6).

Reads experts.pt (20_jpp_fit.py --stage merge) and the readout items. Grades the items on our model, leaves out
tasks with fewer than --min-items usable items, fits the expert weights on 20% of the rest (split seed 0, the
reference default) and reads three lenses out on the other 80%: J++, the pooled lens (the same fit without
experts) and the logit lens. Writes, under --out:

  jpp_lens.pt              the combined lens, fp32 (14_capture.py --jpp-lens)
  jpp_layer24.jlens.pt     its layer-24 matrix in the J-lens file format, for the Jacobian project's faithfulness check
  expert_weights.json, model_correctness.csv, ranks.csv, recall.csv
  stamp.json               counts per task, the item split, recall@10 (best rank over --layers, mean over the
                           kept tasks) and fit_shown_to_work: J++ above the logit lens on the held-out items
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from error_probes import jpp_items, runtime
from error_probes.lens_model import FORWARD_PATH


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    runtime.add_common_args(ap)
    ap.add_argument("--experts", required=True, type=Path)
    ap.add_argument("--data-dir", default=jpp_items.DATA_DIR, type=Path)
    ap.add_argument("--min-items", default=jpp_items.MIN_ITEMS, type=int)
    ap.add_argument("--export-layer", default=24, type=int)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    jpp_commit = runtime.check_jpp_commit()
    runtime.resolve(a)
    if not a.experts.is_file():
        sys.exit(f"missing input file: --experts {a.experts}")
    if a.dry_run:
        for slug, (n, ok) in jpp_items.scoreable_counts(runtime.load_tokenizer(a), a.data_dir).items():
            print(f"dry run: {slug}: {ok} of {n} items can be scored")
        return

    import torch
    from lens_evals.readout_evals.readout_eval_items import split_fitting_items
    from workspace_lens.config import LensConfig
    from workspace_lens.fitting.condense_experts import ExpertJacobians
    from workspace_lens.lenses.logit_lens import LogitLens
    from error_probes.jpp_patch import register_gemma4_unified
    from error_probes.lens_model import real_path_lens_model
    from error_probes.vendored.jpp_stages import evaluate, fit_weights

    t0 = time.time()
    experts = ExpertJacobians.load(str(a.experts))
    layers = experts.layers
    if a.export_layer not in layers:
        sys.exit(f"--export-layer {a.export_layer} is not among the experts' layers {layers}")
    register_gemma4_unified()
    hf_model, tok = runtime.load_model(a)
    lm = real_path_lens_model(hf_model, tok)
    a.out.mkdir(parents=True, exist_ok=True)

    items, counts = jpp_items.graded_items(lm, a.model, a.data_dir, a.out / "model_correctness.csv", a.min_items)
    if not items:
        sys.exit(f"no readout task has {a.min_items} usable items: {counts}")
    fit, held = split_fitting_items(items, seed=jpp_items.SPLIT_SEED)
    excluded = jpp_items.exclusions(lm, a.data_dir)
    weighting, lens = fit_weights(lm, experts, items, layers=layers, excluded_token_ids=excluded, cache_path=None,
                                  checkpoint_name="error_probes_jpp", hf_model_name=a.model,
                                  fitting_item_names=[i.name for i in fit])
    lens.save(str(a.out / "jpp_lens.pt"), dtype=torch.float32)
    weighting.save(a.out / "expert_weights.json")
    n_prompts = experts.config.num_prompts_trained_on
    torch.save({"J": {a.export_layer: lens.jacobians_L_dict_FN[a.export_layer].float().cpu()}, "n_prompts": n_prompts,
                "source_layers": [a.export_layer], "d_model": lm.d_model}, a.out / f"jpp_layer{a.export_layer}.jlens.pt")

    logit = LogitLens(source_layers=list(layers), config=LensConfig(
        hf_model_name=a.model, checkpoint_name="logit_lens", lens_type="logit", d_model=lm.d_model))
    lenses = {"jpp": lens, "pooled": experts.pooled_lens(checkpoint_name="pooled"), "logit_lens": logit}
    ranks, recall = evaluate(lm, lenses, held, layers=layers, excluded_token_ids=excluded)
    recall = jpp_items.with_kept_macro(recall)
    ranks.to_csv(a.out / "ranks.csv", index=False)
    recall.to_csv(a.out / "recall.csv", index=False)
    at10 = {name: jpp_items.recall_at(recall, name) for name in lenses}
    worked = at10["jpp"] > at10["logit_lens"]
    stamp = {"model_id": a.model, "revision": a.revision, "model_commit": a.model_commit, "dtype": a.dtype,
             "forward_path": FORWARD_PATH, "code_commit": runtime.code_commit(), "jpp_commit": jpp_commit,
             "experts": str(a.experts), "experts_sha256": hashlib.sha256(a.experts.read_bytes()).hexdigest(),
             "layers": layers, "num_prompts_trained_on": n_prompts, "tasks": counts, "min_items": a.min_items,
             "split_seed": jpp_items.SPLIT_SEED, "fit_items": [i.name for i in fit],
             "heldout_items": [i.name for i in held], "recall_at_10": at10, "fit_shown_to_work": worked,
             "seconds": round(time.time() - t0, 1), "created_at": runtime.now()}
    (a.out / "stamp.json").write_text(json.dumps(stamp, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for slug, c in counts.items():
        print(f"{slug}: {c['kept']} of {c['items']} items used{' (task left out)' if c['dropped'] else ''}")
    print("held-out recall@10: " + ", ".join(f"{n} {v:.3f}" for n, v in at10.items()))
    print(f"fit shown to work (J++ above the logit lens): {'yes' if worked else 'NO'}")


if __name__ == "__main__":
    main()
