"""The readout items the J++ expert weights are fitted and judged on (pre-registration, section 6).

The items and the grading are the reference code's; ours are the rule for small tasks and the mean over
the tasks that are left (the reference macro is NaN as soon as one of its five tasks is missing).
"""
from __future__ import annotations

from pathlib import Path

from error_probes.runtime import ROOT

DATA_DIR = ROOT / "data/jlens/evaluations"
MIN_ITEMS = 10  # a task with fewer usable items is left out
SPLIT_SEED = 0  # the reference default; 20% of each task is fitted on


def scoreable_counts(tokenizer, data_dir=DATA_DIR) -> dict[str, tuple[int, int]]:
    """Per task: items, and items with at least one intermediate that is a single token."""
    from lens_evals.readout_evals.readout_eval_items import MACRO_EVALS, item_candidate_token_ids, load_readout_eval_items

    out = {}
    for slug in MACRO_EVALS:
        items = load_readout_eval_items(str(data_dir), slugs=[slug])
        out[slug] = (len(items), sum(bool(item_candidate_token_ids(tokenizer, i)) for i in items))
    return out


def graded_items(lm, hf_model_name: str, data_dir, csv_path, min_items: int = MIN_ITEMS):
    """-> (items, counts per task). Grades every item on `lm` (one greedy step), writes the correctness file, and
    keeps the items the model got right (tasks that ask no question are kept whole) and that can be scored; then
    drops each task left with fewer than `min_items`."""
    from lens_evals.readout_evals.readout_eval_items import MACRO_EVALS, load_readout_eval_items, load_recipe_items
    from lens_evals.readout_evals.readout_evals import ReadoutEvalRunner

    runner = ReadoutEvalRunner(lm, {}, layers=[0])
    everything = load_readout_eval_items(str(data_dir), slugs=MACRO_EVALS)
    graded = runner.grade_model_correctness(everything, hf_model_name=hf_model_name)
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    graded.to_csv(csv_path, index=False)
    kept = runner.scoreable_items(load_recipe_items(data_dir=str(data_dir), correctness_csv=str(csv_path),
                                                    hf_model_name=hf_model_name))
    counts = {}
    for slug, (n, scoreable) in scoreable_counts(lm.tokenizer, data_dir).items():
        marks = graded.loc[graded["eval"] == slug, hf_model_name]
        usable = sum(i.eval_slug == slug for i in kept)
        dropped = usable < min_items
        counts[slug] = {"items": n, "scoreable": scoreable, "correct": None if marks.isna().all() else int(marks.sum()),
                        "kept": 0 if dropped else usable, "dropped": dropped}
    return [i for i in kept if not counts[i.eval_slug]["dropped"]], counts


def exclusions(lm, data_dir) -> list[int]:
    """The reference Readout Filtering list: ids without a letter or digit, except the candidates of any item."""
    from lens_evals.readout_evals.readout_eval_items import load_readout_eval_items, non_semantic_token_ids
    from workspace_lens.utils import vocab_size_of

    return non_semantic_token_ids(lm.tokenizer, vocab_size=vocab_size_of(lm), items=load_readout_eval_items(str(data_dir)))


def with_kept_macro(recall):
    """The reference recall table plus `macro_kept`: the unweighted mean over the tasks that are present."""
    import pandas as pd

    tasks = recall[recall["eval"] != "macro"]
    macro = tasks.groupby(["lens", "k", "weighting"], as_index=False)["pass_at_k"].mean().assign(eval="macro_kept")
    return pd.concat([recall, macro[list(recall.columns)]], ignore_index=True)


def recall_at(recall, lens: str, macro: str = "macro_kept", k: int = 10, weighting: str = "item") -> float:
    row = recall[(recall["eval"] == macro) & (recall["lens"] == lens) & (recall["k"] == k)
                 & (recall["weighting"] == weighting)]
    return float(row["pass_at_k"].iloc[0])
