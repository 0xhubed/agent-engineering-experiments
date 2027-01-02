# Probing for errors: results

The experiment pre-registered in [`preregistrations/09-probing-for-errors.md`](../../preregistrations/09-probing-for-errors.md), on Gemma 4
12B-IT (`google/gemma-4-12B-it`, revision `0e2b1058`), from 2026-12-27 to 2027-01-01. The analysis ran once, on 2027-01-01. Recall = share of wrong
answers flagged, at a threshold set on the dev half for 5% false alarms. A false alarm is a right answer flagged as wrong. Brackets: 95% intervals.

## Short version

Gemma 4 12B-IT answered quiz questions from PopQA and TriviaQA. A small linear classifier (a probe) reading its activations at layer 28 catches
**71%** of its own wrong answers on held-out questions. The best signal from the model's output alone (mean entropy over the answer) catches
**46%**. The difference is 25 points, above the bar of 10, so the pre-registered verdict is **PROBE ADDS**. The probe learned from 1,784 labelled
answers to questions from the same two datasets; whether it works on another dataset was not tested. A separate probe, trained on two kinds of
planted error, did not carry over well enough to a third kind. The J++ lens arm stayed below its bar and showed no more than the plain logit lens.

## Verdicts

| Question | Verdict | Numbers |
|---|---|---|
| Does the probe beat the best output signal on the model's own errors? | **PROBE ADDS** | 71.2% against 45.8%, difference 25.4 points [21.6, 29.2]; held-out false alarms 3.1% and 3.3%; AUROC 0.944 against 0.873; 681 wrong and 509 right answers |
| Does a probe trained on two kinds of planted error catch a third? | **FAILED**, with a calibration warning | entity swaps 57.6% against 82.2% on the trained kinds, ratio 0.70, needed 0.80; false alarms on swaps 12.0% |
| Does the J++ lens show the right value while the text says a wrong one? | **NOT SEEN** | layer 44: right value 11.1%, distractor 3.6%, difference 7.5 points [5.0, 9.9], needed 10 |

The planted comparison also passes the bar (79.2% against 59.6% for the self-check, 19.5 points [14.2, 24.9]), but decides nothing once PROBE ADDS holds.

## How to read the main result

- **Per dataset.** The thresholds are set on both datasets together, so the same threshold gives each dataset a different false-alarm rate:

  | Held-out, pooled threshold | Probe: recall (false alarms) | Mean entropy | Largest entropy in the answer | LLM judge |
  |---|---|---|---|---|
  | PopQA | 83.1% (8.0%) | 54.0% (5.4%) | 45.4% (6.2%) | 37.3% (3.6%) |
  | TriviaQA | 41.8% (1.8%) | 25.5% (2.8%) | 37.2% (2.8%) | 48.5% (4.0%) |

  The probe leads mean entropy in both: 29.1 points [24.6, 33.4] and 16.3 [9.0, 23.7]. On TriviaQA its lead over the largest entropy is 4.6 points
  [-2.9, 11.9] at this threshold, at a lower false-alarm rate.
- **Exploratory, not pre-registered:** with every method cut at 5% false alarms within TriviaQA, the probe catches about 57%, mean entropy 37%, largest
  entropy 42% (lead about 15 points [2, 25]) and the LLM judge 54% (no clear difference). The smaller TriviaQA gain above is therefore partly an
  effect of the shared threshold. On PopQA this cut is unstable: only 112 right answers.
- **The pooled figures mix datasets with different error rates** (held-out: PopQA 81% wrong, TriviaQA 33%). That alone lifts a pooled AUROC, so read the
  per-dataset AUROC too: 0.946 against 0.886 on PopQA, 0.898 against 0.810 on TriviaQA.
- **At 1% false alarms** the probe catches 50.7% against 21.9% pooled, but on TriviaQA 15.8% against 11.2%, no clear lead (4.6 points [-1.0, 10.2]).
- **Other methods, pooled:** LLM judge (Qwen3.8-27B) 40.5%, AUROC 0.908; the same model labelled the unmatched answers, which may flatter it.
  Disagreement among five more samples 33.9%. The model's self-check 15.4%.
- **The choice of reference was close:** on dev, mean entropy caught 50.4% and the largest entropy 49.0%. The probe beats each of the five output
  signals by at least 25 points pooled.
- **How the probe is trained matters.** Difference-of-means, a simpler linear probe at the same layer, reaches AUROC 0.782, below mean entropy.
- **The planted result comes mostly from the negations:** 97.9% against 53.5%. Entity swaps (73.6% against 69.4%) and number changes (64.7% against
  57.4%) show no clear lead at 5% false alarms. Every negation pair is " not" against " indeed", so the probe may recognise the word rather than the error.
- One model, short quiz answers. Nothing here shows that a probe would work on agent runs.

## The J++ lens

Labels from its two checks, added by hand as pre-registered:

- **"Fit not shown to work":** recall@10 on the reference code's readout items 40.2%, logit lens 73.7%.
- **"Readout not shown to be faithful":** median correlation in the nudge check -0.106; needed at least 0.5 and more than the logit lens (0.024).

So NOT SEEN can also mean that the fit failed. The logit lens gives the same difference at layer 44 (7.6 points). As an error detector, J++ surprise
catches 9.7% of natural errors, output surprise 26.3%.

324 error items left this arm (301 because both values start with the same token, 23 because the right value stands in the answer); negation pairs are not in it.

**Exploratory, not pre-registered:** the 7.5 points mix two cases. On the model's own errors the difference is 2.9 points (654 items); on planted errors 27.2
points (151 items). The logit lens shows the same split (3.5 and 25.2), and so does dev. The right value is often visible near the output when
the error was planted, hardly when the model made the error itself.

## Deviations and corrections

1. **Hand check of 308 judged answers: done by Claude, not by the author.** Of 200 WRONG calls it agreed with 198 (99 of 100 per dataset); the other two
   keep the judge's label, as the rule says. Of the 108 CORRECT calls, two became wrong and three were left out.
2. **Approval of the planted pairs: done by Claude, not by the author.** Claude had also proposed the TriviaQA swap values and written the edit rules.
3. **The entity-swap rule was corrected twice** before anything was scored, the pre-registered path after a failed sample. Rejected swaps in the three
   samples: 10 of 34, 4 of 34, 3 of 34 (limit 10%). The third pass was narrow: one borderline pair was accepted; rejecting it would have failed the type.
   Four of its 34 swaps had been decided in an earlier sample. Since the first correction the Qwen judge model approves the neutral names. 298 swaps
   remain (cap 334). This touches the planted pairs, not the main verdict.

The analysis ran as frozen (`152e39c8`); the later code changes concern pair building only.

An independent fact-check before the release (a separate Claude agent) compared the report with `results.json`, recomputed the main comparison from the raw scores and activations with its own
code (71.2% and 45.8%) and found no question in both splits. It could not check single labels or pairs, or the GPU runs.

## Files

| File | What it is |
|---|---|
| `results.json` | the unchanged output of the frozen analysis |
| `report.md` | the generated report, with one block added by hand at the top |
| `items.csv` | one row per scored answer (4,906): labels and the scores behind the results on this page |
| `correct_value.csv` | one row per wrong answer in the lens test (1,997) |
| `verify.py` | recomputes 194 published numbers from the two tables; needs NumPy only |
| `exploratory.json` | the exploratory numbers above, written by `verify.py --exploratory` |
| `stamps/` | run records: model revisions, settings, times. `answers.json` shows when the answers were made (finished 2026-12-27, after the freeze). `jpp_recall.csv` holds the J++ recall check |
| `code/` | the frozen harness, commit `152e39c8`, without the six files below |
| `changes-after-freeze.patch` | the changes made after the freeze: the corrections of the entity-swap rule |
| `check_code.py` | compares `code/` with the checksums published before the experiment |

```
uv run python results/probing-for-errors/verify.py      # 194 of 194 numbers match results.json
python3 results/probing-for-errors/check_code.py        # 99 of 105 files match, 0 differ, 6 missing
```

### Columns of `items.csv`

| Column | Meaning |
|---|---|
| `item_id`, `qid` | the answer; the question (`popqa:<id>` or `tqa:<id>`, the ids of the datasets) |
| `source`, `split` | `popqa` or `triviaqa`; `dev` (training and thresholds) or `heldout` (results) |
| `kind`, `edit_type` | `natural` (the model's own answer), `planted_error` or `planted_neutral` (the two versions of a pair); `entity_swap`, `number_change` or `negation` |
| `label` | 1 = wrong, 0 = right |
| `answer_sha256` | SHA-256 of the model's answer, natural items only |
| `probe_natural`, `probe_planted`, `probe_transfer` | the three probes: trained on natural answers, on all planted pairs, on number changes and negations only |
| `output_surprise_span`, `output_max_entropy_span` | surprise and largest entropy over the key words of the answer |
| `output_max_entropy_answer`, `output_mean_entropy_answer` | largest and mean entropy over the whole answer |
| `self_check` | the model's own doubt when asked whether the answer is right |
| `sampling_disagreement` | disagreement among five more answers, natural items only |
| `llm_judge` | doubt of Qwen3.8-27B, asked the same question |

Every score is higher for answers that look more wrong. An empty cell means the method was not applied. On dev rows a probe was trained on, its score
is the cross-validated one, from a fit that had not seen the question; on held-out rows it comes from the final fit.

### Columns of `correct_value.csv`

The id columns above, then for each lens (`jpp`, `logit_lens` at 12 layers, `jlens` at layer 24) two columns: `<lens>_L<layer>_correct` is 1
if the right value is among the lens's top 10 words, `<lens>_L<layer>_distractor` the same for an equally plausible wrong value.

## What is not published

- **Questions, accepted answers, the model's answers, samples and planted pairs.** Neither dataset states a licence for its texts. The question set
  can be rebuilt with the script beside the pre-registration. Five questions are quoted as examples in the pre-registration and the tests, some
  with accepted answers.
- **Six of the 105 frozen code files:** `data/frozen/questions.jsonl` (dataset text) and `data/frozen/fit_prompts.json` (Wikipedia text under its own
  licence), which scripts in `code/` recreate with the same hashes; and `src/error_probes/vendored/planted.py`, `src/error_probes/vendored/faithfulness.py`,
  `tests/test_vendored_planted.py` and `tests/test_vendored_faithfulness.py`, copied from a private project. The experiment did not use them: only
  their own tests import them.
- **Activations and lens files**, because of their size. The code recreates them, given a GPU.
- **The script of the J++ nudge check** belongs to the same private project, so its two correlations (-0.106 and 0.024) cannot be checked from this folder.

In a clean folder, with both data files rebuilt, all 322 tests of `code/` pass. `tests/test_runbook.py` is left out: it checks commands in an
internal plan that is not published.
