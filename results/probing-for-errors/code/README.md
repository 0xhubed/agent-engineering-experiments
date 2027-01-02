# The harness behind pre-registration 09

Snapshot of the code as frozen before the experiment (commit `152e39c8` of a private repository). It trains probes on the
activations of Gemma 4 12B-IT to detect wrong answers, and fits a J++ lens on the same model. Method: `docs/preregistration.md`,
the published text. `../changes-after-freeze.patch` holds the later changes, which concern the planted pairs only; the results in `..`
were made with them.

Six files of the frozen commit are not here. `../README.md` lists them; `../check_code.py` compares the rest with the checksums
published before the experiment. This README, `NOTICE`, `.gitignore`, `docs/preregistration.md` and `LICENSE-APACHE-2.0` are
not part of the checksums.

## Set up and test

    uv sync --extra cpu --extra dev
    uv run python scripts/04_public_data.py rebuild    # downloads PopQA and TriviaQA, writes data/frozen/questions.jsonl
    uv run python scripts/05_fit_prompts.py            # downloads WikiText-103, writes data/frozen/fit_prompts.json
    GEMMA_TOKENIZER_DIR=<folder with the tokenizer files of google/gemma-4-12B-it> \
      uv run pytest --ignore tests/test_runbook.py

Both scripts check what they write against a published hash. `tests/test_runbook.py` checks the commands in an internal
plan that is not published, so it is left out. Please do not commit the two data files: neither question dataset states a licence for
its texts.

## Stages

CPU stages run anywhere; GPU stages ran in the image of `docker/Dockerfile` through `scripts/run_dgx.sh`. Each script explains its
inputs and outputs in its first lines.

| # | Stage | Script |
|---|---|---|
| 1 | Question set, swap values, fit prompts | `01_freeze_data.py`, `02_export_swap_requests.py`, `03_validate_swaps.py`, `05_fit_prompts.py` |
| 2 | Answers (GPU) | `10_generate_answers.py` |
| 3 | Judge and hand check | `11_label.py` |
| 4 | Planted pairs and their approval | `17_neutral_names.py` (in the patch), `13_build_pairs.py`, `12_pair_approval.py` |
| 5 | J++ lens (GPU) | `20_jpp_fit.py`, `21_jpp_weights.py` |
| 6 | Activations, scores and lens readouts (GPU) | `14_capture.py` |
| 7 | Sampling (GPU) and LLM-judge baselines | `15_sampling_baseline.py`, `16_llm_judge_baseline.py` |
| 8 | Analysis, once | `30_analyse.py` |
