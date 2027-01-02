"""Synthetic analysis inputs with a planted signal of known strength (spec section 8).

Writes the four inputs the GPU stages will write later: items.jsonl, features/L{layer}.npz,
scores.jsonl, cv_hits.jsonl. The probe signal enters the features at layer 4 only (both
windows): positives shift by `signal` along one fixed unit direction. `natural_signal`,
`planted_signal` and `swap_signal` (entity-swap pairs; default `planted_signal`) override it per
kind of item, so the fixture can reach every probe verdict and generalisation status (`p_true_signal` does
the same for the self-check baseline, natural and planted alike): e.g.
natural_signal=0 gives PLANTED ONLY, swap_signal=0 a FAILED generalisation check. `planted_after_signal`
(default: the item's strength) replaces the planted items' signal in the after32 window only: 0 is a probe
that recognises the edited words but finds nothing after them. Every surprise method
carries `baseline_signal` (weak). With signal=0 the features carry no label information.
Correct-value hits: the J++ lens at layer 4 sees the correct value more often than the
distractor in proportion to `signal`; everywhere else both hit at the same rate.
sampling_disagreement and llm_judge are left out, so the analysis reports them as absent.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SIGNAL_LAYER = 4
NATURAL_ERROR_RATE = 0.3
PAIR_RATE = {"entity_swap": 0.8, "number_change": 0.5, "negation": 0.6}  # per question
NUMBER_SOURCES = ("triviaqa",)  # number changes exist only in TriviaQA (spec section 5)
LAYERED = ("logit_lens_surprise", "jlens_surprise", "jpp_surprise")
LENSES = ("jpp", "jlens", "logit_lens")
BASE_HIT = 0.15


def _jsonl(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")


def _items(rng, n_questions):
    dev = set(rng.permutation(n_questions)[: round(0.6 * n_questions)].tolist())
    items = []
    for i in range(n_questions):
        qid = f"q{i:04d}"
        base = {"qid": qid, "source": "popqa" if i % 2 == 0 else "triviaqa", "split": "dev" if i in dev else "heldout"}
        items.append(dict(base, item_id=f"{qid}:natural", kind="natural", pair_id=None, edit_type=None,
                          label=int(rng.random() < NATURAL_ERROR_RATE)))
        for et, p in PAIR_RATE.items():
            if et == "number_change" and base["source"] not in NUMBER_SOURCES:
                continue
            if rng.random() < p:
                pid = f"{qid}:{et}"
                for kind, label in (("planted_error", 1), ("planted_neutral", 0)):
                    items.append(dict(base, item_id=f"{pid}:{kind.split('_')[1]}", kind=kind, pair_id=pid,
                                      edit_type=et, label=label))
    return items


def make_fixture(out_dir, n_questions=400, d=16, layers=(0, 4, 8), signal=2.0, baseline_signal=0.3, seed=1,
                 natural_signal=None, planted_signal=None, swap_signal=None, p_true_signal=None,
                 planted_after_signal=None) -> None:
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    (out / "features").mkdir(parents=True, exist_ok=True)
    direction = rng.normal(size=d)
    direction /= np.linalg.norm(direction)

    items = _items(rng, n_questions)
    _jsonl(out / "items.jsonl", items)
    ids = np.array([it["item_id"] for it in items])
    y = np.array([it["label"] for it in items], dtype=float)
    nat = signal if natural_signal is None else natural_signal
    plant = signal if planted_signal is None else planted_signal
    swap = plant if swap_signal is None else swap_signal
    strength = np.array([nat if it["kind"] == "natural" else swap if it["edit_type"] == "entity_swap" else plant
                         for it in items])
    after = strength if planted_after_signal is None else np.where([it["kind"] == "natural" for it in items],
                                                                   strength, planted_after_signal)

    for layer in layers:
        shift, after_shift = ((1.0 if layer == SIGNAL_LAYER else 0.0) * np.outer(s * y, direction)
                              for s in (strength, after))
        np.savez(out / "features" / f"L{layer}.npz", item_ids=ids,
                 span_mean=rng.normal(size=(len(items), d)) + shift,
                 after32_mean=rng.normal(size=(len(items), d)) + after_shift)

    keys = [("output_surprise", None, w) for w in ("span", "after32")]
    keys += [(m, layer, w) for m in LAYERED for layer in layers for w in ("span", "after32")]
    keys += [("output_max_entropy", None, w) for w in ("span", "after32", "answer")] + [("p_true", None, "answer")]
    keys += [("output_mean_entropy", None, w) for w in ("span", "after32", "answer")]
    scores = []
    for method, layer, window in keys:
        own = p_true_signal if method == "p_true" and p_true_signal is not None else baseline_signal
        s = rng.normal(size=len(items)) + own * y
        scores += [{"item_id": i, "method": method, "layer": layer, "window": window, "score": round(float(v), 6)}
                   for i, v in zip(ids.tolist(), s)]
    _jsonl(out / "scores.jsonl", scores)

    # error items with a canonical value: natural errors and planted errors except negation (no distractor)
    errs = [it["item_id"] for it in items if it["label"] == 1 and it["edit_type"] != "negation"]
    hits = []
    for lens in LENSES:
        for layer in layers:
            p_correct = BASE_HIT
            if lens == "jpp" and layer == SIGNAL_LAYER:
                p_correct = min(BASE_HIT + 0.15 * signal, 0.95)
            c = rng.random(len(errs)) < p_correct
            dh = rng.random(len(errs)) < BASE_HIT
            hits += [{"item_id": i, "lens": lens, "layer": layer, "correct_hit": bool(a), "distractor_hit": bool(b)}
                     for i, a, b in zip(errs, c, dh)]
    _jsonl(out / "cv_hits.jsonl", hits)
