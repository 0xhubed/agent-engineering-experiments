"""Recompute the published numbers from the two tables in this folder.

    python verify.py                 every headline number against results.json; exit 1 on a difference
    python verify.py --exploratory   write exploratory.json (not pre-registered)

Needs NumPy only. A higher score always means "more likely wrong". The threshold of a method is the
smallest score among the right answers of the dev half at which at most 5% of them are flagged; it is
then applied unchanged to the held-out half. An answer is flagged when its score is at or above it.
Intervals: 10,000 resamples of whole questions, seed 8, as in the pre-registration.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RATE = 0.05
N_BOOT, SEED = 10_000, 8
SOURCES = ("popqa", "triviaqa")
TRAINED_KINDS = ("number_change", "negation")
# column of items.csv -> (method, window) in results.json
OUTPUT_SIGNALS = {
    "output_surprise_span": ("output_surprise", "span"),
    "output_max_entropy_span": ("output_max_entropy", "span"),
    "output_max_entropy_answer": ("output_max_entropy", "answer"),
    "output_mean_entropy_answer": ("output_mean_entropy", "answer"),
    "self_check": ("p_true", "answer"),
    "llm_judge": ("llm_judge", "answer"),
}
NATURAL_ONLY = {"sampling_disagreement": ("sampling_disagreement", "answer")}
GROUPS = {  # comparison -> (kinds of item, probe column, output signals)
    "natural": (("natural",), "probe_natural", {**OUTPUT_SIGNALS, **NATURAL_ONLY}),
    "planted": (("planted_error", "planted_neutral"), "probe_planted", OUTPUT_SIGNALS),
}
TEXT = ("item_id", "qid", "source", "split", "kind", "edit_type", "answer_sha256")


def read(path) -> dict[str, np.ndarray]:
    """A CSV as columns; every column but the ids is a number, empty cells are NaN."""
    with Path(path).open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return {c: np.array([r[c] for r in rows]) if c in TEXT else np.array([float(r[c] or "nan") for r in rows]) for c in rows[0]}


def threshold(right_scores: np.ndarray, rate: float = RATE) -> float:
    for t in np.unique(right_scores):
        if np.mean(right_scores >= t) <= rate:
            return float(t)
    return float(np.nextafter(right_scores.max(), np.inf))


def auroc(wrong: np.ndarray, right: np.ndarray) -> float:
    """Chance that a wrong answer scores above a right one; ties count half."""
    right = np.sort(right)
    below, upto = np.searchsorted(right, wrong, "left"), np.searchsorted(right, wrong, "right")
    return float((below + upto).sum() / (2 * len(wrong) * len(right)))


def resamples(questions: np.ndarray):
    """How often each row's question is drawn, [resamples x rows], in blocks."""
    _, row = np.unique(questions, return_inverse=True)
    n, rng = row.max() + 1, np.random.default_rng(SEED)
    for done in range(0, N_BOOT, 500):
        c = min(500, N_BOOT - done)
        picks = rng.integers(0, n, size=(c, n)) + n * np.arange(c)[:, None]
        yield np.bincount(picks.ravel(), minlength=c * n).reshape(c, n)[:, row]


def interval(values) -> list[float]:
    return [float(v) for v in np.percentile(np.concatenate(values), [2.5, 97.5])]


def mean_diff_interval(questions, diff) -> list[float]:
    """95% interval of the mean of `diff` over resamples of whole questions."""
    return interval([(w @ diff) / w.sum(1) for w in resamples(questions)])


# ---------------------------------------------------------------- headline numbers

def headline(items: dict, cv: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    wrong, dev = items["label"] == 1, items["split"] == "dev"
    for name, (kinds, probe, signals) in GROUPS.items():
        here = np.isin(items["kind"], kinds)
        flagged = {}
        for column in (probe, *signals):
            s = items[column]
            t = threshold(s[here & dev & ~wrong])
            flagged[column] = s >= t
            out[f"{name} | {column} | threshold"] = t
            for sub in ("pooled", *SOURCES):
                m = here & ~dev & (sub == "pooled" or items["source"] == sub)
                key = f"{name} | {column} | {sub}"
                out[f"{key} | recall"] = float(np.mean(s[m & wrong] >= t))
                out[f"{key} | false alarms"] = float(np.mean(s[m & ~wrong] >= t))
                out[f"{key} | auroc"] = auroc(s[m & wrong], s[m & ~wrong])
        held = here & ~dev
        out[f"{name} | pooled | wrong answers"] = int((held & wrong).sum())
        out[f"{name} | pooled | right answers"] = int((held & ~wrong).sum())
        rival = {"natural": "output_mean_entropy_answer", "planted": "self_check"}[name]
        lo, hi = _lead_interval(items["qid"][held], wrong[held], flagged[probe][held], flagged[rival][held])
        key = f"{name} | {probe} minus {rival}"
        out[f"{key} | points"] = out[f"{name} | {probe} | pooled | recall"] - out[f"{name} | {rival} | pooled | recall"]
        out[f"{key} | low"], out[f"{key} | high"] = lo, hi
    out.update(_transfer(items))
    for lens in ("jpp_L44", "logit_lens_L44"):
        for split in ("dev", "heldout"):
            m, key = cv["split"] == split, f"lens | {lens} | {split}"
            c, d = cv[f"{lens}_correct"][m], cv[f"{lens}_distractor"][m]
            out[f"{key} | n"] = int(m.sum())
            out[f"{key} | correct"], out[f"{key} | distractor"] = float(c.mean()), float(d.mean())
            out[f"{key} | low"], out[f"{key} | high"] = mean_diff_interval(cv["qid"][m], c - d)
    return out


def _lead_interval(questions, wrong, a, b) -> list[float]:
    """Interval of recall(a) - recall(b). Questions are drawn from all rows, the recalls use the wrong ones."""
    diff = a[wrong].astype(float) - b[wrong]
    return interval([(w[:, wrong] @ diff) / w[:, wrong].sum(1) for w in resamples(questions)])


def _transfer(items) -> dict[str, float]:
    s, wrong, dev = items["probe_transfer"], items["label"] == 1, items["split"] == "dev"
    trained = np.isin(items["edit_type"], TRAINED_KINDS)
    t = threshold(s[dev & trained & ~wrong])
    out = {"transfer | threshold": t}
    for src in ("triviaqa", "pooled"):
        for name, kind in (("entity_swap", items["edit_type"] == "entity_swap"), ("trained kinds", trained)):
            m = kind & ~dev & (src == "pooled" or items["source"] == src)
            key = f"transfer | {src} | {name}"
            out[f"{key} | recall"] = float(np.mean(s[m & wrong] >= t))
            out[f"{key} | false alarms"] = float(np.mean(s[m & ~wrong] >= t))
            out[f"{key} | auroc"] = auroc(s[m & wrong], s[m & ~wrong])
    out["transfer | ratio"] = out["transfer | triviaqa | entity_swap | recall"] / out["transfer | triviaqa | trained kinds | recall"]
    return out


def published(results: dict) -> dict[str, float]:
    """The same keys as `headline`, read from results.json."""
    out: dict[str, float] = {}
    rate = f"{RATE:g}"

    def put(key, row):
        at = row["at_fpr"][rate]
        out[f"{key} | recall"], out[f"{key} | false alarms"], out[f"{key} | auroc"] = at["recall"], at["fpr"], row["auroc"]

    for name, (_, probe, signals) in GROUPS.items():
        block = results["probes"]["P_nat" if name == "natural" else "P_plant"]
        variant = block["variants"][f"lr_{block['primary_window']}"]
        out[f"{name} | {probe} | threshold"] = variant["thresholds"][rate]
        for sub, row in variant["heldout"].items():
            put(f"{name} | {probe} | {sub}", row)
        for column, (method, window) in signals.items():
            row = next(r for r in results["methods"][method]["rows"] if r["window"] == window and r["layer"] is None)[name]
            out[f"{name} | {column} | threshold"] = row["thresholds"][rate]
            for sub, r in row["heldout"].items():
                put(f"{name} | {column} | {sub}", r)
        pooled = variant["heldout"]["pooled"]
        out[f"{name} | pooled | wrong answers"], out[f"{name} | pooled | right answers"] = pooled["n_pos"], pooled["n_neg"]
        rival = next(c for c, k in signals.items() if k == (block["baseline"]["method"], block["baseline"]["window"]))
        at, key = pooled["at_fpr"][rate], f"{name} | {probe} minus {rival}"
        out[f"{key} | points"], out[f"{key} | low"], out[f"{key} | high"] = at["diff"], at["ci_low"], at["ci_high"]
    block = results["probes"]["P_gen"]
    variant = block["variants"][f"lr_{block['primary_window']}"]
    out["transfer | threshold"] = variant["thresholds"][rate]
    for src, row in variant["heldout"].items():
        put(f"transfer | {src} | entity_swap", row["entity_swap"])
        put(f"transfer | {src} | trained kinds", row["in_dist"])
    out["transfer | ratio"] = results["verdicts"]["generalisation"]["ratio"]
    for lens in ("jpp", "logit_lens"):
        row = next(r for r in results["correct_value"][lens]["rows"] if r["layer"] == 44)
        for split in ("dev", "heldout"):
            r, key = row[split], f"lens | {lens}_L44 | {split}"
            out[f"{key} | n"], out[f"{key} | correct"], out[f"{key} | distractor"] = r["n"], r["correct_share"], r["distractor_share"]
            out[f"{key} | low"], out[f"{key} | high"] = r["ci_low"], r["ci_high"]
    return out


# ---------------------------------------------------------------- exploratory numbers

def _recall_at_own_cut(s, wrong, w) -> np.ndarray:
    """Recall per resample (rows of w), the threshold taken anew from the right answers in the resample."""
    pos, neg = np.sort(s[wrong]), np.unique(s[~wrong])[::-1]  # distinct right-answer scores, highest first
    col = np.searchsorted(-neg, -s[~wrong])
    counts = np.zeros((len(w), len(neg)))
    np.add.at(counts.T, col, w[:, ~wrong].T)
    share = np.cumsum(counts, axis=1) / counts.sum(1)[:, None]
    allowed = (share <= RATE) & (counts > 0)
    last = len(neg) - 1 - np.argmax(allowed[:, ::-1], axis=1)  # the lowest allowed score
    top = np.argmax(counts > 0, axis=1)  # highest score present: nothing at or below it may be flagged
    cut = np.where(allowed.any(1), neg[last], np.nextafter(neg[top], np.inf))
    wp = w[:, wrong][:, np.argsort(s[wrong], kind="stable")]
    tail = np.concatenate([np.cumsum(wp[:, ::-1], axis=1)[:, ::-1], np.zeros((len(w), 1))], axis=1)
    return tail[np.arange(len(w)), np.searchsorted(pos, cut, "left")] / wp.sum(1)


def exploratory(items: dict, cv: dict) -> dict:
    held = (items["kind"] == "natural") & (items["split"] == "heldout") & (items["source"] == "triviaqa")
    wrong, questions = items["label"][held] == 1, items["qid"][held]
    columns = ("probe_natural", *OUTPUT_SIGNALS, *NATURAL_ONLY)
    blocks = {c: [] for c in columns}
    for w in resamples(questions):
        for c in columns:
            blocks[c].append(_recall_at_own_cut(items[c][held], wrong, w))
    within, point = {}, {}
    for c in columns:
        s = items[c][held]
        t = threshold(s[~wrong])
        point[c] = float(np.mean(s[wrong] >= t))
        within[c] = {"recall": point[c], "false_alarms": float(np.mean(s[~wrong] >= t)), "interval": interval(blocks[c])}
    leads = {c: {"points": point["probe_natural"] - point[c],
                 "interval": interval([a - b for a, b in zip(blocks["probe_natural"], blocks[c])])}
             for c in ("output_mean_entropy_answer", "output_max_entropy_answer", "llm_judge")}
    lens = {}
    for name in ("jpp", "logit_lens"):
        lens[name] = {}
        for split in ("dev", "heldout"):
            for kind in ("natural", "planted_error"):
                m = (cv["split"] == split) & (cv["kind"] == kind)
                c, d = cv[f"{name}_L44_correct"][m], cv[f"{name}_L44_distractor"][m]
                lens[name][f"{split}_{kind}"] = {"n": int(m.sum()), "correct": float(c.mean()), "distractor": float(d.mean()),
                                                 "points": float(c.mean() - d.mean()), "interval": mean_diff_interval(cv["qid"][m], c - d)}
    return {"note": "Exploratory, not pre-registered: computed after the results were known.",
            "triviaqa_at_own_5_percent": {"wrong_answers": int(wrong.sum()), "right_answers": int((~wrong).sum()),
                                          "signals": within, "probe_lead": leads},
            "transfer_ratio": _transfer_ratio(items), "lens_layer_44_by_kind": lens}


def _transfer_ratio(items) -> dict:
    """Recall on entity swaps over recall on the trained kinds (TriviaQA, held-out), with the interval the verdict rule does not use."""
    s, kind = items["probe_transfer"], items["edit_type"]
    t = threshold(s[(items["split"] == "dev") & np.isin(kind, TRAINED_KINDS) & (items["label"] == 0)])
    m = (items["split"] == "heldout") & (items["source"] == "triviaqa") & (items["label"] == 1) & np.isin(kind, (*TRAINED_KINDS, "entity_swap"))
    hit, swap = (s[m] >= t).astype(float), kind[m] == "entity_swap"
    recall = lambda w, k: (w[:, k] @ hit[k]) / w[:, k].sum(1)  # noqa: E731
    by_kind = {}
    for k in (*TRAINED_KINDS, "entity_swap"):
        pairs = (items["split"] == "heldout") & (items["source"] == "triviaqa") & (kind == k)
        wrong = pairs & (items["label"] == 1)
        by_kind[k] = {"n": int(wrong.sum()), "recall": float(np.mean(s[wrong] >= t)), "false_alarms": float(np.mean(s[pairs & ~wrong] >= t))}
    return {"ratio": float(hit[swap].mean() / hit[~swap].mean()), "by_kind": by_kind,
            "interval": interval([recall(w, swap) / recall(w, ~swap) for w in resamples(items["qid"][m])])}


def flat(node, prefix="") -> dict:
    if isinstance(node, (dict, list)):
        pairs = node.items() if isinstance(node, dict) else enumerate(node)
        return {k: v for key, child in pairs for k, v in flat(child, f"{prefix}/{key}").items()}
    return {prefix: node}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exploratory", action="store_true", help="write exploratory.json instead of checking")
    a = ap.parse_args()
    tables = read(HERE / "items.csv"), read(HERE / "correct_value.csv")
    if a.exploratory:
        text = json.dumps(exploratory(*tables), indent=2) + "\n"
        (HERE / "exploratory.json").write_text(text, encoding="utf-8")
        print(text, end="")
        return 0
    got, want = headline(*tables), published(json.loads((HERE / "results.json").read_text(encoding="utf-8")))
    bad = 0
    for key in want:
        same = abs(got[key] - want[key]) <= 1e-9
        bad += not same
        print(f"{'ok' if same else 'DIFFERENT':9}  {key}: {got[key]:.6g}" + ("" if same else f" (results.json: {want[key]:.6g})"))
    print(f"\n{len(want) - bad} of {len(want)} numbers match results.json")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
