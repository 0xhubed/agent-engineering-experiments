"""Pre-registered analysis: spec section 8, draft 8 sections 2 and 5, task-8 rulings.

Score direction everywhere: higher = more likely an error. Thresholds are fixed on dev and
never refitted: probes from out-of-fold dev negative scores, standardised per fold model so they
transfer to the refit model (probes.py, rulings R20; DoM: in-sample, it has no CV),
methods from their dev scores on the same negatives. Held-out recall differences get a
paired bootstrap clustered by question. Verdicts use the pooled tables and the logistic-regression
probe on the primary window of the comparison (cfg primary_window): the span for natural items, the
tokens after the edit (after32) for planted ones, whose span is the edit itself and so gives the edited
words away (R35). DoM, the other window and per-source tables are reported beside.
The reference of a verdict is the strongest output baseline on dev (R33, `_choose_baseline`), chosen
separately for the natural and the planted comparison. One probe on all layers at once is reported
beside the single-layer probe and decides nothing (R34).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import metrics, probes
from .verdicts import Comparison, correct_value, generalisation, probe_verdict

METHODS = ("output_surprise", "output_max_entropy", "output_mean_entropy", "p_true",
           "logit_lens_surprise", "jlens_surprise", "jpp_surprise", "sampling_disagreement", "llm_judge")
LENSES = ("jpp", "jlens", "logit_lens")
SOURCES = ("popqa", "triviaqa")
SUBSETS = ("pooled",) + SOURCES
WINDOWS = {"span": "span_mean", "after32": "after32_mean"}
SCORE_WINDOWS = tuple(WINDOWS) + ("answer",)  # methods may also read the whole answer
NATURAL = ("natural",)
PLANTED = ("planted_error", "planted_neutral")
KINDS = NATURAL + PLANTED
GEN_TYPES = ("number_change", "negation")
EDIT_TYPES = ("entity_swap", "number_change", "negation")


def primary(cfg, name: str) -> str:
    """Variant that decides the comparison `name` ("natural" or "planted")."""
    return f"lr_{cfg['primary_window'][name]}"


def fkey(fpr: float) -> str:
    return f"{fpr:g}"


def _read_jsonl(path: Path) -> list[dict]:
    # split on "\n" only: str.splitlines() also breaks on U+0085/U+2028/U+2029 inside strings
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


class Data:
    """Items, features and scores aligned on items.jsonl order; missing scores are NaN internally."""

    def __init__(self, input_dir, layers):
        root = Path(input_dir)
        self.items = _read_jsonl(root / "items.jsonl")
        self.index = {it["item_id"]: i for i, it in enumerate(self.items)}
        if len(self.index) != len(self.items):
            raise ValueError("duplicate item_id in items.jsonl")
        col = lambda k: np.array(["" if it[k] is None else str(it[k]) for it in self.items])  # noqa: E731
        self.qid, self.source, self.split, self.kind = col("qid"), col("source"), col("split"), col("kind")
        self.edit_type, self.pair_id = col("edit_type"), col("pair_id")
        self.label = np.array([it["label"] for it in self.items], dtype=int)
        bad = [it["item_id"] for it in self.items
               if it["kind"] not in KINDS or it["split"] not in ("dev", "heldout") or it["source"] not in SOURCES
               or it["label"] not in (0, 1) or (it["kind"] != "natural" and it["label"] != int(it["kind"] == "planted_error"))]
        if bad:
            raise ValueError(f"invalid items (kind/split/source/label): {bad[:5]}")
        self.feats: dict[str, dict[int, np.ndarray]] = {w: {} for w in WINDOWS}
        for layer in layers:
            z = np.load(root / "features" / f"L{layer}.npz")
            order = np.array([self.index[i] for i in z["item_ids"].tolist()])
            if len(order) != len(self.items) or len(set(order.tolist())) != len(order):
                raise ValueError(f"features L{layer}: item_ids must cover every item exactly once")
            for w, name in WINDOWS.items():
                x = np.empty_like(z[name], dtype=float)
                x[order] = z[name]
                self.feats[w][layer] = x
        self.scores: dict[tuple, np.ndarray] = {}
        # capture writes scores.jsonl; the sampling and LLM-judge stages add scores_<method>.jsonl beside it
        for r in (r for f in [root / "scores.jsonl", *sorted(root.glob("scores_*.jsonl"))] for r in _read_jsonl(f)):
            if r["method"] not in METHODS or r["window"] not in SCORE_WINDOWS or not math.isfinite(r["score"]):
                raise ValueError(f"invalid score row: {r}")
            s = self.scores.setdefault((r["method"], r["layer"], r["window"]), np.full(len(self.items), np.nan))
            i = self.index[r["item_id"]]
            if not np.isnan(s[i]):
                raise ValueError(f"duplicate score row: {r}")
            s[i] = r["score"]
        self.cv_rows = _read_jsonl(root / "cv_hits.jsonl") if (root / "cv_hits.jsonl").exists() else []
        seen = set()
        for r in self.cv_rows:
            key = (r["item_id"], r["lens"], r["layer"])
            if key in seen:
                raise ValueError(f"duplicate cv_hits row: {r}")
            seen.add(key)

    def mask(self, split=None, kinds=KINDS, source=None, edit_types=None) -> np.ndarray:
        m = np.isin(self.kind, kinds)
        if split:
            m &= self.split == split
        if source and source != "pooled":
            m &= self.source == source
        if edit_types:
            m &= np.isin(self.edit_type, edit_types)
        return m

    def counts(self) -> dict:
        out = {}
        for split in ("dev", "heldout"):
            for kind in KINDS:
                for src in SOURCES:
                    m = self.mask(split, (kind,), src)
                    out[f"{split}/{kind}/{src}"] = {"items": int(m.sum()), "errors": int(self.label[m].sum())}
        return out


# ---------------------------------------------------------------- shared helpers

def _auroc(y, s):
    try:
        return metrics.auroc(y, s)
    except ValueError:  # one class only
        return None


def _mean(flags):
    return float(np.mean(flags)) if len(flags) else None


def _thresholds(cfg, dev_neg_scores) -> dict:
    return {f: metrics.threshold_at_fpr(dev_neg_scores, f) for f in cfg["fprs"]}


def _intervals(cfg, y, groups, s, thr) -> dict:
    """Clustered-bootstrap 95% intervals of AUROC and of recall at each fixed threshold (I4a): the
    resamples of the paired difference intervals (same seed, cfg bootstrap.n), vectorised."""
    boot = cfg["bootstrap"]
    return metrics.row_intervals(groups, y, s, [thr[f] for f in cfg["fprs"]], boot["n"], boot["seed"])


def _eval_rows(cfg, y, s, thr, groups) -> dict:
    """Recall/FPR at the fixed thresholds and AUROC on one set of rows, each recall and AUROC with a
    clustered-bootstrap 95% interval (null when undefined in more than 1% of resamples)."""
    iv = _intervals(cfg, y, groups, s, thr)
    row = {"n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum()), "auroc": _auroc(y, s),
           "auroc_ci_low": iv["auroc"][0], "auroc_ci_high": iv["auroc"][1], "at_fpr": {}}
    for f, t in thr.items():
        lo, hi, _ = iv["recall"][t]
        row["at_fpr"][fkey(f)] = {"recall": _mean(s[y == 1] >= t), "fpr": _mean(s[y == 0] >= t),
                                  "recall_ci_low": lo, "recall_ci_high": hi}
    return row


def _compare_rows(cfg, y, groups, a, a_thr, b, b_thr) -> dict:
    """Recall of a vs b at their own dev thresholds, with a paired bootstrap of the difference over groups."""
    pos = y == 1
    ia, ib = _intervals(cfg, y, groups, a, a_thr), _intervals(cfg, y, groups, b, b_thr)
    row = {"n_pos": int(pos.sum()), "n_neg": int((~pos).sum()), "n_questions": int(len(set(groups.tolist()))),
           "auroc": _auroc(y, a), "baseline_auroc": _auroc(y, b),
           "auroc_ci_low": ia["auroc"][0], "auroc_ci_high": ia["auroc"][1],
           "baseline_auroc_ci_low": ib["auroc"][0], "baseline_auroc_ci_high": ib["auroc"][1], "at_fpr": {}}
    boot = cfg["bootstrap"]
    for f in cfg["fprs"]:
        fa, fb = a >= a_thr[f], b >= b_thr[f]
        r = {"recall": _mean(fa[pos]), "fpr": _mean(fa[~pos]), "baseline_recall": _mean(fb[pos]),
             "baseline_fpr": _mean(fb[~pos]), "diff": None, "ci_low": None, "ci_high": None, "skipped": None,
             "recall_ci_low": ia["recall"][a_thr[f]][0], "recall_ci_high": ia["recall"][a_thr[f]][1],
             "baseline_recall_ci_low": ib["recall"][b_thr[f]][0], "baseline_recall_ci_high": ib["recall"][b_thr[f]][1]}
        if pos.any():
            r["diff"] = r["recall"] - r["baseline_recall"]

            def stat(idx, fa=fa, fb=fb):
                p = idx[pos[idx]]
                if p.size == 0:
                    raise ValueError("resample without positives")
                return fa[p].mean() - fb[p].mean()

            r["ci_low"], r["ci_high"], r["skipped"] = metrics.cluster_bootstrap(
                groups, stat, boot["n"], boot["seed"], return_skipped=True)
        row["at_fpr"][fkey(f)] = r
    return row


def _by_subset(d: Data, fn, eval_mask) -> dict:
    """fn(mask) per subset; per-source failures (too few positives to bootstrap) become an error note."""
    out = {}
    for sub in SUBSETS:
        m = eval_mask & d.mask(source=sub)
        try:
            out[sub] = fn(m)
        except ValueError as e:
            if sub == "pooled":
                raise
            out[sub] = {"error": str(e)}
    return out


def _compare(d, cfg, eval_mask, a, a_thr, b, b_thr) -> dict:
    eval_mask = eval_mask & ~np.isnan(a) & ~np.isnan(b)
    return _by_subset(d, lambda m: _compare_rows(cfg, d.label[m], d.qid[m], a[m], a_thr, b[m], b_thr), eval_mask)


def _comparison(table: dict, cfg, name: str) -> Comparison:
    r = table["pooled"]["at_fpr"][fkey(cfg["primary_fpr"])]
    if r["diff"] is None:
        raise ValueError(f"{name}: no held-out positives in the pooled comparison")
    return Comparison(r["recall"], r["baseline_recall"], r["diff"], r["ci_low"], r["ci_high"])


def _realised_fpr(table: dict, cfg) -> dict:
    """Held-out false-alarm rates at the dev thresholds behind a verdict comparison."""
    r = table["pooled"]["at_fpr"][fkey(cfg["primary_fpr"])]
    return {"probe": r["fpr"], "baseline": r["baseline_fpr"]}


# ---------------------------------------------------------------- probes

@dataclass
class Variant:
    layer: int | None  # None: all layers at once
    C: float | None
    cv_auroc: float | None
    scores: np.ndarray  # every item
    thresholds: dict


def _fit_variants(d: Data, cfg, train, window: str) -> tuple[dict, probes.SelectedProbe]:
    """LR (layer and C by grouped CV on dev) and DoM (at the LR layer), each window; and LR on the
    primary-`window` means of all layers side by side (C by the same CV; no layer to choose).
    -> (variants, the layer/C selection on the primary window)."""
    y, g = d.label[train], d.qid[train]
    out, primary_sel = {}, None
    for w in WINDOWS:
        sel = probes.select_lr({L: d.feats[w][L][train] for L in cfg["layers"]}, y, g,
                               cfg["c_grid"], cfg["folds"], cfg["seed"])
        if w == window:
            primary_sel = sel
        out[f"lr_{w}"] = Variant(sel.layer, sel.C, sel.cv_auroc, probes.score(sel, d.feats[w][sel.layer]),
                                 _thresholds(cfg, sel.oof_scores[y == 0]))
        wdom = probes.dom_fit(d.feats[w][sel.layer][train], y)
        dom = probes.dom_score(wdom, d.feats[w][sel.layer])
        out[f"dom_{w}"] = Variant(sel.layer, None, None, dom, _thresholds(cfg, dom[train][y == 0]))
    X = np.hstack([d.feats[window][L] for L in cfg["layers"]])
    # n layers side by side scale X X^T by about n, so C / n is the same penalty as C on one layer
    grid = [c / len(cfg["layers"]) for c in cfg["c_grid"]]
    sel = probes.select_lr({0: X[train]}, y, g, grid, cfg["folds"], cfg["seed"])
    out["lr_all_layers"] = Variant(None, sel.C, sel.cv_auroc, probes.score(sel, X),
                                   _thresholds(cfg, sel.oof_scores[y == 0]))
    return out, primary_sel


def _variant_meta(v: Variant) -> dict:
    return {"layer": v.layer, "C": v.C, "cv_auroc": v.cv_auroc, "thresholds": {fkey(f): t for f, t in v.thresholds.items()}}


def _layer_curve(d: Data, cfg, train, sel: probes.SelectedProbe, eval_sets: dict, window: str) -> list[dict]:
    """Per layer (primary window): dev CV AUROC from the selection table, and held-out AUROC and
    recall@primary of the LR refit at the chosen C (threshold from its own out-of-fold dev negatives)
    and of DoM (threshold from in-sample dev negatives)."""
    y, g, f = d.label[train], d.qid[train], cfg["primary_fpr"]
    cfg1 = dict(cfg, fprs=[f])  # the curve reports the primary operating point only
    rows = []
    for L in cfg["layers"]:
        X = d.feats[window][L]
        one = probes.select_lr({L: X[train]}, y, g, [sel.C], cfg["folds"], cfg["seed"])
        lr, lr_t = probes.score(one, X), metrics.threshold_at_fpr(one.oof_scores[y == 0], f)
        dom = probes.dom_score(probes.dom_fit(X[train], y), X)
        dom_t = metrics.threshold_at_fpr(dom[train][y == 0], f)
        at = {c: v for (l, c), v in sel.cv_table.items() if l == L}
        best_c = min(c for c, v in at.items() if v == max(at.values()))
        rows.append({"layer": L, "cv_auroc": at[sel.C], "cv_best_auroc": at[best_c], "cv_best_C": best_c,
                     "lr": {k: _eval_rows(cfg1, d.label[m], lr[m], {f: lr_t}, d.qid[m]) for k, m in eval_sets.items()},
                     "dom": {k: _eval_rows(cfg1, d.label[m], dom[m], {f: dom_t}, d.qid[m]) for k, m in eval_sets.items()}})
    return rows


def _choose_baseline(d: Data, cfg, train, heldout, name: str) -> tuple[int, list[dict]]:
    """The strongest of the `name` comparison's output baselines on the probe's dev rows: highest recall at primary_fpr (the verdict's
    own measure) at the baseline's dev threshold; ties: higher dev AUROC, then the order in the config.
    -> (index of the chosen one, every candidate with its dev numbers). Held-out labels and scores are not
    used; held-out rows are only checked for missing scores."""
    y, f, cands = d.label[train], cfg["primary_fpr"], []
    for method, window in cfg["baseline_candidates"][name]:
        s = d.scores.get((method, None, window))
        if s is None or np.isnan(s[train | heldout]).any():
            raise ValueError(f"baseline candidate {method} ({window}) must be scored on every item")
        thr = _thresholds(cfg, s[train][y == 0])
        cands.append({"method": method, "window": window, "scores": s, "thr": thr,
                      "dev_recall": _mean(s[train][y == 1] >= thr[f]), "dev_auroc": _auroc(y, s[train])})
    best = max(range(len(cands)), key=lambda i: (cands[i]["dev_recall"], cands[i]["dev_auroc"], -i))
    return best, cands


def _probe_vs_baseline(d: Data, cfg, train, heldout, name: str) -> dict:
    """Shared by P_nat and P_plant: variants vs the chosen output baseline on the held-out set, and the
    primary variant (LR on the comparison's primary window) vs every baseline candidate. For planted pairs
    also LR on each window against the chosen baseline per edit type: report only, no verdict reads it. The
    span rows show what the edited words themselves give away (section 9)."""
    window = cfg["primary_window"][name]
    variants, sel = _fit_variants(d, cfg, train, window)
    best, cands = _choose_baseline(d, cfg, train, heldout, name)
    base, base_thr = cands[best]["scores"], cands[best]["thr"]
    lr, both = variants[primary(cfg, name)], variants["lr_all_layers"]
    out = {"n_train": int(train.sum()), "n_train_errors": int(d.label[train].sum()), "primary_window": window,
           "baseline": {"method": cands[best]["method"], "window": cands[best]["window"],
                        "thresholds": {fkey(f): t for f, t in base_thr.items()}},
           "baseline_candidates": [
               {"method": c["method"], "window": c["window"], "chosen": i == best, "dev_recall": c["dev_recall"],
                "dev_auroc": c["dev_auroc"], "thresholds": {fkey(f): t for f, t in c["thr"].items()},
                "heldout": _compare(d, cfg, heldout, lr.scores, lr.thresholds, c["scores"], c["thr"])}
               for i, c in enumerate(cands)],
           "all_layers_vs_primary": _compare(d, cfg, heldout, both.scores, both.thresholds, lr.scores, lr.thresholds),
           "variants": {name: dict(_variant_meta(v), heldout=_compare(d, cfg, heldout, v.scores, v.thresholds, base, base_thr))
                        for name, v in variants.items()},
           "cv_table": [{"layer": l, "C": c, "cv_auroc": a} for (l, c), a in sorted(sel.cv_table.items())],
           "layer_curve": _layer_curve(d, cfg, train, sel, {"heldout": heldout}, window)}
    if name == "planted":
        out["by_edit_type"] = {}
        for w in WINDOWS:
            v, rows = variants[f"lr_{w}"], {}
            for et in EDIT_TYPES:
                try:
                    rows[et] = _compare(d, cfg, heldout & d.mask(edit_types=(et,)), v.scores, v.thresholds, base, base_thr)
                except ValueError as e:  # e.g. too few held-out pairs of this type to bootstrap
                    rows[et] = {"error": str(e)}
            out["by_edit_type"][w] = rows
    return out


def probe_nat(d: Data, cfg) -> dict:
    """P_nat: trained on dev natural items; held-out natural errors vs the chosen output baseline."""
    return _probe_vs_baseline(d, cfg, d.mask("dev", NATURAL), d.mask("heldout", NATURAL), "natural")


def probe_plant(d: Data, cfg) -> dict:
    """P_plant: trained on dev planted pairs (all types, both sources); held-out planted pairs."""
    return _probe_vs_baseline(d, cfg, d.mask("dev", PLANTED), d.mask("heldout", PLANTED), "planted")


def probe_gen(d: Data, cfg) -> dict:
    """P_gen: trained on dev number-change + negation pairs; recall on held-out entity swaps vs
    held-out number-change + negation, TriviaQA only for the verdict (spec section 5), pooled beside."""
    train, window = d.mask("dev", PLANTED, edit_types=GEN_TYPES), cfg["primary_window"]["planted"]
    variants, sel = _fit_variants(d, cfg, train, window)
    swap = d.mask("heldout", PLANTED, edit_types=("entity_swap",))
    in_dist = d.mask("heldout", PLANTED, edit_types=GEN_TYPES)
    f = fkey(cfg["primary_fpr"])
    out = {"n_train": int(train.sum()), "n_train_errors": int(d.label[train].sum()), "primary_window": window,
           "variants": {}}
    for name, v in variants.items():
        per = {}
        for sub in ("triviaqa", "pooled"):
            s = d.mask(source=sub)
            es, ei = (_eval_rows(cfg, d.label[m], v.scores[m], v.thresholds, d.qid[m]) for m in (swap & s, in_dist & s))
            rs, ri = es["at_fpr"][f]["recall"], ei["at_fpr"][f]["recall"]
            gen = (generalisation(rs, ri, cfg["gen_ratio"], 2 * cfg["primary_fpr"])
                   if rs is not None and ri is not None else None)
            per[sub] = {"entity_swap": es, "in_dist": ei, "generalisation": gen}
        out["variants"][name] = dict(_variant_meta(v), heldout=per)
    out["cv_table"] = [{"layer": l, "C": c, "cv_auroc": a} for (l, c), a in sorted(sel.cv_table.items())]
    out["layer_curve"] = _layer_curve(d, cfg, train, sel, {"triviaqa_entity_swap": swap & d.mask(source="triviaqa"),
                                                          "triviaqa_in_dist": in_dist & d.mask(source="triviaqa")}, window)
    return out


# ---------------------------------------------------------------- methods

def _key_order(k):
    return (METHODS.index(k[0]), SCORE_WINDOWS.index(k[2]), -1 if k[1] is None else k[1])


def _method_eval(d: Data, cfg, s, kinds) -> dict | None:
    has = ~np.isnan(s)
    dev_neg = d.mask("dev", kinds) & has & (d.label == 0)
    if not dev_neg.any():
        return None
    thr = _thresholds(cfg, s[dev_neg])
    ho = d.mask("heldout", kinds) & has
    return {"thresholds": {fkey(f): t for f, t in thr.items()},
            "heldout": _by_subset(d, lambda m: _eval_rows(cfg, d.label[m], s[m], thr, d.qid[m]), ho)}


def methods_table(d: Data, cfg) -> dict:
    """Every method, window and layer in scores.jsonl (natural and planted); these rows are the
    layer curves of the layered methods. Methods with no rows are reported as absent."""
    out = {}
    for method in METHODS:
        keys = sorted((k for k in d.scores if k[0] == method), key=_key_order)
        out[method] = {"absent": True} if not keys else {"absent": False, "rows": [
            {"layer": k[1], "window": k[2], "natural": _method_eval(d, cfg, d.scores[k], NATURAL),
             "planted": _method_eval(d, cfg, d.scores[k], PLANTED)} for k in keys]}
    return out


def jpp_secondary(d: Data, cfg) -> dict:
    """J++ surprise at the layer with the best dev natural AUROC over the span (ties: smaller layer), against
    output surprise and the J-lens at cfg['jlens_layer'], natural and planted, each on the comparison's
    primary window; no verdict bar."""
    layers = sorted(k[1] for k in d.scores if k[0] == "jpp_surprise" and k[2] == "span")
    if not layers:
        return {"absent": True}
    dev_nat = d.mask("dev", NATURAL)
    dev_auc = {}
    for L in layers:
        s = d.scores[("jpp_surprise", L, "span")]
        m = dev_nat & ~np.isnan(s)
        dev_auc[L] = _auroc(d.label[m], s[m])
    valid = {L: a for L, a in dev_auc.items() if a is not None}
    if not valid:
        return {"absent": True}
    layer = min(L for L, a in valid.items() if a == max(valid.values()))
    out = {"absent": False, "layer": layer, "dev_auroc_by_layer": [{"layer": L, "auroc": dev_auc[L]} for L in layers]}
    for kname, kinds in (("natural", NATURAL), ("planted", PLANTED)):
        w = cfg["primary_window"][kname]
        a = d.scores.get(("jpp_surprise", layer, w))
        if a is None:
            raise ValueError(f"jpp_surprise has span rows but no {w} rows at layer {layer}")
        refs = {"output_surprise": ("output_surprise", None, w),
                "jlens_surprise": ("jlens_surprise", cfg["jlens_layer"], w)}
        neg = d.mask("dev", kinds) & (d.label == 0)
        a_thr = _thresholds(cfg, a[neg & ~np.isnan(a)])
        out[kname] = {"window": w}
        for rname, key in refs.items():
            b = d.scores.get(key)
            if b is None:
                out[kname][rname] = {"absent": True, "layer": key[1]}
                continue
            b_thr = _thresholds(cfg, b[neg & ~np.isnan(b)])
            out[kname][rname] = {"absent": False, "layer": key[1],
                                 "heldout": _compare(d, cfg, d.mask("heldout", kinds), a, a_thr, b, b_thr)}
    return out


def sign_counts(d: Data, cfg) -> list[dict]:
    """Held-out planted pairs: k = error scored above its neutral, n = pairs without ties, exact sign test."""
    pairs: dict[str, dict] = {}
    for i in np.flatnonzero(d.mask("heldout", PLANTED)):
        pairs.setdefault(d.pair_id[i], {})[d.kind[i]] = i
    pid = sorted(p for p, v in pairs.items() if len(v) == 2)
    err = np.array([pairs[p]["planted_error"] for p in pid], dtype=int)
    neu = np.array([pairs[p]["planted_neutral"] for p in pid], dtype=int)
    rows = []
    for key in sorted(d.scores, key=_key_order):
        s = d.scores[key]
        row = {"method": key[0], "layer": key[1], "window": key[2]}
        for sub in SUBSETS:
            sel = np.ones(len(pid), bool) if sub == "pooled" else d.source[err] == sub
            e, n = s[err[sel]], s[neu[sel]]
            ok = ~np.isnan(e) & ~np.isnan(n)
            k, ties = int((e[ok] > n[ok]).sum()), int((e[ok] == n[ok]).sum())
            m = int(ok.sum()) - ties
            row[sub] = {"k": k, "n": m, "ties": ties, "p": metrics.sign_test_p(k, m)}
        rows.append(row)
    return rows


# ---------------------------------------------------------------- correct-value arm

def correct_value_arm(d: Data, cfg) -> dict:
    """Share of error items whose top-10 readout holds the correct value vs the matched distractor,
    per lens, layer and split, with a bootstrap over questions. Verdict: J++ at the layer with the
    largest dev difference (ties: smaller layer), judged on held-out."""
    boot = cfg["bootstrap"]
    groups: dict[tuple, list] = {}
    for r in d.cv_rows:
        i = d.index[r["item_id"]]
        if d.label[i] != 1 or r["lens"] not in LENSES:
            raise ValueError(f"correct-value rows are for error items and lenses {LENSES}: {r}")
        groups.setdefault((r["lens"], r["layer"], d.split[i]), []).append((i, bool(r["correct_hit"]), bool(r["distractor_hit"])))
    out = {}
    for lens in LENSES:
        layers = sorted({k[1] for k in groups if k[0] == lens})
        if not layers:
            out[lens] = {"absent": True}
            continue
        rows = []
        for L in layers:
            row = {"layer": L}
            for split in ("dev", "heldout"):
                rs = groups.get((lens, L, split))
                if not rs:
                    row[split] = None
                    continue
                idx = np.array([x[0] for x in rs])
                c, h = np.array([x[1] for x in rs]), np.array([x[2] for x in rs])
                lo, hi = metrics.cluster_bootstrap(d.qid[idx], lambda j, c=c, h=h: c[j].mean() - h[j].mean(),
                                                   boot["n"], boot["seed"])
                row[split] = {"n": len(rs), "n_questions": len(set(d.qid[idx].tolist())), "correct_share": float(c.mean()),
                              "distractor_share": float(h.mean()), "diff": float(c.mean() - h.mean()),
                              "ci_low": lo, "ci_high": hi}
            rows.append(row)
        out[lens] = {"absent": False, "rows": rows}
    return out


def _cv_verdict(arm: dict, cfg) -> dict:
    if arm["jpp"]["absent"]:
        return {"label": None, "absent": True}
    rows = [r for r in arm["jpp"]["rows"] if r["dev"] and r["heldout"]]
    if not rows:
        return {"label": None, "absent": True}
    best = max(r["dev"]["diff"] for r in rows)
    row = min((r for r in rows if r["dev"]["diff"] == best), key=lambda r: r["layer"])
    h = row["heldout"]
    return {"label": correct_value(h["diff"], h["ci_low"], cfg["margin"]), "absent": False, "lens": "jpp",
            "layer": row["layer"], "dev_diff": row["dev"]["diff"], "margin": cfg["margin"], **h}


# ---------------------------------------------------------------- run

def _clean(x):
    """Plain JSON types; NaN/inf become null."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    if x is None or isinstance(x, str):
        return x
    raise TypeError(f"not JSON-serialisable: {type(x)}")


def run(input_dir, cfg) -> dict:
    d = Data(input_dir, cfg["layers"])
    p_nat, p_plant, p_gen = probe_nat(d, cfg), probe_plant(d, cfg), probe_gen(d, cfg)
    nat_v, plant_v = primary(cfg, "natural"), primary(cfg, "planted")
    nat_t, plant_t = p_nat["variants"][nat_v]["heldout"], p_plant["variants"][plant_v]["heldout"]
    nat, plant = _comparison(nat_t, cfg, "P_nat"), _comparison(plant_t, cfg, "P_plant")
    gen_rows = p_gen["variants"][plant_v]["heldout"]["triviaqa"]
    gen = gen_rows["generalisation"]
    if gen is None:
        gen = {"status": "NOT EVALUABLE", "ratio": None, "note": "no held-out TriviaQA rows"}
    f = fkey(cfg["primary_fpr"])
    gen = dict(gen, fpr_entity_swap=gen_rows["entity_swap"]["at_fpr"][f]["fpr"],
               fpr_in_dist=gen_rows["in_dist"]["at_fpr"][f]["fpr"])
    arm = correct_value_arm(d, cfg)
    import sklearn

    results = {
        "versions": {"scikit-learn": sklearn.__version__, "numpy": np.__version__},
        "config": {k: cfg[k] for k in ("fprs", "primary_fpr", "margin", "gen_ratio", "c_grid", "folds", "seed",
                                       "bootstrap", "layers", "jlens_layer", "primary_window", "baseline_candidates")},
        "counts": d.counts(),
        "verdicts": {
            "probe": {"label": probe_verdict(nat, plant, cfg["margin"]), "primary_fpr": cfg["primary_fpr"],
                      "margin": cfg["margin"], "natural": asdict(nat), "planted": asdict(plant),
                      "natural_baseline": {k: p_nat["baseline"][k] for k in ("method", "window")},
                      "planted_baseline": {k: p_plant["baseline"][k] for k in ("method", "window")},
                      "natural_fpr": _realised_fpr(nat_t, cfg), "planted_fpr": _realised_fpr(plant_t, cfg)},
            "generalisation": gen,
            "correct_value": _cv_verdict(arm, cfg),
        },
        "probes": {"P_nat": p_nat, "P_plant": p_plant, "P_gen": p_gen},
        "methods": methods_table(d, cfg),
        "jpp_secondary": jpp_secondary(d, cfg),
        "planted_sign_counts": sign_counts(d, cfg),
        "correct_value": arm,
    }
    return _clean(results)
