"""Markdown report from analysis results: verdicts first; numbers to 3 decimals, counts as integers.

Deterministic: everything is read from `results` in a fixed order; no timestamps.
"""
from __future__ import annotations

from .analysis import EDIT_TYPES, LENSES, METHODS
from .verdicts import Comparison, comparison_passes

NA = "n/a"
SUBSETS = ("pooled", "popqa", "triviaqa")
VARIANTS = ("lr_span", "lr_all_layers", "lr_after32", "dom_span", "dom_after32")


def variant_name(vk: str, window: str) -> str:
    """`window`: the primary window of the probe."""
    if vk == "lr_all_layers":
        return f"LR {window}, all layers at once (secondary)"
    kind, w = vk.split("_", 1)
    return f"{'LR' if kind == 'lr' else 'DoM'} {w}" + (" (primary)" if vk == f"lr_{window}" else "")


def n3(x) -> str:
    return NA if x is None else f"{x:.3f}"


def pval(p) -> str:
    return NA if p is None else ("<0.001" if p < 0.0005 else f"{p:.3f}")


def cnt(x) -> str:
    return NA if x is None else str(int(x))


def gnum(x) -> str:  # configuration values such as C, which 3 decimals would flatten to 0.000
    return NA if x is None else f"{x:g}"


def lay(x) -> str:
    return "-" if x is None else str(int(x))


def ci(lo, hi) -> str:
    return NA if lo is None else f"[{n3(lo)}, {n3(hi)}]"


def yes(b) -> str:
    return "yes" if b else "no"


def table(header, rows) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out + [""]


def base_name(b) -> str:
    return f"{b['method']} ({b['window']})"


def _calibration(label: str, fprs: dict, limit: float) -> list[str]:
    """R23: flag a verdict whose realised held-out FPR exceeds 2 x primary_fpr; the verdict is unchanged."""
    return [f"CALIBRATION WARNING ({label}): {who} held-out FPR {n3(f)} > {n3(limit)} (2 x primary FPR); "
            "the verdict is unchanged, this flags a dev/held-out shift." for who, f in fprs.items()
            if f is not None and f > limit]


def _verdicts(r) -> list[str]:
    v, cfg = r["verdicts"], r["config"]
    p = v["probe"]
    out = ["## Verdicts", "",
           f"Operating point: {n3(p['primary_fpr'])} false-alarm rate (thresholds fixed on dev). Margin: "
           f"{n3(p['margin'])} recall. Intervals: 95% percentile, {cnt(cfg['bootstrap']['n'])} resamples "
           f"clustered by question (seed {cnt(cfg['bootstrap']['seed'])}), on every recall, AUROC and difference "
           f"below; thresholds stay fixed in the resamples; n/a where more than 1% of resamples lack a class.", "",
           f"### Probe: {p['label']}", ""]
    rows = []
    for name, key in (("natural (P_nat)", "natural"), ("planted (P_plant)", "planted")):
        c, f = Comparison(**p[key]), p[f"{key}_fpr"]
        rows.append([name, base_name(p[f"{key}_baseline"]), n3(c.probe_recall), n3(f["probe"]), n3(c.baseline_recall), n3(f["baseline"]), n3(c.diff),
                     ci(c.ci_low, c.ci_high), yes(comparison_passes(c, p["margin"]))])
    out += table(["Comparison", "Baseline (strongest on dev)", "Probe recall", "Probe FPR", "Baseline recall", "Baseline FPR",
                  "Diff", "95% CI", "Passes"], rows)
    limit = 2 * p["primary_fpr"]
    warn = [w for key in ("natural", "planted")
            for w in _calibration(key, {"probe": p[f"{key}_fpr"]["probe"], "baseline": p[f"{key}_fpr"]["baseline"]}, limit)]
    out += warn + ([""] if warn else [])
    g = v["generalisation"]
    out += [f"### Generalisation (P_gen, TriviaQA held-out): {g['status']}", ""]
    out += table(["Recall entity swap", "FPR entity swap", "Recall number change + negation", "FPR number change + negation",
                  "Ratio", "Required ratio", "Floor (in-dist recall)"],
                 [[n3(g.get("recall_heldout_type")), n3(g.get("fpr_entity_swap")), n3(g.get("recall_in_dist")),
                   n3(g.get("fpr_in_dist")), n3(g["ratio"]), n3(g.get("required_ratio")), n3(g.get("floor"))]])
    warn = _calibration("generalisation", {"entity swap": g.get("fpr_entity_swap"),
                                           "number change + negation": g.get("fpr_in_dist")}, limit)
    if g.get("note"):
        warn = [f"Note: {g['note']}."] + warn
    out += warn + ([""] if warn else [])
    c = v["correct_value"]
    if c["absent"]:
        out += ["### Correct value: absent (no J++ rows in cv_hits.jsonl)", ""]
    else:
        out += [f"### Correct value (J++ top-10, layer {lay(c['layer'])} chosen on dev, dev diff {n3(c['dev_diff'])}): "
                f"{c['label']}", ""]
        out += table(["Held-out items", "Questions", "Correct share", "Distractor share", "Diff", "95% CI"],
                     [[cnt(c["n"]), cnt(c["n_questions"]), n3(c["correct_share"]), n3(c["distractor_share"]),
                       n3(c["diff"]), ci(c["ci_low"], c["ci_high"])]])
    return out


def _counts(r) -> list[str]:
    rows = [k.split("/") + [cnt(v["items"]), cnt(v["errors"])] for k, v in sorted(r["counts"].items())]
    return ["## Data", ""] + table(["Split", "Kind", "Source", "Items", "Errors"], rows)


def _compare_rows(sub, row, fprs):
    if "error" in row:
        return [[sub] + [NA] * (len(COMPARE_HEADER) - 2) + [row["error"]]]
    out = []
    for f in fprs:
        a = row["at_fpr"][f]
        out.append([sub, f, cnt(row["n_pos"]), cnt(row["n_neg"]),
                    n3(a["recall"]), ci(a["recall_ci_low"], a["recall_ci_high"]), n3(a["fpr"]),
                    n3(a["baseline_recall"]), ci(a["baseline_recall_ci_low"], a["baseline_recall_ci_high"]),
                    n3(a["baseline_fpr"]), n3(a["diff"]), ci(a["ci_low"], a["ci_high"]),
                    n3(row["auroc"]), ci(row["auroc_ci_low"], row["auroc_ci_high"]),
                    n3(row["baseline_auroc"]), ci(row["baseline_auroc_ci_low"], row["baseline_auroc_ci_high"]), ""])
    return out


COMPARE_HEADER = ["Subset", "FPR target", "Pos", "Neg", "Recall", "Recall CI", "FPR", "Ref recall", "Ref recall CI",
                  "Ref FPR", "Diff", "Diff CI", "AUROC", "AUROC CI", "Ref AUROC", "Ref AUROC CI", "Note"]


def _curve(rows) -> list[str]:
    sets = sorted(rows[0]["lr"])
    header = ["Layer", "CV AUROC (chosen C)", "CV AUROC (best C)", "Best C"]
    for s in sets:
        for m in ("LR", "DoM"):
            header += [f"{m} AUROC {s}", "CI", f"{m} recall {s}", "CI"]
    body = []
    for x in rows:
        b = [lay(x["layer"]), n3(x["cv_auroc"]), n3(x["cv_best_auroc"]), gnum(x["cv_best_C"])]
        for s in sets:
            for m in ("lr", "dom"):
                e = x[m][s]
                a = next(iter(e["at_fpr"].values()))
                b += [n3(e["auroc"]), ci(e["auroc_ci_low"], e["auroc_ci_high"]), n3(a["recall"]),
                      ci(a["recall_ci_low"], a["recall_ci_high"])]
        body.append(b)
    return table(header, body)


def _probe(name, title, p, fprs, primary) -> list[str]:
    lead = f"LR {p['primary_window']}"
    out = [f"### {name}: {title}", "", f"Trained on {cnt(p['n_train'])} dev items ({cnt(p['n_train_errors'])} errors). "
           f"Primary window: {p['primary_window']}."]
    if "baseline" in p:
        t = p["baseline"]["thresholds"]
        out += [f"Reference: {p['baseline']['method']} ({p['baseline']['window']}), dev thresholds "
                + ", ".join(f"{f}: {n3(t[f])}" for f in fprs) + "."]
    out.append("")
    for vk in VARIANTS:
        v = p["variants"][vk]
        out += [f"#### {variant_name(vk, p['primary_window'])}: layer {lay(v['layer'])}, C {gnum(v['C'])}, CV AUROC {n3(v['cv_auroc'])}, "
                "dev thresholds " + ", ".join(f"{f}: {n3(v['thresholds'][f])}" for f in fprs), ""]
        if "baseline" in p:
            rows = [r for sub in SUBSETS for r in _compare_rows(sub, v["heldout"][sub], fprs)]
            out += table(COMPARE_HEADER, rows)
        else:
            rows = []
            for sub in ("triviaqa", "pooled"):
                h = v["heldout"][sub]
                for f in fprs:
                    es, ei = h["entity_swap"], h["in_dist"]
                    a, b = es["at_fpr"][f], ei["at_fpr"][f]
                    g = h["generalisation"] if f == primary else None
                    rows.append([sub, f, cnt(es["n_pos"]), n3(a["recall"]), ci(a["recall_ci_low"], a["recall_ci_high"]),
                                 n3(a["fpr"]), cnt(ei["n_pos"]), n3(b["recall"]),
                                 ci(b["recall_ci_low"], b["recall_ci_high"]), n3(b["fpr"]),
                                 n3(es["auroc"]), ci(es["auroc_ci_low"], es["auroc_ci_high"]),
                                 n3(ei["auroc"]), ci(ei["auroc_ci_low"], ei["auroc_ci_high"]),
                                 n3(g["ratio"]) if g else "", g["status"] if g else ""])
            out += table(["Subset", "FPR target", "Swap errors", "Swap recall", "CI", "Swap FPR", "In-dist errors",
                          "In-dist recall", "CI", "In-dist FPR", "Swap AUROC", "CI", "In-dist AUROC", "CI", "Ratio",
                          "Status"], rows)
    if "baseline" in p:
        out += [f"#### {name}: output baselines, and {lead} against each (Ref = that baseline)", "",
                f"The reference above is the one with the highest dev recall at {primary}.", ""]
        out += table(["Baseline", "Dev recall", "Dev AUROC", "Chosen"],
                     [[base_name(c), n3(c["dev_recall"]), n3(c["dev_auroc"]), yes(c["chosen"])]
                      for c in p["baseline_candidates"]])
        out += table(["Baseline"] + COMPARE_HEADER,
                     [[base_name(c)] + r for c in p["baseline_candidates"] for sub in SUBSETS
                      for r in _compare_rows(sub, c["heldout"][sub], fprs)])
        out += [f"#### {name}: all layers at once against the single layer (Ref = {lead}; report only)", ""]
        out += table(COMPARE_HEADER, [r for sub in SUBSETS
                                      for r in _compare_rows(sub, p["all_layers_vs_primary"][sub], fprs)])
    if "by_edit_type" in p:
        out += [f"#### {name} by edit type and window: LR vs {base_name(p['baseline'])} (report only; no verdict reads these)", "",
                "On the span, the probe reads the edited words themselves, which differ between the error and the "
                "neutral version (section 9): a high span recall can be word recognition, not error detection.", ""]
        rows = [[w, et] + r for w, et, by in ((w, et, p["by_edit_type"][w][et]) for w in ("after32", "span") for et in EDIT_TYPES)
                for r in ([[NA] * (len(COMPARE_HEADER) - 1) + [by["error"]]] if "error" in by
                          else [x for sub in SUBSETS for x in _compare_rows(sub, by[sub], fprs)])]
        out += table(["Window", "Edit type"] + COMPARE_HEADER, rows)
    out += [f"#### {name} layer curve ({p['primary_window']}; held-out recall at {primary})", ""] + _curve(p["layer_curve"])
    return out


def _methods(r, fprs) -> list[str]:
    out = ["## Methods (held-out; thresholds from dev negatives of the same kind)", ""]
    for method in METHODS:
        m = r["methods"][method]
        if m["absent"]:
            out += [f"### {method}: absent (no score rows for it in the input directory)", ""]
            continue
        out += [f"### {method}", ""]
        rows = []
        for x in m["rows"]:
            for kind in ("natural", "planted"):
                e = x[kind]
                if e is None:
                    rows.append([x["window"], lay(x["layer"]), kind, NA] + [NA] * (4 + 3 * len(fprs)))
                    continue
                for sub in SUBSETS:
                    h = e["heldout"][sub]
                    cells = [x["window"], lay(x["layer"]), kind, sub, cnt(h.get("n_pos")), cnt(h.get("n_neg")),
                             n3(h.get("auroc")), ci(h.get("auroc_ci_low"), h.get("auroc_ci_high"))]
                    for f in fprs:
                        a = h.get("at_fpr", {}).get(f, {})
                        cells += [n3(a.get("recall")), ci(a.get("recall_ci_low"), a.get("recall_ci_high")),
                                  n3(a.get("fpr"))]
                    rows.append(cells)
        out += table(["Window", "Layer", "Set", "Subset", "Pos", "Neg", "AUROC", "AUROC CI"]
                     + [c for f in fprs for c in (f"Recall@{f}", "CI", f"FPR@{f}")], rows)
    return out


def _jpp(r, fprs) -> list[str]:
    j = r["jpp_secondary"]
    out = ["## J++ surprise (secondary, no verdict bar)", ""]
    if j["absent"]:
        return out + ["absent (no jpp_surprise span rows in scores.jsonl)", ""]
    out += [f"Layer {lay(j['layer'])}, chosen by dev natural AUROC over the span ("
            + ", ".join(f"L{lay(x['layer'])} {n3(x['auroc'])}" for x in j["dev_auroc_by_layer"]) + ").", ""]
    for kind in ("natural", "planted"):
        for ref in ("output_surprise", "jlens_surprise"):
            c = j[kind][ref]
            title = f"#### {kind} ({j[kind]['window']}): J++ vs {ref}" + ("" if c["layer"] is None else f" (layer {lay(c['layer'])})")
            if c["absent"]:
                out += [title + ": absent", ""]
                continue
            out += [title, ""] + table(COMPARE_HEADER, [x for sub in SUBSETS for x in _compare_rows(sub, c["heldout"][sub], fprs)])
    return out


def _signs(r) -> list[str]:
    rows = [[x["method"], x["window"], lay(x["layer"]), sub, cnt(x[sub]["k"]), cnt(x[sub]["n"]), cnt(x[sub]["ties"]),
             pval(x[sub]["p"])] for x in r["planted_sign_counts"] for sub in SUBSETS]
    return (["## Planted pairs: error scored above neutral (held-out, exact sign test)", ""]
            + table(["Method", "Window", "Layer", "Subset", "k", "n (no ties)", "Ties", "p"], rows))


def _cv(r) -> list[str]:
    out = ["## Correct-value arm (top-10 readout: correct value vs matched distractor)", ""]
    rows = []
    for lens in LENSES:
        a = r["correct_value"][lens]
        if a["absent"]:
            rows.append([lens, NA, "absent"] + [NA] * 6)
            continue
        for x in a["rows"]:
            for split in ("dev", "heldout"):
                h = x[split]
                if h is None:
                    rows.append([lens, lay(x["layer"]), split] + [NA] * 6)
                    continue
                rows.append([lens, lay(x["layer"]), split, cnt(h["n"]), cnt(h["n_questions"]), n3(h["correct_share"]),
                             n3(h["distractor_share"]), n3(h["diff"]), ci(h["ci_low"], h["ci_high"])])
    return out + table(["Lens", "Layer", "Split", "Items", "Questions", "Correct", "Distractor", "Diff", "95% CI"], rows)


def render(results: dict) -> str:
    cfg = results["config"]
    fprs = [f"{f:g}" for f in cfg["fprs"]]
    primary = f"{cfg['primary_fpr']:g}"
    lines = ["# Error probes: pre-registered analysis report", ""]
    lines += _verdicts(results)
    lines += _counts(results)
    lines += ["## Probes", "",
              "Thresholds: LR from out-of-fold dev negative scores (each model's scores standardised by its own "
              "training rows); DoM (no CV, at the LR layer) from in-sample dev "
              "negative scores; per-source rows use the pooled thresholds. Ref = the output baseline chosen on dev "
              "for that comparison, unless a table says otherwise.", ""]
    p = results["probes"]
    lines += _probe("P_nat", "natural errors (primary)", p["P_nat"], fprs, primary)
    lines += _probe("P_plant", "planted pairs, all types", p["P_plant"], fprs, primary)
    lines += _probe("P_gen", "trained on number change + negation, tested on entity swap", p["P_gen"], fprs, primary)
    lines += _methods(results, fprs)
    lines += _jpp(results, fprs)
    lines += _signs(results)
    lines += _cv(results)
    lines.append(f"Configuration: layers {', '.join(lay(x) for x in cfg['layers'])}; J-lens layer {lay(cfg['jlens_layer'])}; "
                 f"C grid {', '.join(gnum(c) for c in cfg['c_grid'])}; {cnt(cfg['folds'])} folds; seed {cnt(cfg['seed'])}; "
                 f"generalisation ratio {n3(cfg['gen_ratio'])}.")
    return "\n".join(lines) + "\n"
