"""End-to-end analysis on the synthetic fixture (spec section 8), plus the report golden."""
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from error_probes import analysis, report
from error_probes.fixture import make_fixture

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "tests/golden/report_signal.md"


def test_cfg() -> dict:
    """Frozen config with the fixture's layers and a smaller bootstrap (tests only, rulings R3)."""
    cfg = json.loads((ROOT / "configs/analysis.json").read_text(encoding="utf-8"))
    cfg.update(layers=[0, 4, 8], jlens_layer=4)
    cfg["bootstrap"] = dict(cfg["bootstrap"], n=500)
    return cfg


test_cfg.__test__ = False  # a helper, not a test


@pytest.fixture(scope="module")
def signal_results(tmp_path_factory):
    d = tmp_path_factory.mktemp("signal")
    make_fixture(d)
    return analysis.run(d, test_cfg())


@pytest.fixture(scope="module")
def null_results(tmp_path_factory):
    d = tmp_path_factory.mktemp("null")
    # 1500 questions: at 400, noise alone can lift a no-signal recall over the 10% floor
    make_fixture(d, signal=0.0, n_questions=1500)
    return analysis.run(d, _fast_cfg())


def test_fixture_writes_the_four_inputs(tmp_path):
    make_fixture(tmp_path, n_questions=40)
    for name in ("items.jsonl", "scores.jsonl", "cv_hits.jsonl", "features/L0.npz", "features/L4.npz", "features/L8.npz"):
        assert (tmp_path / name).exists(), name
    items = [json.loads(l) for l in (tmp_path / "items.jsonl").read_text().splitlines()]
    assert {i["source"] for i in items} == {"popqa", "triviaqa"}
    assert {i["split"] for i in items} == {"dev", "heldout"}
    assert {i["kind"] for i in items} == {"natural", "planted_error", "planted_neutral"}
    nc = [i for i in items if i["edit_type"] == "number_change"]
    assert nc and {i["source"] for i in nc} == {"triviaqa"}
    f = np.load(tmp_path / "features/L4.npz")
    assert f["span_mean"].shape == f["after32_mean"].shape == (len(items), 16)
    # deterministic from seed
    other = tmp_path / "again"
    make_fixture(other, n_questions=40)
    for name in ("items.jsonl", "scores.jsonl", "cv_hits.jsonl"):
        assert (tmp_path / name).read_bytes() == (other / name).read_bytes()


def test_compare_rows_numbers():
    cfg = {"fprs": [0.05], "bootstrap": {"n": 200, "seed": 0}}
    y = np.array([1, 1, 1, 1, 0, 0])
    g = np.array(["a", "b", "c", "d", "e", "f"])
    a = np.array([5.0, 5.0, 5.0, 0.0, 0.0, 2.0])
    b = np.array([5.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    row = analysis._compare_rows(cfg, y, g, a, {0.05: 1.0}, b, {0.05: 1.0})
    r = row["at_fpr"]["0.05"]
    assert (row["n_pos"], row["n_neg"], row["n_questions"]) == (4, 2, 6)
    assert r["recall"] == 0.75 and r["baseline_recall"] == 0.25 and r["diff"] == 0.5
    assert r["fpr"] == 0.5 and r["baseline_fpr"] == 0.0
    assert r["ci_low"] <= r["diff"] <= r["ci_high"]


def test_fixture_with_signal_gives_probe_adds(signal_results):
    r = signal_results
    json.dumps(r, allow_nan=False)  # plain JSON, no NaN
    v = r["verdicts"]
    assert v["probe"]["label"] == "PROBE ADDS"
    assert r["probes"]["P_nat"]["variants"]["lr_span"]["layer"] == 4
    assert v["probe"]["natural"]["diff"] >= 0.10 and v["probe"]["natural"]["ci_low"] > 0
    assert v["generalisation"]["status"] == "PASSED"
    # R20: standardised OOF thresholds transfer to the refit model
    fpr = r["probes"]["P_nat"]["variants"]["lr_span"]["heldout"]["pooled"]["at_fpr"]["0.05"]["fpr"]
    assert 0.02 <= fpr <= 0.09
    assert v["probe"]["natural_fpr"]["probe"] == fpr
    assert v["correct_value"]["label"] == "SEEN" and v["correct_value"]["layer"] == 4
    assert r["methods"]["sampling_disagreement"] == {"absent": True}
    assert r["methods"]["llm_judge"] == {"absent": True}
    # layer curve at the chosen layer and C reproduces the selection's CV AUROC
    p = r["probes"]["P_nat"]
    row = next(x for x in p["layer_curve"] if x["layer"] == 4)
    assert row["cv_auroc"] == pytest.approx(p["variants"]["lr_span"]["cv_auroc"])


def test_fixture_without_signal_gives_no_gain(null_results):
    v = null_results["verdicts"]
    assert v["probe"]["label"] == "NO GAIN"
    assert v["correct_value"]["label"] == "NOT SEEN"
    assert v["generalisation"]["status"] == "NOT EVALUABLE"


def test_report_golden(signal_results):
    text = report.render(signal_results)
    assert text == report.render(json.loads(json.dumps(signal_results, sort_keys=True)))  # order-independent
    assert text.splitlines()[2].startswith("## Verdicts")
    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(text, encoding="utf-8")
    assert text == GOLDEN.read_text(encoding="utf-8")


def test_script_writes_results_and_report(tmp_path):
    inp, out = tmp_path / "in", tmp_path / "out"
    make_fixture(inp, n_questions=200)
    cfg = test_cfg()
    cfg["c_grid"] = [0.01, 1.0]
    cfg["bootstrap"]["n"] = 200
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/30_analyse.py"), "--input", str(inp), "--out", str(out), "--config", str(cfg_path)],
        check=True, capture_output=True, text=True)
    res = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert res["verdicts"]["probe"]["label"] in {"PROBE ADDS", "PLANTED ONLY", "NO GAIN"}
    assert (out / "report.md").read_text(encoding="utf-8") == report.render(res)


# ---------------------------------------------------------------- fix round 2

def _perturb_heldout(root: Path, seed=99) -> None:
    """Rewrite only held-out rows: flip natural labels, replace features with shifted noise,
    randomise scores, swap correct/distractor hits (dropping rows that are no longer errors)."""
    rng = np.random.default_rng(seed)
    items = [json.loads(l) for l in (root / "items.jsonl").read_text().splitlines()]
    ho = {it["item_id"] for it in items if it["split"] == "heldout"}
    for it in items:
        if it["split"] == "heldout" and it["kind"] == "natural":
            it["label"] = 1 - it["label"]
    (root / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    for f in sorted((root / "features").glob("L*.npz")):
        z = dict(np.load(f))
        m = np.isin(z["item_ids"], sorted(ho))
        for k in ("span_mean", "after32_mean"):
            z[k][m] = rng.normal(size=(int(m.sum()), z[k].shape[1])) * 5 + 3
        np.savez(f, **z)
    sc = [json.loads(l) for l in (root / "scores.jsonl").read_text().splitlines()]
    for r in sc:
        if r["item_id"] in ho:
            r["score"] = float(rng.normal() * 10)
    (root / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in sc))
    lab = {i["item_id"]: i["label"] for i in items}
    cv = [json.loads(l) for l in (root / "cv_hits.jsonl").read_text().splitlines()]
    cv = [r for r in cv if lab[r["item_id"]] == 1]
    for r in cv:
        if r["item_id"] in ho:
            r["correct_hit"], r["distractor_hit"] = r["distractor_hit"], not r["correct_hit"]
    (root / "cv_hits.jsonl").write_text("".join(json.dumps(r) + "\n" for r in cv))


def _dev_choices(r: dict) -> dict:
    out = {}
    for p in ("P_nat", "P_plant", "P_gen"):
        P = r["probes"][p]
        out[f"{p}.cv_table"] = P["cv_table"]
        out[f"{p}.curve_cv"] = [(x["layer"], x["cv_auroc"], x["cv_best_auroc"], x["cv_best_C"]) for x in P["layer_curve"]]
        for vk, v in P["variants"].items():
            out[f"{p}.{vk}"] = (v["layer"], v["C"], v["cv_auroc"], v["thresholds"])
        if "baseline" in P:
            out[f"{p}.baseline"] = P["baseline"]
            out[f"{p}.candidates"] = [{k: v for k, v in c.items() if k != "heldout"} for c in P["baseline_candidates"]]
    for m, M in r["methods"].items():
        if not M["absent"]:
            out[f"methods.{m}"] = [(x["layer"], x["window"], x["natural"]["thresholds"], x["planted"]["thresholds"])
                                   for x in M["rows"]]
    j = r["jpp_secondary"]
    out["jpp"] = (j["layer"], j["dev_auroc_by_layer"])
    c = r["verdicts"]["correct_value"]
    out["correct_value"] = (c["layer"], c["dev_diff"])
    out["correct_value.dev"] = [[x["dev"] for x in r["correct_value"][lens]["rows"]] for lens in ("jpp", "jlens", "logit_lens")]
    return out


def test_dev_choices_do_not_depend_on_heldout_rows(tmp_path):
    cfg = test_cfg()
    cfg["bootstrap"]["n"] = 200
    a, b = tmp_path / "a", tmp_path / "b"
    make_fixture(a, n_questions=200)
    make_fixture(b, n_questions=200)
    _perturb_heldout(b)
    ra, rb = analysis.run(a, cfg), analysis.run(b, cfg)
    ca, cb = _dev_choices(ra), _dev_choices(rb)
    assert [k for k in ca if ca[k] != cb[k]] == []
    # the perturbation reached the held-out results
    assert ra["probes"]["P_nat"]["variants"]["lr_span"]["heldout"] != rb["probes"]["P_nat"]["variants"]["lr_span"]["heldout"]


def test_bootstrap_is_paired():
    # a flags 10 of 20 positives, b flags 8 of the same 10: every resample has diff >= 0
    cfg = {"fprs": [0.05], "bootstrap": {"n": 2000, "seed": 3}}
    n = 20
    y, g = np.ones(n, dtype=int), np.array([f"q{i}" for i in range(n)])
    a = np.where(np.arange(n) < 10, 1.0, 0.0)
    b = np.where(np.arange(n) < 8, 1.0, 0.0)
    r = analysis._compare_rows(cfg, y, g, a, {0.05: 0.5}, b, {0.05: 0.5})["at_fpr"]["0.05"]
    assert r["diff"] == pytest.approx(0.1)
    assert r["ci_low"] == 0.0 and r["ci_high"] <= 0.25
    # an unpaired bootstrap (a and b resampled independently) would straddle 0 widely
    rng = np.random.default_rng(3)
    ua = np.array([(a[rng.integers(0, n, n)] >= 0.5).mean() for _ in range(2000)])
    ub = np.array([(b[rng.integers(0, n, n)] >= 0.5).mean() for _ in range(2000)])
    assert np.percentile(ua - ub, 2.5) < -0.1


def test_duplicate_cv_rows_are_rejected(tmp_path):
    make_fixture(tmp_path, n_questions=20)
    p = tmp_path / "cv_hits.jsonl"
    first = p.read_text().splitlines()[0]
    p.write_text(p.read_text() + first + "\n")
    with pytest.raises(ValueError, match="duplicate cv_hits row"):
        analysis.Data(tmp_path, [0, 4, 8])


def test_pooled_comparison_without_positives_names_the_comparison():
    row = {"recall": None, "baseline_recall": None, "diff": None, "ci_low": None, "ci_high": None}
    with pytest.raises(ValueError, match="P_nat"):
        analysis._comparison({"pooled": {"at_fpr": {"0.05": row}}}, {"primary_fpr": 0.05}, "P_nat")


def test_report_renders_generalisation_note(signal_results):
    r = copy.deepcopy(signal_results)
    r["verdicts"]["generalisation"]["note"] = "no held-out TriviaQA rows"
    assert "Note: no held-out TriviaQA rows" in report.render(r)


def test_calibration_warning(signal_results):
    clean = copy.deepcopy(signal_results)
    for k in ("natural_fpr", "planted_fpr"):
        clean["verdicts"]["probe"][k] = {"probe": 0.05, "baseline": 0.05}
    clean["verdicts"]["generalisation"].update(fpr_entity_swap=0.05, fpr_in_dist=0.05)
    assert "CALIBRATION WARNING" not in report.render(clean)
    r = copy.deepcopy(clean)
    r["verdicts"]["probe"]["natural_fpr"]["baseline"] = 0.12
    r["verdicts"]["generalisation"]["fpr_in_dist"] = 0.101
    text = report.render(r)
    assert text.count("CALIBRATION WARNING") == 2
    assert "CALIBRATION WARNING (natural): baseline held-out FPR 0.120 > 0.100" in text
    assert "CALIBRATION WARNING (generalisation): number change + negation held-out FPR 0.101 > 0.100" in text
    r = copy.deepcopy(clean)
    r["verdicts"]["probe"]["planted_fpr"]["probe"] = 0.10  # at 2 x primary: no warning
    assert "CALIBRATION WARNING" not in report.render(r)


def test_read_jsonl_splits_on_newline_only(tmp_path):
    p = tmp_path / "x.jsonl"
    rows = [{"item_id": "a b\u0085c"}, {"item_id": "d"}]
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    assert analysis._read_jsonl(p) == rows


# ---------------------------------------------------------------- final fix wave

def _walk(x, path=""):
    if isinstance(x, dict):
        yield path, x
        for k, v in x.items():
            yield from _walk(v, f"{path}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _walk(v, f"{path}[{i}]")


def test_every_recall_and_auroc_has_an_interval(signal_results):
    """I4a: draft section 5 asks for clustered-bootstrap intervals on every recall and AUROC."""
    checked = 0
    for path, d in _walk(signal_results):
        for key in ("recall", "auroc", "baseline_recall", "baseline_auroc"):
            if key in d and not path.startswith((".verdicts", ".correct_value", ".jpp_secondary.dev_auroc_by_layer")):
                lo, hi = d[f"{key}_ci_low"], d[f"{key}_ci_high"]
                if d[key] is not None and lo is not None:
                    assert lo - 1e-12 <= d[key] <= hi + 1e-12 or key.endswith("auroc"), (path, key, d)
                    assert lo <= hi
                checked += 1
    assert checked > 500
    nat = signal_results["probes"]["P_nat"]["variants"]["lr_span"]["heldout"]["pooled"]
    assert nat["auroc_ci_low"] < nat["auroc"] < nat["auroc_ci_high"]
    r = nat["at_fpr"]["0.05"]
    assert r["recall_ci_low"] < r["recall"] < r["recall_ci_high"]


def test_planted_by_edit_type_is_reported(signal_results):
    """I3: P_plant and its baseline per edit type and window, paired difference with CI; no verdict uses it."""
    assert set(signal_results["probes"]["P_plant"]["by_edit_type"]) == {"span", "after32"}
    by = signal_results["probes"]["P_plant"]["by_edit_type"]["after32"]
    assert set(by) == {"entity_swap", "number_change", "negation"}
    for et, t in by.items():
        r = t["pooled"]["at_fpr"]["0.05"]
        assert t["pooled"]["n_pos"] > 0 and r["diff"] is not None and r["ci_low"] <= r["diff"] <= r["ci_high"]
        assert t["pooled"]["auroc_ci_low"] is not None and r["baseline_recall_ci_low"] is not None
    assert by["number_change"]["popqa"]["n_pos"] == 0  # number changes are TriviaQA only
    text = report.render(signal_results)
    assert f"P_plant by edit type and window: LR vs {report.base_name(signal_results['probes']['P_plant']['baseline'])} (report only" in text
    assert "| after32 | negation | pooled | 0.05 |" in text and "| span | negation | pooled | 0.05 |" in text


def test_results_record_library_versions(signal_results):
    import sklearn

    assert signal_results["versions"]["scikit-learn"] == sklearn.__version__ == "1.9.1"


def _fast_cfg():
    cfg = test_cfg()
    cfg["bootstrap"]["n"] = 200
    return cfg


def test_fixture_with_planted_only_signal_gives_planted_only(tmp_path):
    """M6: signal in the planted pairs' features, none in natural items."""
    make_fixture(tmp_path, natural_signal=0.0)
    v = analysis.run(tmp_path, _fast_cfg())["verdicts"]
    assert v["probe"]["label"] == "PLANTED ONLY"
    assert v["probe"]["natural"]["diff"] < 0.10 and v["probe"]["planted"]["ci_low"] > 0


def test_fixture_without_entity_swap_signal_fails_generalisation(tmp_path):
    """M6: signal for number change and negation, none for entity swap -> P_gen FAILED."""
    make_fixture(tmp_path, swap_signal=0.0)
    g = analysis.run(tmp_path, _fast_cfg())["verdicts"]["generalisation"]
    assert g["status"] == "FAILED"
    assert g["recall_in_dist"] >= g["floor"] and g["ratio"] < g["required_ratio"]


# ---------------------------------------------------------------- R33 strongest baseline, R34 all layers

def test_strong_self_check_baseline_blocks_probe_adds(tmp_path):
    """R33: a self-check as strong as the probe (signal 2.0): the probe beats output surprise by far, but not
    the strongest dev baseline -> not PROBE ADDS."""
    make_fixture(tmp_path, p_true_signal=2.0)
    r = analysis.run(tmp_path, _fast_cfg())
    v = r["verdicts"]["probe"]
    assert v["label"] == "NO GAIN"
    assert v["natural_baseline"] == v["planted_baseline"] == {"method": "p_true", "window": "answer"}
    by = {(c["method"], c["window"]): c for c in r["probes"]["P_nat"]["baseline_candidates"]}
    assert [k for k, c in by.items() if c["chosen"]] == [("p_true", "answer")]
    surprise = by[("output_surprise", "span")]["heldout"]["pooled"]["at_fpr"]["0.05"]
    assert surprise["diff"] >= 0.10 and surprise["ci_low"] > 0  # the old rule would have said PROBE ADDS


def test_baseline_choice_is_the_best_dev_recall(signal_results):
    for p in ("P_nat", "P_plant"):
        P = signal_results["probes"][p]
        cands = P["baseline_candidates"]
        name = "natural" if p == "P_nat" else "planted"
        assert [[c["method"], c["window"]] for c in cands] == test_cfg()["baseline_candidates"][name]
        chosen = [c for c in cands if c["chosen"]]
        assert len(chosen) == 1 and chosen[0]["dev_recall"] == max(c["dev_recall"] for c in cands)
        assert P["baseline"]["method"] == chosen[0]["method"] and P["baseline"]["window"] == chosen[0]["window"]
        assert P["variants"][analysis.primary(test_cfg(), name)]["heldout"] == chosen[0]["heldout"]


def test_baseline_ties_go_to_dev_auroc_then_config_order(tmp_path):
    make_fixture(tmp_path, n_questions=40)
    cfg = _fast_cfg()
    d = analysis.Data(tmp_path, cfg["layers"])
    train, ho = d.mask("dev", analysis.NATURAL), d.mask("heldout", analysis.NATURAL)
    keys = [(m, None, w) for m, w in cfg["baseline_candidates"]["natural"]]
    for k in keys:  # identical scores: everything ties
        d.scores[k] = d.scores[keys[0]].copy()
    assert analysis._choose_baseline(d, cfg, train, ho, "natural")[0] == 0
    # same recall (no error reaches the threshold), better AUROC in the third
    y = d.label
    for k in keys:
        d.scores[k] = np.where(y == 1, -1.0, 0.0)
    d.scores[keys[2]] = np.where(y == 1, 0.0, np.linspace(-1, 1, len(y)))
    best, cands = analysis._choose_baseline(d, cfg, train, ho, "natural")
    assert {c["dev_recall"] for c in cands} == {0.0} and best == 2


def test_missing_baseline_candidate_is_an_error(tmp_path):
    make_fixture(tmp_path, n_questions=60)
    p = tmp_path / "scores.jsonl"
    rows = [l for l in p.read_text().splitlines() if json.loads(l)["method"] != "p_true"]
    p.write_text("\n".join(rows) + "\n")
    d = analysis.Data(tmp_path, [0, 4, 8])
    with pytest.raises(ValueError, match=r"baseline candidate p_true \(answer\)"):
        analysis._choose_baseline(d, _fast_cfg(), d.mask("dev", analysis.NATURAL), d.mask("heldout", analysis.NATURAL), "natural")


def test_all_layers_probe_is_reported_and_decides_nothing(signal_results):
    p = signal_results["probes"]["P_nat"]
    v = p["variants"]["lr_all_layers"]
    assert v["C"] in [pytest.approx(c / 3) for c in test_cfg()["c_grid"]]  # grid scaled by the 3 layers
    assert v["layer"] is None and v["cv_auroc"] > 0.8  # finds the layer-4 signal without choosing a layer
    r = v["heldout"]["pooled"]["at_fpr"]["0.05"]
    assert r["fpr"] <= 0.10
    assert signal_results["verdicts"]["probe"]["natural"]["probe_recall"] == \
        p["variants"]["lr_span"]["heldout"]["pooled"]["at_fpr"]["0.05"]["recall"]
    vs = p["all_layers_vs_primary"]["pooled"]["at_fpr"]["0.05"]
    assert vs["diff"] == pytest.approx(r["recall"] - signal_results["verdicts"]["probe"]["natural"]["probe_recall"])
    assert "lr_all_layers" in signal_results["probes"]["P_gen"]["variants"]


# ---------------------------------------------------------------- R35 planted probes read after the edit

def test_primary_windows_and_planted_candidates():
    cfg = test_cfg()
    assert cfg["primary_window"] == {"natural": "span", "planted": "after32"}
    nat, plant = cfg["baseline_candidates"]["natural"], cfg["baseline_candidates"]["planted"]
    assert plant[:5] == nat and len(nat) == 5
    assert plant[5:] == [[m, "after32"] for m in ("output_surprise", "output_max_entropy", "output_mean_entropy")]


def test_planted_verdict_and_generalisation_read_after_the_edit(signal_results):
    r, p = signal_results, signal_results["probes"]
    v = r["verdicts"]
    assert {k: p[k]["primary_window"] for k in p} == {"P_nat": "span", "P_plant": "after32", "P_gen": "after32"}
    at = lambda probe, var, sub="pooled": p[probe]["variants"][var]["heldout"][sub]  # noqa: E731
    assert v["probe"]["planted"]["probe_recall"] == at("P_plant", "lr_after32")["at_fpr"]["0.05"]["recall"]
    assert v["probe"]["natural"]["probe_recall"] == at("P_nat", "lr_span")["at_fpr"]["0.05"]["recall"]
    gen = at("P_gen", "lr_after32", "triviaqa")
    assert v["generalisation"]["recall_in_dist"] == gen["in_dist"]["at_fpr"]["0.05"]["recall"]
    assert v["generalisation"]["recall_heldout_type"] == gen["entity_swap"]["at_fpr"]["0.05"]["recall"]
    # layer curve of a planted probe is on its primary window
    row = next(x for x in p["P_plant"]["layer_curve"] if x["layer"] == p["P_plant"]["variants"]["lr_after32"]["layer"])
    assert row["cv_auroc"] == pytest.approx(p["P_plant"]["variants"]["lr_after32"]["cv_auroc"])
    assert (r["jpp_secondary"]["natural"]["window"], r["jpp_secondary"]["planted"]["window"]) == ("span", "after32")
    for kind, w in (("natural", "span"), ("planted", "after32")):  # J++ surprise is compared on the same window
        j = r["jpp_secondary"]
        row = next(x for x in r["methods"]["jpp_surprise"]["rows"] if (x["layer"], x["window"]) == (j["layer"], w))
        assert j[kind]["output_surprise"]["heldout"]["pooled"]["auroc"] == row[kind]["heldout"]["pooled"]["auroc"]
    text = report.render(r)
    assert "#### LR after32 (primary): layer" in text and "#### LR span (primary): layer" in text


def test_recognising_the_edited_words_is_not_planted_only(tmp_path):
    """R35: features that separate error from neutral on the edited tokens but not after them. The span probe
    wins by far; the verdict does not count it."""
    make_fixture(tmp_path, natural_signal=0.0, planted_after_signal=0.0, n_questions=1500)
    r = analysis.run(tmp_path, _fast_cfg())
    assert r["verdicts"]["probe"]["label"] == "NO GAIN"
    assert r["verdicts"]["generalisation"]["status"] == "NOT EVALUABLE"
    span = r["probes"]["P_plant"]["variants"]["lr_span"]["heldout"]["pooled"]["at_fpr"]["0.05"]
    assert span["diff"] >= 0.10 and span["ci_low"] > 0  # the old rule would have said PLANTED ONLY
    P = r["probes"]["P_plant"]
    for et in analysis.EDIT_TYPES:  # the table by edit type keeps the two windows apart
        by = {w: P["by_edit_type"][w][et]["pooled"]["auroc"] for w in ("span", "after32")}
        assert by["span"] > 0.8 and by["after32"] < 0.65, (et, by)
    assert P["variants"]["lr_all_layers"]["cv_auroc"] < 0.6  # all layers, but on the primary window


def test_extra_score_files_are_read(tmp_path):
    """The sampling and LLM-judge stages add scores_<method>.jsonl; sampling covers natural items only."""
    make_fixture(tmp_path)
    items = [json.loads(l) for l in (tmp_path / "items.jsonl").read_text().splitlines()]
    row = lambda i, m, s: json.dumps({"item_id": i["item_id"], "method": m, "layer": None, "window": "answer", "score": s})  # noqa: E731
    (tmp_path / "scores_sampling_disagreement.jsonl").write_text("".join(
        row(i, "sampling_disagreement", 0.8 * i["label"]) + "\n" for i in items if i["kind"] == "natural"))
    (tmp_path / "scores_llm_judge.jsonl").write_text("".join(row(i, "llm_judge", float(i["label"])) + "\n" for i in items))
    r = analysis.run(tmp_path, _fast_cfg())
    s, j = (r["methods"][m]["rows"] for m in ("sampling_disagreement", "llm_judge"))
    assert len(s) == len(j) == 1 and s[0]["planted"] is None and j[0]["planted"] is not None
    assert s[0]["natural"]["heldout"]["pooled"]["auroc"] == 1.0
    assert "### sampling_disagreement\n" in report.render(r)
    with (tmp_path / "scores_llm_judge.jsonl").open("a") as f:
        f.write(row(items[0], "llm_judge", 1.0) + "\n")
    with pytest.raises(ValueError, match="duplicate score row"):
        analysis.Data(tmp_path, [0, 4, 8])
