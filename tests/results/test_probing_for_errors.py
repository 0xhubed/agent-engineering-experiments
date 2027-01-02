"""The published tables of results/probing-for-errors must give the published numbers."""
import csv
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

RELEASE = Path(__file__).resolve().parents[2] / "results/probing-for-errors"
spec = importlib.util.spec_from_file_location("verify_error_probes", RELEASE / "verify.py")
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)


@pytest.fixture(scope="module")
def tables():
    return verify.read(RELEASE / "items.csv"), verify.read(RELEASE / "correct_value.csv")


@pytest.fixture(scope="module")
def headline(tables):
    return verify.headline(*tables)


@pytest.fixture(scope="module")
def results():
    return json.loads((RELEASE / "results.json").read_text(encoding="utf-8"))


def test_headline_equals_results_json(headline, results):
    want = verify.published(results)
    assert headline.keys() == want.keys() and len(want) > 100
    off = {k: (headline[k], want[k]) for k in want if abs(headline[k] - want[k]) > 1e-9}
    assert off == {}


@pytest.mark.parametrize("key,value", [  # the figures in the README, rounded as there
    ("natural | probe_natural | pooled | recall", 71.2), ("natural | probe_natural | pooled | false alarms", 3.1),
    ("natural | output_mean_entropy_answer | pooled | recall", 45.8),
    ("natural | output_mean_entropy_answer | pooled | false alarms", 3.3),
    ("natural | probe_natural | pooled | auroc", 94.4), ("natural | output_mean_entropy_answer | pooled | auroc", 87.3),
    ("transfer | triviaqa | entity_swap | recall", 57.6), ("transfer | triviaqa | trained kinds | recall", 82.2),
    ("planted | probe_planted | pooled | recall", 79.2), ("planted | self_check | pooled | recall", 59.6),
    ("lens | jpp_L44 | heldout | correct", 11.1), ("lens | jpp_L44 | heldout | distractor", 3.6),
])
def test_figures_in_the_readme(headline, key, value):
    assert round(100 * headline[key], 1) == value


def test_group_sizes(headline):
    assert headline["natural | pooled | wrong answers"] == 681
    assert headline["natural | pooled | right answers"] == 509
    assert headline["lens | jpp_L44 | heldout | n"] == 805


def test_exploratory_file_is_current(tables):
    """Point values exactly; the intervals come from the same seed, so they match too."""
    stored = json.loads((RELEASE / "exploratory.json").read_text(encoding="utf-8"))
    assert stored["note"].startswith("Exploratory, not pre-registered")
    got, want = verify.flat(verify.exploratory(*tables)), verify.flat(stored)
    assert got.keys() == want.keys()
    for k, v in want.items():
        assert got[k] == (pytest.approx(v, abs=1e-9) if isinstance(v, float) else v), k


def test_command_line_reports_a_changed_score(tmp_path):
    for f in ("items.csv", "correct_value.csv", "results.json", "verify.py"):
        shutil.copy(RELEASE / f, tmp_path / f)
    run = lambda: subprocess.run([sys.executable, "verify.py"], cwd=tmp_path, capture_output=True, text=True)  # noqa: E731
    ok = run()
    assert ok.returncode == 0 and "DIFFERENT" not in ok.stdout
    with (tmp_path / "items.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    flipped = next(r for r in rows if r["split"] == "heldout" and r["kind"] == "natural")
    flipped["label"] = str(1 - int(flipped["label"]))
    with (tmp_path / "items.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    bad = run()
    assert bad.returncode == 1 and "DIFFERENT" in bad.stdout


def test_resampled_recall_equals_the_plain_rule():
    """The fast version of "set the cut anew in each resample" against a literal one, with ties."""
    rng = np.random.default_rng(0)
    for decimals in (0, 1, 6):
        wrong = rng.random(90) < 0.35
        s = np.round(rng.normal(size=90) + wrong, decimals)
        w = np.stack([np.bincount(rng.integers(0, 90, 90), minlength=90) for _ in range(40)])
        fast = verify._recall_at_own_cut(s, wrong, w)
        for row, got in zip(w, fast):
            score, label = np.repeat(s, row), np.repeat(wrong, row)
            t = verify.threshold(score[~label])
            assert got == pytest.approx(np.mean(score[label] >= t), abs=1e-12)


def test_code_snapshot_matches_the_published_checksums(tmp_path):
    spec = importlib.util.spec_from_file_location("check_code", RELEASE / "check_code.py")
    check_code = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check_code)
    r = check_code.check(RELEASE / "code", check_code.CHECKSUMS)
    assert r["differ"] == [] and set(r["missing"]) <= set(check_code.NOT_PUBLISHED)
    assert len(r["match"]) + len(r["missing"]) == 105
    changed = tmp_path / "code"
    shutil.copytree(RELEASE / "code", changed)
    (changed / "configs/analysis.json").write_text("{}", encoding="utf-8")
    assert check_code.check(changed, check_code.CHECKSUMS)["differ"] == ["configs/analysis.json"]
