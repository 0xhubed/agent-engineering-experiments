"""J++ expert weights, readout evaluation and the pre-freeze check scripts, on the tiny model."""
import json
import os
from pathlib import Path

import pytest
import torch

from tests.fixtures.readout_items import write_items
from tests.fixtures.tiny import tiny_gemma4_unified, tiny_tokenizer
from tests.test_gpu_scripts import FIT_PROMPTS, script_main

ROOT = Path(__file__).resolve().parent.parent
RIGHT = {"multihop": 10, "multilingual": 9}  # poetry: none right


@pytest.fixture(scope="module")
def lm():
    from error_probes.lens_model import real_path_lens_model
    return real_path_lens_model(tiny_gemma4_unified(), tiny_tokenizer())


@pytest.fixture(scope="module")
def items_dir(tmp_path_factory, lm):
    d = tmp_path_factory.mktemp("items")
    write_items(d, lm, RIGHT)
    return d


@pytest.fixture(scope="module")
def weights_run(tmp_path_factory, items_dir):
    d = tmp_path_factory.mktemp("jppw")
    (d / "prompts.json").write_text(json.dumps(FIT_PROMPTS))
    mp = pytest.MonkeyPatch()
    fit = ["--tiny", "--layers", "0,2", "--max-seq-len", "24", "--skip-first-n-positions", "2", "--prompts-json",
           d / "prompts.json", "--num-prompts", "4"]
    script_main("20_jpp_fit.py", "--stage", "router", *fit, "--num-clusters", "4", "--projection-dim", "4", "--out",
                d / "router", monkeypatch=mp)
    script_main("20_jpp_fit.py", "--stage", "shard", *fit, "--router", d / "router/router.pt", "--out", d / "shards",
                monkeypatch=mp)
    shard = next((d / "shards").glob("*/*/shard0of1"))
    script_main("20_jpp_fit.py", "--stage", "merge", "--tiny", "--layers", "0,2", "--shard-dirs", shard,
                "--num-clusters", "4", "--min-kept-positions", "1", "--merge-device", "cpu", "--out", d / "experts",
                monkeypatch=mp)
    script_main("21_jpp_weights.py", "--tiny", "--experts", d / "experts/experts.pt", "--data-dir", items_dir,
                "--export-layer", "2", "--out", d / "lens", monkeypatch=mp)
    mp.undo()
    return d, shard


def test_weights_end_to_end_tiny(weights_run):
    from error_probes.capture import lens_matrices
    from workspace_lens.fitting.condense_experts import ExpertJacobians, ExpertWeighting

    d, shard = weights_run
    mats, meta = lens_matrices(d / "lens/jpp_lens.pt", 4, 64)
    assert sorted(mats) == [0, 2] and meta["format"] == "BaseLens.save" and meta["file_dtypes"] == ["float32"]
    w = ExpertWeighting.load(d / "lens/expert_weights.json").weights_L_dict_E
    experts = ExpertJacobians.load(str(d / "experts/experts.pt")).experts_L_dict_EFN
    for l in (0, 2):  # the lens is the weighted sum of its experts
        assert torch.allclose(mats[l], torch.einsum("e,efn->fn", w[l].float(), experts[l].float()), atol=1e-5)
    one = torch.load(d / "lens/jpp_layer2.jlens.pt", weights_only=True)
    assert set(one) == {"J", "n_prompts", "source_layers", "d_model"} and one["source_layers"] == [2]
    assert one["n_prompts"] == 4 and one["d_model"] == 64 and torch.equal(one["J"][2], mats[2])
    assert one["J"][2].dtype == torch.float32
    s = json.loads((d / "lens/stamp.json").read_text())
    r = s["recall_at_10"]
    assert set(r) == {"jpp", "pooled", "logit_lens"} and all(0 <= v <= 1 for v in r.values())
    assert s["fit_shown_to_work"] is (r["jpp"] > r["logit_lens"])
    assert s["code_commit"] and s["jpp_commit"] and len(s["experts_sha256"]) == 64
    for f in ("model_correctness.csv", "ranks.csv", "recall.csv"):
        assert (d / "lens" / f).stat().st_size > 0
    fit = json.loads((shard / "stamp.json").read_text())
    assert fit["seconds_fit"] > 0 and "peak_gpu_bytes" in fit


def test_recall_is_the_mean_over_the_kept_tasks(weights_run):
    import pandas as pd

    df = pd.read_csv(weights_run[0] / "lens/recall.csv")
    df = df[(df["k"] == 10) & (df["weighting"] == "item") & (df["lens"] == "jpp")].set_index("eval")["pass_at_k"]
    assert set(df.index) == {"association", "multihop", "macro", "macro_kept"}
    assert pd.isna(df["macro"])  # the reference macro needs all five tasks
    assert df["macro_kept"] == pytest.approx((df["association"] + df["multihop"]) / 2)
    s = json.loads((weights_run[0] / "lens/stamp.json").read_text())
    assert s["recall_at_10"]["jpp"] == pytest.approx(df["macro_kept"])


def test_small_task_is_dropped(lm, items_dir, tmp_path):
    from error_probes.jpp_items import graded_items

    items, counts = graded_items(lm, "tiny", items_dir, tmp_path / "c.csv")
    assert counts == {
        "multihop": {"items": 12, "scoreable": 12, "correct": 10, "kept": 10, "dropped": False},
        "multilingual": {"items": 12, "scoreable": 12, "correct": 9, "kept": 0, "dropped": True},
        "typo": {"items": 9, "scoreable": 9, "correct": None, "kept": 0, "dropped": True},
        "association": {"items": 10, "scoreable": 10, "correct": None, "kept": 10, "dropped": False},
        "poetry": {"items": 12, "scoreable": 12, "correct": 0, "kept": 0, "dropped": True}}
    assert {i.eval_slug for i in items} == {"multihop", "association"} and len(items) == 20
    assert len(graded_items(lm, "tiny", items_dir, tmp_path / "c.csv", min_items=1)[0]) == 38


def test_fit_and_heldout_items_are_disjoint(weights_run):
    s = json.loads((weights_run[0] / "lens/stamp.json").read_text())
    fit, held = set(s["fit_items"]), set(s["heldout_items"])
    assert not fit & held and len(fit) == 4 and len(held) == 16  # 20% of each task of 10
    import pandas as pd
    assert set(pd.read_csv(weights_run[0] / "lens/ranks.csv")["item"]) == held


def test_shard_requires_num_prompts(tmp_path, monkeypatch):
    """Without the flag the fit would take all 1,000 prompts instead of 64."""
    (tmp_path / "p.json").write_text(json.dumps(FIT_PROMPTS))
    with pytest.raises(SystemExit, match="--num-prompts is required for shard"):
        script_main("20_jpp_fit.py", "--stage", "shard", "--tiny", "--layers", "0,2", "--prompts-json",
                    tmp_path / "p.json", "--out", tmp_path / "s", monkeypatch=monkeypatch, no_model=True)


def _dump(tmp_path, monkeypatch, name):
    (tmp_path / "p.json").write_text(json.dumps(FIT_PROMPTS))
    out = tmp_path / name
    script_main("40_residual_identity.py", "dump", "--tiny", "--layers", "0,2", "--prompts-json", tmp_path / "p.json",
                "--out", out, monkeypatch=monkeypatch)
    return out


def test_residual_compare_detects_one_ulp(tmp_path, monkeypatch, capsys):
    a, b = _dump(tmp_path, monkeypatch, "a.pt"), _dump(tmp_path, monkeypatch, "b.pt")
    d = torch.load(b, weights_only=True)
    assert len(d["texts"]) == 8 and set(d["hidden"][0]) == {0, 2} and d["versions"]["transformers"]
    cmp = lambda: script_main("40_residual_identity.py", "compare", a, b, "--layer", "2", monkeypatch=monkeypatch)
    cmp()
    assert "layer 2: identical" in capsys.readouterr().out
    x = d["hidden"][5][2]
    x[0, 0] = torch.nextafter(x[0, 0], torch.tensor(float("inf"), dtype=x.dtype))
    torch.save(d, b)
    with pytest.raises(SystemExit, match="layer 2 differs"):
        cmp()
    assert "layer 0: identical" in capsys.readouterr().out
    d["texts"][0] = "other"
    torch.save(d, b)
    with pytest.raises(SystemExit, match="not the same texts"):
        cmp()


def test_qwen_check_tiny(weights_run, items_dir, tmp_path, monkeypatch, lm):
    """Word and recall band both decide; the numbers are the ones evaluate() gives."""
    d, _ = weights_run
    write_items(tmp_path / "items", lm, {"multihop": 12, "multilingual": 12}, typo=12, association=12)
    out = tmp_path / "check"
    args = ["--tiny", "--lens", d / "lens/jpp_lens.pt", "--layers", "0,2", "--data-dir", tmp_path / "items",
            "--prompt", "the quick brown fox", "--out", out, "--tasks", "multihop,multilingual,typo,association"]
    with pytest.raises(SystemExit) as e:
        script_main("41_qwen_check.py", *args, "--word", "xylophone", "--band", "0,1", monkeypatch=monkeypatch)
    r = json.loads((out / "result.json").read_text())
    assert e.value.code == 1 and r["word_found_at_layers"] == [] and r["recall_in_band"] is True and r["passed"] is False
    assert set(r["top10"]) == {"0", "2"} and all(len(v) == 10 for v in r["top10"].values())
    top = r["top10"]["2"][0].strip()
    script_main("41_qwen_check.py", *args, "--word", top.upper(), "--band", "0,1", monkeypatch=monkeypatch)
    r = json.loads((out / "result.json").read_text())
    assert r["passed"] is True and 2 in r["word_found_at_layers"]
    with pytest.raises(SystemExit):
        script_main("41_qwen_check.py", *args, "--word", top, "--band", "1.1,1.2", monkeypatch=monkeypatch)


@pytest.mark.gemma_tokenizer
@pytest.mark.skipif(not os.environ.get("GEMMA_TOKENIZER_DIR"), reason="GEMMA_TOKENIZER_DIR not set")
def test_scoreable_items_with_the_real_tokenizer():
    from transformers import AutoTokenizer
    from error_probes.jpp_items import DATA_DIR, scoreable_counts

    n = scoreable_counts(AutoTokenizer.from_pretrained(os.environ["GEMMA_TOKENIZER_DIR"]), DATA_DIR)
    assert n == {"multihop": (93, 84), "multilingual": (107, 107), "typo": (96, 96), "association": (102, 102),
                 "poetry": (98, 98)}
