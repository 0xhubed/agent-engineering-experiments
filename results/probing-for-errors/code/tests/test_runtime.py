"""Shared GPU-stage plumbing: model commit, J++ commit, free-space report."""
from collections import namedtuple
from types import SimpleNamespace

import pytest

from error_probes import runtime

SHA = "0e2b1058541244490925fbacf8972041435691ac"
OTHER = "1" * 40


def test_model_commit_from_config_or_snapshot_path():
    m = SimpleNamespace(config=SimpleNamespace(_commit_hash=SHA))
    assert runtime.model_commit(m, "google/gemma-4-12B-it") == SHA
    bare = SimpleNamespace(config=SimpleNamespace())
    assert runtime.model_commit(bare, f"/hf/models--google--gemma-4-12B-it/snapshots/{OTHER}") == OTHER
    assert runtime.model_commit(bare, "/models/gemma") is None


def test_check_model_commit_refuses_mismatch_when_both_known():
    runtime.check_model_commit(SHA, SHA)
    runtime.check_model_commit(SHA, None)  # resolved commit unknown
    runtime.check_model_commit("main", OTHER)  # requested revision is not a commit
    with pytest.raises(SystemExit, match="resolved model commit"):
        runtime.check_model_commit(SHA, OTHER)


def test_installed_jpp_commit_is_the_pin():
    assert runtime.installed_jpp_commit() == runtime.JPP_COMMIT
    runtime.check_jpp_commit()


def test_check_jpp_commit_refuses_other_commit(monkeypatch):
    monkeypatch.setattr(runtime, "installed_jpp_commit", lambda: OTHER)
    with pytest.raises(SystemExit, match="jpp-lens"):
        runtime.check_jpp_commit()
    monkeypatch.setattr(runtime, "installed_jpp_commit", lambda: None)
    with pytest.raises(SystemExit, match="jpp-lens"):
        runtime.check_jpp_commit()


def test_disk_lines_report_free_space_and_warn_over_80_percent(tmp_path, monkeypatch):
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(runtime.shutil, "disk_usage", lambda p: usage(1000e9, 900e9, 100e9))
    out = tmp_path / "not" / "yet"  # the nearest existing parent is measured
    lines = runtime.disk_lines(out, 70e9)
    assert lines == [f"free space on the --out filesystem ({tmp_path}): 100.0 GB"]
    lines = runtime.disk_lines(out, 81e9)
    assert len(lines) == 2 and lines[1].startswith("WARNING: the estimate (81.0 GB) exceeds 80% of the free space")


# ---------------------------------------------------------------- code commit and freeze guard

def _git(root, *args):
    import subprocess
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True, capture_output=True)


def test_code_commit_prefers_file(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "ROOT", tmp_path)
    _git(tmp_path, "init", "-q")
    (tmp_path / "src").mkdir()
    (tmp_path / "src/a").write_text("1")
    _git(tmp_path, "add", "src")
    _git(tmp_path, "commit", "-qm", "x")
    clean = runtime.code_commit()
    assert len(clean) == 40
    (tmp_path / "run-log.md").write_text("step 1")  # the run log changes between stages, the code does not
    _git(tmp_path, "add", "run-log.md")
    assert runtime.code_commit() == clean
    _git(tmp_path, "commit", "-qm", "log")
    assert runtime.code_commit() == clean
    (tmp_path / "src/a").write_text("2")
    assert runtime.code_commit() == clean + "-dirty"
    (tmp_path / "CODE_COMMIT").write_text(SHA + "\n")  # what sync_dgx.sh leaves on the GPU host, where there is no git
    assert runtime.code_commit() == SHA


def test_code_commit_is_unknown_without_git_or_file(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "ROOT", tmp_path)
    assert runtime.code_commit() == "unknown"


def test_require_frozen(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "ROOT", tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "data/public").mkdir(parents=True)
    (tmp_path / "data/public/questions_index.jsonl").write_text('{"qid": "popqa:1"}\n')
    text = tmp_path / "docs/preregistration.md"
    text.write_text("**Status: NOT YET FROZEN.** x\n")
    runtime.require_frozen(["smoke:1", "smoke:2"])
    with pytest.raises(SystemExit, match="not frozen.*popqa:1"):
        runtime.require_frozen(["smoke:1", "popqa:1"])
    text.write_text("Mentions **Status: FROZEN in a sentence\n")  # only a line that starts with it counts
    with pytest.raises(SystemExit, match="not frozen"):
        runtime.require_frozen(["popqa:1"])
    text.write_text("# T\n\n**Status: FROZEN 2027-01-05.** x\n")
    runtime.require_frozen(["popqa:1"])
