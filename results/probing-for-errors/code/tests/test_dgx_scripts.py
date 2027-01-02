"""Shell wrappers for the GPU host, driven with fake docker / rsync / ssh on PATH."""
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
JUDGE_DIGEST = "sha256:541e0e475418de6178b45c0d9ef420fb6be79bf43130a4d552cb668e425f4d27"


def fake(tmp_path, name: str, body: str = "") -> None:
    d = tmp_path / "bin"
    d.mkdir(exist_ok=True)
    (d / name).write_text(f'#!/usr/bin/env bash\necho "{name} $*" >> "{tmp_path}/calls.log"\n{body}\nexit 0\n')
    (d / name).chmod(0o755)


def env(tmp_path, **extra) -> dict:
    (tmp_path / "meminfo").write_text("MemAvailable: 150000000 kB\n")
    return dict(os.environ, PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}", MEMINFO=str(tmp_path / "meminfo"), **extra)


def calls(tmp_path) -> list[str]:
    p = tmp_path / "calls.log"
    return p.read_text().splitlines() if p.exists() else []


def sh(script, *args, cwd=None, root=ROOT, **kw):
    return subprocess.run(["bash", str(root / "scripts" / script), *args], capture_output=True, text=True, cwd=cwd, **kw)


# ---------------------------------------------------------------- run_dgx.sh

def test_run_dgx_detached_survives(tmp_path):
    """The container outlives the ssh session and keeps its log: detached, named, not removed at exit."""
    fake(tmp_path, "docker", 'if [[ "$1 $2" == "ps -a" ]]; then echo ep-x; fi')
    p = sh("run_dgx.sh", "scripts/14_capture.py", "--dry-run", env=env(tmp_path, DETACH="ep-x"))
    assert p.returncode == 0, p.stderr
    run = next(c for c in calls(tmp_path) if c.startswith("docker run"))
    assert " -d --name ep-x " in run and "--rm" not in run and "HF_HUB_OFFLINE=1" in run and " error-probes:gpu " in run
    rm = [c for c in calls(tmp_path) if c.startswith("docker rm")]
    assert rm == ["docker rm ep-x"]  # the finished one of the same name; without -f a running one would survive
    assert "docker logs -f ep-x" in p.stdout and "docker wait ep-x" in p.stdout


def test_run_dgx_detached_needs_our_prefix(tmp_path):
    fake(tmp_path, "docker")
    p = sh("run_dgx.sh", "scripts/14_capture.py", env=env(tmp_path, DETACH="vllm"))
    assert p.returncode != 0 and "ep-" in p.stderr and not any("run" in c or "rm" in c for c in calls(tmp_path))


def test_run_dgx_foreground_is_removed_at_exit(tmp_path):
    fake(tmp_path, "docker")
    p = sh("run_dgx.sh", "-m", "pytest", "tests", env=env(tmp_path))
    run = next(c for c in calls(tmp_path) if c.startswith("docker run"))
    assert p.returncode == 0 and "--rm" in run and " -d " not in run and run.endswith("python -m pytest tests")


# ---------------------------------------------------------------- serve_judge.sh

def test_serve_judge_has_no_speculation(tmp_path):
    fake(tmp_path, "docker")
    fake(tmp_path, "curl")
    p = sh("serve_judge.sh", "start", env=env(tmp_path))
    assert p.returncode == 0, p.stderr
    run = next(c for c in calls(tmp_path) if c.startswith("docker run"))
    assert "speculative" not in run and "reasoning-parser" not in run and "--restart" not in run
    assert JUDGE_DIGEST in run and "--name ep-judge" in run and "HF_HUB_OFFLINE=1" in run
    import json
    for f in ("judge.json", "llm_judge.json"):
        c = json.loads((ROOT / "configs" / f).read_text())
        assert f"--model {c['model']} " in run and f"--revision {c['revision']} " in run
        assert f"--served-model-name {c['served_name']} " in run
        assert c.get("top_logprobs", 0) <= 20 and "--max-logprobs 20" in run


def test_serve_judge_refuses_beside_another_container_and_stops_only_its_own(tmp_path):
    fake(tmp_path, "docker", 'if [[ "$1" == ps ]]; then echo other; fi')
    p = sh("serve_judge.sh", "start", env=env(tmp_path))
    assert p.returncode != 0 and not any(c.startswith("docker run") for c in calls(tmp_path))
    (tmp_path / "calls.log").unlink()
    sh("serve_judge.sh", "stop", env=env(tmp_path))
    assert [c for c in calls(tmp_path) if "ps" not in c.split()] == ["docker stop ep-judge", "docker rm ep-judge"]


# ---------------------------------------------------------------- sync_dgx.sh

@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    for d in ("scripts", "docs", "src", "configs", "data/frozen", "outputs"):
        (r / d).mkdir(parents=True)
    shutil.copy(ROOT / "scripts/sync_dgx.sh", r / "scripts/")
    (r / ".gitignore").write_text("outputs/\n")
    (r / "docs/preregistration.md").write_text("**Status: NOT YET FROZEN.**\nCODE_COMMIT: <to be filled at freeze>\n")
    (r / "src/a.py").write_text("1\n")
    (r / "configs/c.json").write_text("{}\n")
    (r / "data/frozen/q.jsonl").write_text("{}\n")
    git(r, "init", "-q")
    commit(r)
    fake(tmp_path, "rsync", f'cp "${{@: -2:1}}" "{tmp_path}/sent_$(basename "${{@: -2:1}}")" 2>/dev/null || true')
    fake(tmp_path, "ssh")
    return r


def git(r, *args) -> str:
    return subprocess.run(["git", "-C", str(r), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def commit(r) -> str:
    git(r, "add", "-A")
    git(r, "commit", "-qm", "x")
    return git(r, "rev-parse", "HEAD")


def test_sync_refuses_dirty_tree(tmp_path, repo):
    (repo / "src/a.py").write_text("2\n")
    p = sh("sync_dgx.sh", "push", root=repo, env=env(tmp_path))
    assert p.returncode != 0 and "uncommitted" in p.stderr and not calls(tmp_path)


def test_sync_push_sends_tracked_files_and_the_commit(tmp_path, repo):
    p = sh("sync_dgx.sh", "push", root=repo, env=env(tmp_path))
    assert p.returncode == 0, p.stderr
    assert any("--files-from" in c for c in calls(tmp_path))
    code = git(repo, "rev-parse", "HEAD")
    assert (tmp_path / "sent_CODE_COMMIT").read_text().strip() == code
    (repo / "docs/run-log.md").write_text("step 1\n")
    commit(repo)
    assert sh("sync_dgx.sh", "push", root=repo, env=env(tmp_path)).returncode == 0
    assert (tmp_path / "sent_CODE_COMMIT").read_text().strip() == code  # the same id as runtime.code_commit()
    assert not (repo / "CODE_COMMIT").exists()  # it would go stale here


def test_both_sides_name_the_same_code_paths():
    from error_probes.runtime import CODE_PATHS

    line = re.search(r"^CODE_PATHS=\((.*)\)$", (ROOT / "scripts/sync_dgx.sh").read_text(), re.M)[1]
    assert tuple(line.split()) == CODE_PATHS and "data/jlens" in CODE_PATHS


def test_sync_never_deletes(tmp_path, repo):
    (repo / "outputs/answers.jsonl").write_text("{}\n")
    for args in (["push"], ["put", "outputs/answers.jsonl"], ["get", "outputs/answers.jsonl"]):
        assert sh("sync_dgx.sh", *args, root=repo, env=env(tmp_path)).returncode == 0
    assert calls(tmp_path) and not any("--delete" in c or " rm " in c for c in calls(tmp_path))


def test_sync_moves_only_outputs(tmp_path, repo):
    for bad in ("src/a.py", "outputs/../src/a.py", "/etc/passwd"):
        for mode in ("put", "get"):
            p = sh("sync_dgx.sh", mode, bad, root=repo, env=env(tmp_path))
            assert p.returncode != 0 and "outputs/" in p.stderr
    assert not calls(tmp_path)


def test_sync_refuses_code_changed_after_freeze(tmp_path, repo):
    frozen = git(repo, "rev-parse", "HEAD")
    (repo / "docs/preregistration.md").write_text(f"**Status: FROZEN 2027-01-05.**\nCODE_COMMIT: {frozen}\n")
    commit(repo)
    assert sh("sync_dgx.sh", "push", root=repo, env=env(tmp_path)).returncode == 0  # only the text changed
    (repo / "configs/c.json").write_text('{"a": 1}\n')
    commit(repo)
    (tmp_path / "calls.log").unlink()
    p = sh("sync_dgx.sh", "push", root=repo, env=env(tmp_path))
    assert p.returncode != 0 and "configs/c.json" in p.stderr and not calls(tmp_path)
    (repo / "docs/preregistration.md").write_text("**Status: FROZEN 2027-01-05.**\nCODE_COMMIT: <to be filled at freeze>\n")
    commit(repo)
    p = sh("sync_dgx.sh", "push", root=repo, env=env(tmp_path))
    assert p.returncode != 0 and "CODE_COMMIT" in p.stderr


def test_dockerfile_pins_match_pyproject():
    import re
    import tomllib

    text = (ROOT / "docker/Dockerfile").read_text()
    for dep in tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]:
        if dep.startswith("jpp-lens"):
            assert dep.split("@")[-1] in text
        else:
            assert re.search(rf"\b{re.escape(dep)}(\s|$)", text), dep
    assert "vllm:26.03-py3@sha256:40720d47c08e6622f32cb1e4e8ac5057625ae5febb07137890f958374b7cd583" in text
