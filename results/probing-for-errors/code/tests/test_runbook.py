"""The commands in the README and the GPU plan name scripts, modes and options that exist."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = ("README.md", "docs/superpowers/plans/2026-12-26-gpu-phase.md")


def commands(text: str):
    for code in re.findall(r"```bash\n(.*?)```", text, re.S):
        yield from (l.strip() for l in code.replace("\\\n", " ").split("\n") if l.strip() and not l.startswith("#"))
    yield from re.findall(r"`([^`\n]+)`", re.sub(r"```.*?```", "", text, flags=re.S))


@pytest.mark.parametrize("doc", DOCS)
def test_options_exist(doc):
    n = 0
    for c in commands((ROOT / doc).read_text(encoding="utf-8")):
        m = re.search(r"(\d\d_\w+\.py)(.*)", c)
        if not m or not (ROOT / "scripts" / m[1]).exists() or m[1] == "18_faithfulness_checks.py":
            continue
        source = (ROOT / "scripts" / m[1]).read_text() + (ROOT / "src/error_probes/runtime.py").read_text()
        for flag in re.findall(r"(?<=\s)--[a-z][a-z0-9-]*", m[2]):
            assert f'"{flag}"' in source, f"{m[1]} has no {flag}: {c}"
        n += 1
    assert n > 10


@pytest.mark.parametrize("doc", DOCS)
def test_judge_server_is_started_and_stopped_by_name(doc):
    text = (ROOT / doc).read_text(encoding="utf-8")
    part = text[text.index("# Part B"):] if "# Part B" in text else text
    for c in commands(part):
        if re.search(r"serve_judge\.sh", c):
            assert re.search(r"serve_judge\.sh (start|stop)", c), c


def test_smoke_commands_write_only_to_the_smoke_folder():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    part = text[text.index("### Smoke run"):].split("\n### ", 2)
    cmds = list(commands("### " + part[1] if part[0] == "" else part[0]))
    used = {m[1] for c in cmds if (m := re.search(r"(\d\d_\w+\.py)", c))}
    assert {"10_generate_answers.py", "11_label.py", "13_build_pairs.py", "12_pair_approval.py", "20_jpp_fit.py", "21_jpp_weights.py",
            "14_capture.py", "15_sampling_baseline.py", "16_llm_judge_baseline.py", "42_smoke_check.py"} <= used
    for c in cmds:
        assert not re.search(r"outputs/(?!smoke|lenses|jpp-timing)", c), c
        for script, need in (("10_", ["--questions", "--out"]), ("11_", ["--questions", "--answers", "--out", "--labels"]),
                             ("13_", ["--questions", "--answers", "--labels", "--swaps", "--out"]), ("12_", ["--questions", "--pairs"]),
                             ("14_", ["--questions", "--answers", "--labels", "--pairs", "--swaps", "--jlens", "--jpp-lens", "--out"]),
                             ("15_", ["--questions", "--answers", "--capture", "--samples"]),
                             ("16_", ["--questions", "--answers", "--pairs", "--capture"])):
            if re.search(rf"scripts/{script}\w+\.py", c):
                assert all(f in c for f in need), c
