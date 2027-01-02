"""Shared plumbing for the GPU stage scripts: the model pin, the common flags, loading.

`--tiny` swaps in the offline tiny Gemma 4 unified model and tokenizer (tests/fixtures/tiny.py),
CPU and fp32; it is what the tests drive. `--dry-run` loads the tokenizer only (and, for the
dimensions, the model config file), never weights.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DTYPES = ("bfloat16", "float16", "float32")
JPP_COMMIT = "d7efc0de372e20589e899188c0cfe8434acc63ec"  # pyproject.toml's jpp-lens pin
CODE_PATHS = ("src", "scripts", "configs", "docker", "data/frozen", "data/jlens")  # what a result depends on; sync_dgx.sh has the same list
_SHA = re.compile(r"[0-9a-f]{40}")


def model_pin() -> dict:
    return json.loads((ROOT / "configs/model.json").read_text(encoding="utf-8"))


def add_common_args(ap) -> None:
    pin = model_pin()
    ap.add_argument("--model", default=None,
                    help=f"model path or hub id (default {pin['model_id']}; a dry run falls back to $GEMMA_TOKENIZER_DIR)")
    ap.add_argument("--revision", default=pin["revision"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default=pin["dtype"], choices=DTYPES)
    ap.add_argument("--dry-run", action="store_true", help="tokenizer only: build every input, print counts and sizes")
    ap.add_argument("--tiny", action="store_true", help="tiny random model and tokenizer on CPU (tests)")


def resolve(args) -> None:
    """Fill in model id, revision, device and dtype in place."""
    args.model_commit = None  # set by load_model
    if args.tiny:
        args.model, args.revision, args.device, args.dtype = "tiny", "none", "cpu", "float32"
        return
    if args.model is None:
        env = os.environ.get("GEMMA_TOKENIZER_DIR")
        args.model = env if args.dry_run and env else model_pin()["model_id"]


def _tiny():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from tests.fixtures import tiny
    return tiny


def load_tokenizer(args):
    if args.tiny:
        return _tiny().tiny_tokenizer()
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(args.model, revision=args.revision)


def model_dims(args) -> tuple[int, int]:
    """(n_layers, d_model) from the config alone."""
    if args.tiny:
        tc = _tiny().tiny_gemma4_unified().config.get_text_config()
    else:
        from transformers import AutoConfig
        tc = AutoConfig.from_pretrained(args.model, revision=args.revision).get_text_config()
    return tc.num_hidden_layers, tc.hidden_size


def load_model(args):
    """(hf_model, tokenizer). The real model loads as Gemma4UnifiedForConditionalGeneration, so that
    `hf_model.model` is the multimodal base the real path forwards through."""
    import torch
    if args.tiny:
        t = _tiny()
        args.model_commit = None
        return t.tiny_gemma4_unified(), t.tiny_tokenizer()
    from transformers import AutoModelForMultimodalLM
    hf_model = AutoModelForMultimodalLM.from_pretrained(
        args.model, revision=args.revision, dtype=getattr(torch, args.dtype)).to(args.device).eval()
    if not hasattr(hf_model.model, "language_model"):
        raise ValueError(f"{type(hf_model).__name__}: hf_model.model is not the multimodal base")
    args.model_commit = model_commit(hf_model, args.model)
    check_model_commit(args.revision, args.model_commit)
    return hf_model, load_tokenizer(args)


def model_commit(hf_model, model: str) -> str | None:
    """The commit the weights were loaded from: `config._commit_hash`, else the `snapshots/<sha>` in a
    local cache path; None if neither is known."""
    commit = getattr(hf_model.config, "_commit_hash", None)
    if commit:
        return commit
    m = re.search(r"snapshots/([0-9a-f]{40})", str(model))
    return m.group(1) if m else None


def check_model_commit(revision: str | None, resolved: str | None) -> None:
    """Refuse a model whose resolved commit differs from the requested revision, when the revision is a
    commit hash and the resolved commit is known."""
    if resolved and revision and _SHA.fullmatch(revision) and resolved != revision:
        sys.exit(f"resolved model commit {resolved} differs from the requested revision {revision}")


def installed_jpp_commit() -> str | None:
    """The git commit the installed jpp-lens distribution was built from (direct_url.json), if recorded."""
    from importlib.metadata import PackageNotFoundError, distribution

    try:
        text = distribution("jpp-lens").read_text("direct_url.json")
    except PackageNotFoundError:
        return None
    return json.loads(text).get("vcs_info", {}).get("commit_id") if text else None


def check_jpp_commit() -> str:
    got = installed_jpp_commit()
    if got != JPP_COMMIT:
        sys.exit(f"installed jpp-lens is at commit {got}, the pin is {JPP_COMMIT}")
    return got


def code_commit() -> str:
    """The last commit that changed CODE_PATHS, so that a new line in the run log does not look like new code: the
    CODE_COMMIT file that scripts/sync_dgx.sh leaves on the GPU host, else git's answer, with "-dirty" when a
    tracked file there is changed; "unknown" without either."""
    f = ROOT / "CODE_COMMIT"
    if f.is_file():
        return f.read_text(encoding="utf-8").strip()

    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True).stdout.strip()

    try:
        commit = git("rev-list", "-1", "HEAD", "--", *CODE_PATHS) or git("rev-parse", "HEAD")
        return commit + ("-dirty" if git("status", "--porcelain", "--untracked-files=no", "--", *CODE_PATHS) else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def require_frozen(qids) -> None:
    """Refuse to answer a question of the frozen set while the pre-registration is not frozen (its status line
    starts with "**Status: FROZEN"). Questions outside the set, such as the smoke questions, are free."""
    text = (ROOT / "docs/preregistration.md").read_text(encoding="utf-8")
    if any(line.startswith("**Status: FROZEN") for line in text.split("\n")):
        return
    index = (ROOT / "data/public/questions_index.jsonl").read_text(encoding="utf-8").split("\n")
    ours = {json.loads(line)["qid"] for line in index if line}
    if hit := sorted(ours & set(qids)):
        sys.exit(f"the pre-registration is not frozen, so no question of the frozen set may be answered yet: {len(hit)} "
                 f"of them asked for (first: {', '.join(hit[:3])})")


def disk_lines(out, estimate_bytes: float) -> list[str]:
    """Free space on the filesystem that will hold `out` (its nearest existing parent), and a warning when
    `estimate_bytes` exceeds 80% of it."""
    p = Path(out).resolve()
    while not p.exists():
        p = p.parent
    free = shutil.disk_usage(p).free
    lines = [f"free space on the --out filesystem ({p}): {free / 1e9:.1f} GB"]
    if estimate_bytes > 0.8 * free:
        lines.append(f"WARNING: the estimate ({estimate_bytes / 1e9:.1f} GB) exceeds 80% of the free space "
                     f"({free / 1e9:.1f} GB)")
    return lines


def parse_layers(text: str) -> list[int]:
    return sorted({int(x) for x in text.split(",") if x.strip()})
