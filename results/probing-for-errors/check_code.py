"""Compare code/ with the checksums published before the experiment (pre-registration 09, code_sha256.txt).

    python check_code.py

Six of the 105 files are not published (README.md says why). The check passes only if those six
at most are missing and every other file is unchanged.
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHECKSUMS = HERE.parents[1] / "preregistrations/09-probing-for-errors/code_sha256.txt"
NOT_PUBLISHED = {
    "data/frozen/questions.jsonl": "dataset text",
    "data/frozen/fit_prompts.json": "Wikipedia text",
    "src/error_probes/vendored/planted.py": "from a private project, not used",
    "src/error_probes/vendored/faithfulness.py": "from a private project, not used",
    "tests/test_vendored_planted.py": "tests of the above",
    "tests/test_vendored_faithfulness.py": "tests of the above",
}


def check(code: Path, checksums: Path) -> dict[str, list[str]]:
    out = {"match": [], "differ": [], "missing": []}
    for line in checksums.read_text(encoding="utf-8").splitlines():
        want, name = line.split(maxsplit=1)
        f = code / name
        state = "missing" if not f.exists() else "match" if hashlib.sha256(f.read_bytes()).hexdigest() == want else "differ"
        out[state].append(name)
    return out


def main() -> int:
    r = check(HERE / "code", CHECKSUMS)
    # both text files can be rebuilt (code/README.md); then they are there and must match too
    missing_ok = set(r["missing"]) <= set(NOT_PUBLISHED)
    for name in r["differ"]:
        print(f"DIFFERENT  {name}")
    for name in r["missing"]:
        print(f"missing    {name} ({NOT_PUBLISHED.get(name, 'NOT EXPECTED')})")
    total = sum(map(len, r.values()))
    print(f"{len(r['match'])} of {total} files match, {len(r['differ'])} differ, {len(r['missing'])} missing")
    return 0 if missing_ok and not r["differ"] else 1


if __name__ == "__main__":
    sys.exit(main())
