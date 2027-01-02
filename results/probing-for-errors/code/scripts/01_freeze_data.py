"""Download the pinned PopQA / TriviaQA files and write data/frozen/."""
import json
from pathlib import Path

from error_probes.data import build_from_sources, write_frozen

ROOT = Path(__file__).resolve().parent.parent


def main():
    cfg = json.loads((ROOT / "configs/data.json").read_text())
    manifest = write_frozen(build_from_sources(cfg, ROOT / "data/raw"), ROOT / "data/frozen", cfg)
    print(json.dumps(manifest["counts"], indent=2))
    print("total", manifest["total"], "sha256", manifest["questions_sha256"])


if __name__ == "__main__":
    main()
