"""Freeze the J++ fit prompts: the first 1,000 WikiText-103 training records of at least 600 characters.

The same rule as `jlens.examples.load_wikitext_prompts` in the J++ code, which does not pin a dataset
revision; this script does. The text is CC BY-SA 3.0 / GFDL. The public release gets the manifest only.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = {"dataset": "Salesforce/wikitext", "config": "wikitext-103-raw-v1", "split": "train",
          "revision": "b08601e04326c79dfdd32d625aee71d232d685c3", "min_chars": 600, "count": 1000}


def main() -> None:
    from datasets import load_dataset

    rows = load_dataset(SOURCE["dataset"], SOURCE["config"], split=SOURCE["split"], streaming=True,
                        revision=SOURCE["revision"])
    prompts = []
    for r in rows:
        if len(r["text"].strip()) >= SOURCE["min_chars"]:
            prompts.append(r["text"])
            if len(prompts) == SOURCE["count"]:
                break
    body = json.dumps(prompts, ensure_ascii=False).encode("utf-8")
    out = ROOT / "data/frozen"
    (out / "fit_prompts.json").write_bytes(body)
    manifest = dict(SOURCE, licence="CC BY-SA 3.0 and GFDL (dataset card)", sha256=hashlib.sha256(body).hexdigest())
    (out / "fit_prompts_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"{len(prompts)} prompts, {len(body)} bytes, SHA-256 {manifest['sha256']}")


if __name__ == "__main__":
    main()
