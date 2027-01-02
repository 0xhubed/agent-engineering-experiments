"""Readout items in the tiny vocabulary: the six lens-eval files, with a known number of items the tiny model gets right."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

WORDS = ["quick", "brown", "fox", "lazy", "dog", "river", "bank", "paris", "france", "berlin", "germany", "politician"]


def write_items(d: Path, lm, right: dict[str, int], n: int = 12, association: int = 10, typo: int = 9) -> None:
    """`right[slug]` of the `n` items of each gradeable task have the tiny model's own next token as target."""
    from workspace_lens.utils import final_position_model_logits

    d.mkdir(parents=True, exist_ok=True)

    def prompt(slug, i):
        return f"the {WORDS[i % 12]} is near the {WORDS[(i * 5 + len(slug)) % 12]} and the"

    # prompts whose greedy next token is a word (the tiny model often predicts an id outside the vocabulary)
    answerable = []
    for last, w in itertools.product(sorted(lm.tokenizer.get_vocab()), WORDS):
        if not last.isalpha() or len(answerable) == sum(right.values()):
            continue
        p = f"the {w} is near the {last}"
        token = lm.tokenizer.decode([int(final_position_model_logits(lm, p, 512).argmax())]).strip()
        if token.isalpha():
            answerable.append((p, token))
    pool = iter(answerable)
    for slug in ("multihop", "multilingual", "order-ops", "poetry"):
        items = []
        for i in range(n):
            p, token = next(pool) if i < right.get(slug, 0) else (prompt(slug, i), "xylophone")
            mid = [WORDS[(i + 3) % 12]]
            items.append({"name": f"{slug}-{i}", "prompt": p, "target": token,
                          "intermediates": [token] + mid if slug == "poetry" else mid})
        (d / f"lens-eval-{slug}.json").write_text(json.dumps({"items": items}))
    for slug, k in (("association", association), ("typo", typo)):
        (d / f"lens-eval-{slug}.json").write_text(json.dumps({"items": [
            {"name": f"{slug}-{i}", "prompt": prompt(slug, i), "intermediates": [WORDS[i % 12]]} for i in range(k)]}))
