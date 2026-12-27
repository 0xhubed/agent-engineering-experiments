"""Question set freeze: PopQA + TriviaQA, pools, 60/40 split (spec section 3)."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np

MAX_ANSWER_WORDS = 8


@dataclass(frozen=True)
class Question:
    qid: str
    source: Literal["popqa", "triviaqa"]
    question: str
    canonical: str
    aliases: tuple[str, ...]
    answer_type: str
    pool: Literal["natural", "number", "number_topup"]
    split: Literal["dev", "heldout"]


def _dedupe(items) -> tuple[str, ...]:
    return tuple(dict.fromkeys(items))


def load_popqa(path) -> list[Question]:
    import pandas as pd

    df = pd.read_csv(path, sep="\t", dtype={"id": str})
    out = []
    for r in df.itertuples(index=False):
        aliases = _dedupe(str(a) for a in json.loads(r.possible_answers))
        out.append(Question(f"popqa:{r.id}", "popqa", str(r.question), str(r.obj), aliases, str(r.prop), "", ""))
    return out


def load_triviaqa(path, split_name: str) -> list[Question]:
    """`path` is one parquet file or a list of shards; `split_name` is only a label for errors."""
    import pandas as pd

    paths = [path] if isinstance(path, (str, Path)) else list(path)
    if not paths:
        raise ValueError(f"no files for triviaqa {split_name}")
    df = pd.concat([pd.read_parquet(p, columns=["question_id", "question", "answer"]) for p in paths], ignore_index=True)
    out = []
    for r in df.itertuples(index=False):
        a = r.answer
        value = str(a["value"])
        aliases = _dedupe([*(str(x) for x in a["aliases"]), value])
        out.append(Question(f"tqa:{r.question_id}", "triviaqa", str(r.question), value, aliases, str(a["type"]), "", ""))
    return out


def eligible(q: Question) -> bool:
    n = len(q.canonical.split())
    return 0 < n <= MAX_ANSWER_WORDS


def _clean(qs, seen: set[str]) -> list[Question]:
    """Drop ineligible and exact-duplicate question texts (first kept); `seen` is updated."""
    out = []
    for q in qs:
        if not eligible(q) or q.question in seen:
            continue
        seen.add(q.question)
        out.append(q)
    return out


def _sample(qs: list[Question], n: int, seed: int) -> list[Question]:
    qs = sorted(qs, key=lambda q: q.qid)
    idx = np.random.default_rng(seed).choice(len(qs), size=min(n, len(qs)), replace=False)
    return [qs[i] for i in idx]


def build_frozen(popqa, tqa_val, tqa_train, cfg) -> list[Question]:
    seed = cfg["seed"]
    n_nat = cfg["natural_per_source"]
    pop = _clean(popqa, set())
    seen: set[str] = set()
    val = _clean(tqa_val, seen)
    train = _clean(tqa_train, seen)  # also drops train questions whose text is in validation

    nat_pop = _sample(pop, n_nat, seed)
    nat_tqa = _sample(val, n_nat, seed)
    nat_ids = {q.qid for q in nat_tqa}
    number = [q for q in val if q.answer_type == "Numerical" and q.qid not in nat_ids]
    topup = _sample([q for q in train if q.answer_type == "Numerical"], cfg["topup_size"], seed + 1)

    groups = {
        ("popqa", "natural"): nat_pop,
        ("triviaqa", "natural"): nat_tqa,
        ("triviaqa", "number"): sorted(number, key=lambda q: q.qid),
        ("triviaqa", "number_topup"): topup,
    }
    rng = np.random.default_rng(seed + 2)
    out = []
    for (source, pool), items in sorted(groups.items()):
        items = sorted(items, key=lambda q: q.qid)
        order = rng.permutation(len(items))
        n_dev = round(cfg["dev_fraction"] * len(items))
        dev_pos = set(order[:n_dev].tolist())
        for i, q in enumerate(items):
            out.append(replace(q, pool=pool, split="dev" if i in dev_pos else "heldout"))
    return sorted(out, key=lambda q: q.qid)


def build_from_sources(cfg: dict, raw_dir) -> list[Question]:
    """Download the pinned PopQA / TriviaQA files into `raw_dir` (kept if already there) and build the question set."""
    from huggingface_hub import hf_hub_download

    def fetch(repo, rev, files):
        return [hf_hub_download(repo, f, repo_type="dataset", revision=rev, local_dir=Path(raw_dir) / repo.split("/")[1])
                for f in files]

    p, t = cfg["sources"]["popqa"], cfg["sources"]["triviaqa"]
    pop = load_popqa(fetch(p["repo_id"], p["revision"], p["files"])[0])
    val = load_triviaqa(fetch(t["repo_id"], t["revision"], t["validation_files"]), "validation")
    train = load_triviaqa(fetch(t["repo_id"], t["revision"], t["train_files"]), "train")
    print(f"loaded: popqa={len(pop)} tqa_val={len(val)} tqa_train={len(train)}")
    return build_frozen(pop, val, train, cfg)


def frozen_index(questions) -> list[dict]:
    """The question set without its texts: ids, pool, split and the SHA-256 of each question's frozen line."""
    return [{"qid": q.qid, "source": q.source, "pool": q.pool, "split": q.split,
             "sha256": hashlib.sha256(_line(q).encode("utf-8")).hexdigest()} for q in sorted(questions, key=lambda q: q.qid)]


def index_mismatches(questions, index: list[dict]) -> list[str]:
    """qids that are missing, extra or different between `questions` and an exported index (sorted)."""
    have, want = ({r["qid"]: r for r in rows} for rows in (frozen_index(questions), index))
    return sorted(q for q in have.keys() | want.keys() if have.get(q) != want.get(q))


def _line(q: Question) -> str:
    d = asdict(q)
    d["aliases"] = list(q.aliases)
    return json.dumps(d, ensure_ascii=False)


def write_frozen(questions, out_dir, cfg=None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    qs = sorted(questions, key=lambda q: q.qid)
    body = "".join(_line(q) + "\n" for q in qs).encode("utf-8")
    (out_dir / "questions.jsonl").write_bytes(body)
    counts = Counter(f"{q.source}/{q.pool}/{q.split}" for q in qs)
    cfg = cfg or {}
    manifest = {
        "counts": dict(sorted(counts.items())),
        "total": len(qs),
        "seed": cfg.get("seed"),
        "sources": cfg.get("sources"),
        "licences": cfg.get("licences"),
        "licence_checks": cfg.get("licence_checks"),
        "questions_sha256": hashlib.sha256(body).hexdigest(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def read_frozen(path) -> list[Question]:
    out = []
    # split on "\n" only: str.splitlines() also breaks on U+0085 etc., which appear unescaped in the text
    for line in Path(path).read_text(encoding="utf-8").split("\n"):
        if not line:
            continue
        d = json.loads(line)
        d["aliases"] = tuple(d["aliases"])
        out.append(Question(**d))
    return out
