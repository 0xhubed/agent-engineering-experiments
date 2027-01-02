"""Pages on which the author checks answers or pairs on a phone, and the codes they return.

A page is one self-contained HTML file: it loads nothing and sends nothing. It ends in a code that is pasted
back; `decode` turns it into decisions, and refuses a code that is cut off, mistyped or made for another list.

  EP-<L|P>-<8 hex: SHA-256 of the rows>-<one letter per row, "_" if open>-<4 hex checksum>
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Literal, Sequence

Kind = Literal["labels", "pairs"]
KINDS = {
    "labels": {"prefix": "L", "letters": {"C": "correct", "W": "wrong", "U": "ambiguous"}},
    "pairs": {"prefix": "P", "letters": {"O": "ok", "R": "reject"}},
}
OPEN = "_"
TEMPLATE = Path(__file__).with_name("review_page.html")
_CODE = re.compile(r"EP-([LP])-([0-9A-F]{8})-([A-Z_]+)-([0-9A-F]{4})", re.I)


def rows_hash(rows: Sequence[dict]) -> str:
    return hashlib.sha256(json.dumps(list(rows), sort_keys=True).encode("utf-8")).hexdigest()[:8]


def checksum(text: str) -> str:
    """The low 16 bits of FNV-1a (32 bits), which the page computes too: browsers offer SHA-256 only to pages from
    a secure address, and these are opened as files."""
    h = 0x811C9DC5
    for b in text.encode("ascii"):
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return f"{h & 0xFFFF:04x}"


def encode(kind: Kind, rows: Sequence[dict], decisions: Sequence[str | None]) -> str:
    if len(decisions) != len(rows):
        raise ValueError(f"{len(decisions)} decisions for {len(rows)} rows")
    letter = {v: k for k, v in KINDS[kind]["letters"].items()}
    body = f"EP-{KINDS[kind]['prefix']}-{rows_hash(rows)}-" + "".join(OPEN if d is None else letter[d] for d in decisions)
    return f"{body}-{checksum(body)}"


def decode(kind: Kind, rows: Sequence[dict], code: str) -> list[str | None]:
    m = _CODE.fullmatch(re.sub(r"\s+", "", code).strip(".,;:`'\"*"))
    if not m:
        raise ValueError("this is not a complete code: copy it again from the page, from EP- to the end")
    prefix, listed, letters, check = m[1].upper(), m[2].lower(), m[3].upper(), m[4].lower()
    if checksum(f"EP-{prefix}-{listed}-{letters}") != check:
        raise ValueError("the checksum is wrong: something is missing or changed inside the code")
    names = {v["prefix"]: k for k, v in KINDS.items()}
    if names[prefix] != kind:
        raise ValueError(f"this code is for {names[prefix]}, not {kind}")
    if listed != rows_hash(rows) or len(letters) != len(rows):
        raise ValueError("this code belongs to another list than the current one")
    return [None if c == OPEN else KINDS[kind]["letters"][c] for c in letters]


def page(kind: Kind, rows: Sequence[dict]) -> str:
    """Rows for labels: id, question, aliases, answer. For pairs: id, question, and error and neutral as
    [text before the edit, the edit, text after it]."""
    data = {"kind": kind, "head": f"EP-{KINDS[kind]['prefix']}-{rows_hash(rows)}-", "rows": list(rows)}
    text = json.dumps(data).replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")  # ASCII, no tags
    return TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", text)


def write_rows(rows: Sequence[dict], path) -> None:
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def read_rows(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line]
