"""Readout helpers: token windows, surprise, readout filtering, top-k hits.

Every window is a list of token positions in the full prompt+answer sequence.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch


def char_span_to_tokens(offsets: Sequence[tuple[int, int]], start: int, end: int,
                        text: str | None = None) -> list[int]:
    """Indices of tokens whose offsets overlap [start, end).

    Planted spans include the leading space (" not"). Tokenizers whose offsets exclude the space map
    such a span to the word's token only; ones that attach it (Gemma) map to that single token.
    `offsets` are (char_start, char_end) per token over the full prompt+answer text; (0, 0) offsets
    (special tokens) never overlap. If `text` (the full prompt+answer string) is given, a token is kept only if
    text[max(s, start):min(e, end)].strip() is non-empty, so whitespace-only overlap (a previous token
    whose offsets include its trailing space) is dropped. Callers with the full text (e.g. the capture
    code) must pass it rather than rely on tokenizer offset conventions.
    """
    out = []
    for i, (s, e) in enumerate(offsets):
        if s == 0 and e == 0:
            continue
        if s < end and e > start:
            if text is not None and not text[max(s, start):min(e, end)].strip():
                continue
            out.append(i)
    return out


def windows(span_tokens: list[int], seq_len: int) -> dict[str, list[int]]:
    """`span`; `span_plus8` (span + up to 8 following positions); `after32` (up to 32 after the last span token)."""
    if not span_tokens:
        raise ValueError("empty span")
    if span_tokens[0] < 0 or span_tokens[-1] >= seq_len or list(span_tokens) != sorted(span_tokens):
        raise ValueError(f"span positions must be sorted and inside [0, {seq_len})")
    last = span_tokens[-1]
    return {
        "span": list(span_tokens),
        "span_plus8": list(span_tokens) + list(range(last + 1, min(last + 9, seq_len))),
        "after32": list(range(last + 1, min(last + 33, seq_len))),
    }


def surprise(logits: torch.Tensor, next_ids: torch.Tensor) -> torch.Tensor:
    """-log p(next_ids[t] | logits[t]) -> [T].

    Logits at position t predict token t+1: to score the token at position `pos`, pass `logits[pos-1]`
    together with `ids[pos]`.
    """
    lp = torch.log_softmax(logits.float(), dim=-1)
    return -lp.gather(-1, next_ids.long().unsqueeze(-1)).squeeze(-1)


def entropy(logits: torch.Tensor) -> torch.Tensor:
    """Entropy (nats) of each next-token distribution, logits [T, V] -> [T]. Like `surprise`, the entropy
    that belongs to the token at position `pos` is that of `logits[pos-1]`."""
    lp = torch.log_softmax(logits.float(), dim=-1)
    return torch.special.entr(lp.exp()).sum(-1)


def mean_surprise(logits_full: torch.Tensor, ids: torch.Tensor, positions: list[int]) -> float:
    """Mean surprise of the tokens at `positions` (in the full sequence).

    Token at `pos` is scored with logits_full[pos-1] (off-by-one: logits at t predict t+1), so
    position 0 has no previous logits and raises ValueError, as does an empty list.
    """
    if not positions:
        raise ValueError("empty positions")
    if any(p < 1 for p in positions):
        raise ValueError("position 0 has no previous logits")
    pos = torch.tensor(positions, dtype=torch.long, device=logits_full.device)
    s = surprise(logits_full[pos - 1], ids[pos])
    return float(s.mean().item())


def non_semantic_token_ids(tokenizer) -> set[int]:
    """Ids whose decoded string has no alphanumeric character (punctuation, whitespace, specials)."""
    n = len(tokenizer)
    decoded = tokenizer.batch_decode([[i] for i in range(n)])
    return {i for i, s in enumerate(decoded) if not any(c.isalnum() for c in s)}


def surface_form_ids(value: str, tokenizer) -> set[int]:
    """First token id of value in each of six surface forms (bare/space-prefixed x as-is/lower/capitalized)."""
    forms = [value, value.lower(), value.capitalize()]
    forms = forms + [" " + f for f in forms]
    out = set()
    for f in forms:
        ids = tokenizer.encode(f, add_special_tokens=False)
        if ids:
            out.add(ids[0])
    return out


def topk_hit(logits: torch.Tensor, candidate_ids: set[int], k: int = 10, excluded: set[int] = frozenset()) -> bool:
    """True if any candidate id is in the top-k of `logits` [V] after excluded ids are set to -inf."""
    x = logits.float().clone()
    if excluded:
        x[torch.tensor(sorted(excluded), dtype=torch.long)] = float("-inf")
    top = set(torch.topk(x, min(k, x.numel())).indices.tolist())
    return bool(top & set(candidate_ids))
