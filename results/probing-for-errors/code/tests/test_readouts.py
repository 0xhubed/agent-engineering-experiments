import math
import os

import pytest
import torch

from error_probes.readouts import (
    char_span_to_tokens, mean_surprise, non_semantic_token_ids, surface_form_ids, surprise, topk_hit,
    windows,
)
from tests.fixtures.tiny import tiny_tokenizer

def _gemma():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(os.environ["GEMMA_TOKENIZER_DIR"])


def test_char_span_to_tokens_overlap():
    offs = [(0, 3), (4, 9), (10, 15), (16, 20)]
    assert char_span_to_tokens(offs, 4, 9) == [1]
    assert char_span_to_tokens(offs, 5, 12) == [1, 2]
    assert char_span_to_tokens(offs, 9, 10) == []
    assert char_span_to_tokens(offs, 20, 25) == []


def test_char_span_special_tokens_never_overlap():
    assert char_span_to_tokens([(0, 0), (0, 5), (0, 0)], 0, 10) == [1]


def test_char_span_tiny_tokenizer_offsets_exclude_whitespace():
    text = "the fox is not a dog"
    tok = tiny_tokenizer()
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    offs = [tuple(o) for o in enc["offset_mapping"]]
    start = text.index(" not")
    ids = char_span_to_tokens(offs, start, start + len(" not"))
    assert [text[offs[i][0]:offs[i][1]] for i in ids] == ["not"]


def test_char_span_text_ignores_whitespace_only_overlap():
    text = "it is not"
    offs = [(0, 3), (3, 6), (6, 9)]  # (3, 6) = "is " includes its trailing space
    assert char_span_to_tokens(offs, 5, 9) == [1, 2]
    assert char_span_to_tokens(offs, 5, 9, text=text) == [2]


@pytest.mark.gemma_tokenizer
@pytest.mark.skipif(not os.environ.get("GEMMA_TOKENIZER_DIR"), reason="GEMMA_TOKENIZER_DIR not set")
def test_char_span_real_tokenizer_space_attached():
    tok = _gemma()
    text = "The capital is not Paris."
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    offs = [tuple(o) for o in enc["offset_mapping"]]
    start = text.index(" not")
    ids = char_span_to_tokens(offs, start, start + len(" not"))
    assert len(ids) == 1
    assert tok.decode([enc["input_ids"][ids[0]]]) == " not"


def test_windows_basic():
    w = windows([5, 6], 100)
    assert w["span"] == [5, 6]
    assert w["span_plus8"] == list(range(5, 15))
    assert w["after32"] == list(range(7, 39))


def test_windows_at_end_of_text():
    w = windows([9], 10)
    assert w["span"] == [9]
    assert w["span_plus8"] == [9]
    assert w["after32"] == []


def test_windows_shrink_and_validation():
    w = windows([3], 8)
    assert w["span_plus8"] == list(range(3, 8))
    assert w["after32"] == list(range(4, 8))
    with pytest.raises(ValueError):
        windows([], 10)
    with pytest.raises(ValueError):
        windows([10], 10)
    with pytest.raises(ValueError):
        windows([-1], 10)


def _logits():
    return torch.log(torch.tensor([[0.5, 0.25, 0.25], [0.1, 0.1, 0.8], [0.2, 0.3, 0.5]]))


def test_surprise_uses_previous_position():
    logits = _logits()
    ids = torch.tensor([0, 2, 1])
    s = surprise(logits[:2], ids[1:])  # logits[t] predicts ids[t+1]
    assert s[0].item() == pytest.approx(-math.log(0.25), abs=1e-5)  # row 0, id 2
    assert s[1].item() == pytest.approx(-math.log(0.1), abs=1e-5)  # row 1, id 1
    assert mean_surprise(logits, ids, [1]) == pytest.approx(-math.log(0.25), abs=1e-5)
    assert mean_surprise(logits, ids, [1, 2]) == pytest.approx((-math.log(0.25) - math.log(0.1)) / 2, abs=1e-5)


def test_mean_surprise_rejects_position_zero_and_empty():
    with pytest.raises(ValueError):
        mean_surprise(_logits(), torch.tensor([0, 2, 1]), [0, 1])
    with pytest.raises(ValueError):
        mean_surprise(_logits(), torch.tensor([0, 2, 1]), [])


def test_non_semantic_ids_tiny_tokenizer():
    tok = tiny_tokenizer()
    ns = non_semantic_token_ids(tok)
    assert tok.convert_tokens_to_ids(",") in ns
    assert tok.convert_tokens_to_ids("?") in ns
    assert tok.convert_tokens_to_ids("the") not in ns
    assert tok.convert_tokens_to_ids("paris") not in ns


@pytest.mark.gemma_tokenizer
@pytest.mark.skipif(not os.environ.get("GEMMA_TOKENIZER_DIR"), reason="GEMMA_TOKENIZER_DIR not set")
def test_non_semantic_ids_real_tokenizer():
    tok = _gemma()
    ns = non_semantic_token_ids(tok)
    assert tok.encode(",", add_special_tokens=False)[0] in ns
    assert tok.encode(" Paris", add_special_tokens=False)[0] not in ns


def test_topk_hit_respects_exclusion():
    logits = torch.tensor([0.0, 5.0, 4.0, 3.0, 1.0])
    assert topk_hit(logits, {2}, k=2) is True
    assert topk_hit(logits, {3}, k=2) is False
    assert topk_hit(logits, {3}, k=2, excluded={1}) is True
    assert topk_hit(logits, {1}, k=2, excluded={1}) is False
    assert logits[1].item() == 5.0  # input not mutated


def test_surface_forms_tiny_tokenizer():
    tok = tiny_tokenizer()
    ids = surface_form_ids("Paris", tok)
    assert tok.convert_tokens_to_ids("paris") in ids


@pytest.mark.gemma_tokenizer
@pytest.mark.skipif(not os.environ.get("GEMMA_TOKENIZER_DIR"), reason="GEMMA_TOKENIZER_DIR not set")
def test_surface_forms_real_tokenizer():
    tok = _gemma()
    paris = tok.encode(" Paris", add_special_tokens=False)[0]
    assert paris in surface_form_ids("Paris", tok)


def test_entropy():
    from error_probes.readouts import entropy

    peaked = torch.tensor([0.0, -1e4, -1e4, -1e4])
    got = entropy(torch.stack([torch.zeros(4), peaked]))
    assert got.tolist() == pytest.approx([float(torch.log(torch.tensor(4.0))), 0.0], abs=1e-6)
