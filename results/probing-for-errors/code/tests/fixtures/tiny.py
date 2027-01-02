"""Tiny offline Gemma 4 unified model and tokenizer for CPU tests."""
from __future__ import annotations

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

_WORDS = (
    "the quick brown fox jumps over lazy dog near river bank today and tomorrow paris is capital of "
    "france berlin germany as everyone knows well what george rankin occupation answer in one short "
    "sentence was a politician user model , . ? ! ' yes no"
).split()
_SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]
_CHAT_TEMPLATE = "<bos>user: {{ messages[0]['content'] }}\nmodel: "


def tiny_tokenizer() -> PreTrainedTokenizerFast:
    # capitalised forms appended after the lowercase words (ids of existing words unchanged), so that
    # surface_form_ids of two different words do not overlap on <unk>
    words = list(dict.fromkeys(_WORDS))
    words += [w.capitalize() for w in words if w.isalpha() and w.capitalize() not in words]
    vocab = {tok: i for i, tok in enumerate(_SPECIALS + words)}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Punctuation()]
    )
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk, bos_token="<bos>", eos_token="<eos>", pad_token="<pad>",
        unk_token="<unk>",
    )
    tok.chat_template = _CHAT_TEMPLATE
    assert len(vocab) <= 512
    return tok


def tiny_gemma4_unified(seed: int = 0):
    cfg = AutoConfig.for_model("gemma4_unified")
    tc = cfg.text_config
    updates = dict(
        num_hidden_layers=4, hidden_size=64, intermediate_size=128, num_attention_heads=2,
        num_key_value_heads=1, head_dim=32, vocab_size=512,
        layer_types=["sliding_attention"] * 3 + ["full_attention"],
    )
    for name in ("global_head_dim", "vocab_size_per_layer_input"):
        if hasattr(tc, name):
            updates[name] = 32 if name == "global_head_dim" else 512
    for k, v in updates.items():
        setattr(tc, k, v)
    torch.manual_seed(seed)
    return AutoModelForCausalLM.from_config(cfg).eval().float()
