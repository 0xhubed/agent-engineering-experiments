"""Capture on the tiny Gemma 4 unified model: positions, layer indexing, lens convention, items."""
import os

import numpy as np
import pytest
import torch

from error_probes.answers import AnswerRecord, Label, prompt_text
from error_probes.capture import SkipItem, build_items, capture_item, locate
from error_probes.data import Question
from error_probes.edits import PlantedPair
from error_probes.lens_model import real_path_lens_model
from error_probes.swaps import SwapValues
from tests.fixtures.tiny import tiny_gemma4_unified, tiny_tokenizer

USER = "what is the capital of france ? answer in one short sentence ."
ANSWER = "paris is the capital of france and everyone knows well ."


def setup(softcap=None):
    m = tiny_gemma4_unified()
    if softcap is not None:
        m.config.get_text_config().final_logit_softcapping = softcap
    tok = tiny_tokenizer()
    return m, tok, real_path_lens_model(m, tok)


def item(tok, answer=ANSWER, word="paris"):
    prompt = tok.apply_chat_template([{"role": "user", "content": USER}], tokenize=False, add_generation_prompt=True)
    text = prompt + answer
    s = len(prompt) + answer.index(word)
    return text, len(prompt), (s, s + len(word))


def manual(m, tok, text):
    ids = torch.tensor([tok(text, add_special_tokens=False).input_ids])
    with torch.no_grad():
        out = m.model(input_ids=ids, use_cache=False, output_hidden_states=True)
        logits = m(input_ids=ids, use_cache=False).logits[0]
    return ids[0], out.hidden_states, logits


def test_capture_matches_manual_forward():
    m, tok, lm = setup()
    text, plen, span = item(tok)
    res = capture_item(lm, m, text, plen, span, [0, 2], {})
    ids, hs, _ = manual(m, tok, text)
    assert tok.decode(ids[res.windows["span"]]) == "paris"
    # "layer l" is the output of block l = HF hidden_states[l + 1]
    for layer in (0, 2):
        want = hs[layer + 1][0, res.windows["span"]].mean(0).numpy()
        np.testing.assert_allclose(res.span_mean[layer], want, atol=1e-5)
        want = hs[layer + 1][0, res.windows["after32"]].mean(0).numpy()
        np.testing.assert_allclose(res.after32_mean[layer], want, atol=1e-5)
    assert res.windows["after32"] == list(range(res.windows["span"][-1] + 1, len(ids)))


def test_last_layer_feature_is_block_output_not_final_norm():
    m, tok, lm = setup()
    text, plen, span = item(tok)
    res = capture_item(lm, m, text, plen, span, [3], {})
    ids, hs, _ = manual(m, tok, text)
    seen = {}
    h = lm.layers[3].register_forward_hook(lambda mod, i, o: seen.setdefault("o", o if torch.is_tensor(o) else o[0]))
    with torch.no_grad():
        m.model(input_ids=ids[None], use_cache=False)
    h.remove()
    pos = res.windows["span"]
    np.testing.assert_allclose(res.span_mean[3], seen["o"][0, pos].mean(0).numpy(), atol=1e-6)
    # HF's last hidden state is post-norm, so it is not "layer 3"
    assert not np.allclose(res.span_mean[3], hs[4][0, pos].mean(0).numpy(), atol=1e-3)


@pytest.mark.parametrize("softcap", [None, 0.5])
def test_identity_lens_on_last_block_reproduces_logits(softcap):
    m, tok, lm = setup(softcap)
    text, plen, span = item(tok)
    res = capture_item(lm, m, text, plen, span, [2, 3], {"logit_lens": {2: torch.eye(64), 3: torch.eye(64)}})
    ids, _, logits = manual(m, tok, text)
    sp8 = res.windows["span_plus8"]
    got = res.lens_logits["logit_lens"][3]
    assert got.shape == (len(sp8), 512)
    assert (got - logits[sp8]).abs().max().item() < 1e-4
    if softcap is not None:  # the cap is what makes the check bite
        assert logits.abs().max().item() <= softcap
    # output surprise: token at p scored by logits at p - 1
    for w in ("span", "after32"):
        pos = torch.tensor(res.windows[w])
        want = -torch.log_softmax(logits[pos - 1], -1).gather(-1, ids[pos][:, None]).mean().item()
        assert res.output_surprise[w] == pytest.approx(want, abs=1e-5)
        assert res.lens_surprise["logit_lens"][3][w] == pytest.approx(want, abs=1e-4)
    assert res.lens_surprise["logit_lens"][2]["span"] != pytest.approx(res.output_surprise["span"], abs=1e-3)


def test_lens_transport_is_row_vector_times_J_transposed():
    m, tok, lm = setup()
    text, plen, span = item(tok)
    J = torch.randn(64, 64, generator=torch.Generator().manual_seed(1)) / 8
    res = capture_item(lm, m, text, plen, span, [1], {"jpp": {1: J}})
    ids, hs, _ = manual(m, tok, text)
    h = hs[2][0]
    sp8 = res.windows["span_plus8"]
    with torch.no_grad():
        want = lm.unembed(h[sp8] @ J.T)
        wrong = lm.unembed(h[sp8] @ J)
    assert torch.allclose(res.lens_logits["jpp"][1], want, atol=1e-5)
    assert not torch.allclose(res.lens_logits["jpp"][1], wrong, atol=1e-3)
    pos = torch.tensor(res.windows["span"])
    with torch.no_grad():
        lg = lm.unembed(h[pos - 1] @ J.T)
    want_s = -torch.log_softmax(lg, -1).gather(-1, ids[pos][:, None]).mean().item()
    assert res.lens_surprise["jpp"][1]["span"] == pytest.approx(want_s, abs=1e-5)


def test_lens_layers_outside_requested_layers_are_ignored_and_hidden_kept():
    m, tok, lm = setup()
    text, plen, span = item(tok)
    res = capture_item(lm, m, text, plen, span, [0], {"jlens": {2: torch.eye(64)}}, keep_hidden=True)
    assert res.lens_surprise == {"jlens": {}}
    first, last = res.windows["span"][0] - 1, res.windows["after32"][-1]
    assert res.stored_positions == list(range(first, last + 1))
    assert res.hidden[0].shape == (len(res.stored_positions), 64) and res.hidden[0].dtype == torch.bfloat16


def test_locate_skips():
    tok = tiny_tokenizer()
    text, plen, span = item(tok)
    with pytest.raises(SkipItem, match="no_after_tokens"):
        locate(tok, text, plen, (span[0], len(text)))
    sp = text.index(" ", plen)
    with pytest.raises(SkipItem, match="span_no_tokens"):
        locate(tok, text, plen, (sp, sp + 1))
    with pytest.raises(ValueError, match="answer"):
        locate(tok, text, plen, (plen - 3, plen + 2))
    with pytest.raises(ValueError, match="BOS"):
        locate(tok, text[5:], plen - 5, (span[0] - 5, span[1] - 5))


# ---------------------------------------------------------------- items

def q(qid, source, canonical, split="dev", answer_type="occupation", question="what is george rankin occupation ?"):
    return Question(qid, source, question, canonical, (canonical,), answer_type, "natural", split)


def rec(tok, question, answer):
    return AnswerRecord(question.qid, prompt_text(tok, question), answer, 0, "tiny", "none", "float32", "fp")


def test_build_items_natural_and_planted():
    tok = tiny_tokenizer()
    qs = [q("popqa:1", "popqa", "politician"), q("popqa:2", "popqa", "fox"), q("popqa:3", "popqa", "dog"),
          q("tqa:1", "triviaqa", "paris", answer_type="WikipediaEntity"),
          q("popqa:4", "popqa", "river")]
    answers = [rec(tok, qs[0], "the answer is politician ."), rec(tok, qs[1], "the answer is dog and river ."),
               rec(tok, qs[2], "george rankin ."), rec(tok, qs[3], "the answer is berlin today ."),
               rec(tok, qs[4], "the answer is fox .")]
    labels = {"popqa:1": Label("correct_match", 0), "popqa:2": Label("wrong_judged", 1),
              "popqa:3": Label("wrong_judged", 1), "tqa:1": Label("wrong_judged", 1),
              "popqa:4": Label("excluded", None)}
    swaps = {"tqa:1": SwapValues("tqa:1", "berlin", "germany")}
    base = "paris is the capital ."
    err, neu = "paris is not the capital .", "paris is indeed the capital ."
    pairs = [PlantedPair("tqa:1:negation", "tqa:1", "dev", "triviaqa", "negation", base, err, neu,
                         (8, 12), (8, 15), None, "not", None),
             PlantedPair("popqa:1:entity_swap", "popqa:1", "dev", "popqa", "entity_swap", "the answer is politician .",
                         "the answer is fox .", "the answer is dog .", (14, 17), (14, 17), "politician", "fox", "river")]
    items, counts = build_items(qs, answers, labels, pairs, swaps, tok, seed=20261107)
    by = {it.item_id: it for it in items}
    assert set(by) == {"popqa:1:natural", "popqa:2:natural", "tqa:1:natural",
                       "tqa:1:negation:error", "tqa:1:negation:neutral",
                       "popqa:1:entity_swap:error", "popqa:1:entity_swap:neutral"}
    assert counts["natural_skipped"] == {"no_answer_span": 1, "unlabelled": 1}
    nat = by["popqa:1:natural"]
    assert nat.text == prompt_text(tok, qs[0]) + "the answer is politician .<eos>"  # R27
    assert nat.text[slice(*nat.span)] == "answer is politician" and nat.label == 0
    assert nat.correct_value is None  # correct answers are not in the correct-value arm
    # natural error: canonical vs a same-prop PopQA canonical not in question/answer
    e = by["popqa:2:natural"]
    assert e.correct_value == "fox" and e.distractor == "politician"
    # TriviaQA natural error: frozen distractor
    assert by["tqa:1:natural"].correct_value == "paris" and by["tqa:1:natural"].distractor == "germany"
    neg = by["tqa:1:negation:error"]
    assert neg.text[slice(*neg.span)] == " not" and neg.label == 1 and neg.kind == "planted_error"
    assert neg.correct_value is None  # negation pairs have no distractor
    sw = by["popqa:1:entity_swap:error"]
    assert sw.text[slice(*sw.span)] == "fox" and sw.correct_value == "politician" and sw.distractor == "river"
    assert by["popqa:1:entity_swap:neutral"].label == 0 and by["popqa:1:entity_swap:neutral"].correct_value is None
    assert sw.row()["pair_id"] == "popqa:1:entity_swap" and sw.row()["edit_type"] == "entity_swap"


def test_build_items_cv_skips_value_in_answer():
    tok = tiny_tokenizer()
    qs = [q("popqa:1", "popqa", "fox"), q("popqa:2", "popqa", "dog")]
    answers = [rec(tok, qs[0], "the answer is fox or dog ."), rec(tok, qs[1], "the answer is river .")]
    labels = {"popqa:1": Label("wrong_judged", 1), "popqa:2": Label("correct_match", 0)}
    items, counts = build_items(qs, answers, labels, [], {}, tok, seed=1)
    assert items[0].correct_value is None and counts["cv_skipped"] == {"value_in_answer": 1}


def test_build_items_rejects_prompt_mismatch():
    tok = tiny_tokenizer()
    qs = [q("popqa:1", "popqa", "fox")]
    bad = AnswerRecord("popqa:1", "other prompt", "the answer is dog .", 0, "tiny", "none", "float32", "fp")
    with pytest.raises(ValueError, match="prompt"):
        build_items(qs, [bad], {"popqa:1": Label("wrong_judged", 1)}, [], {}, tok, seed=1)


def test_cv_hits_match_topk_hit_with_exclusion():
    from error_probes.capture import cv_hits
    from error_probes.readouts import topk_hit

    m, tok, lm = setup()
    text, plen, span = item(tok)
    res = capture_item(lm, m, text, plen, span, [1, 2], {"logit_lens": {1: torch.eye(64), 2: torch.eye(64)}})
    excluded = set(range(0, 512, 3))
    for c in range(0, 512, 37):
        cand, dist = {c, c + 1}, {c + 2}
        got = cv_hits(res, cand, dist, excluded)
        for (lens, layer), (ch, dh) in got.items():
            rows = res.lens_logits[lens][layer]
            assert ch == any(topk_hit(r, cand, 10, excluded) for r in rows)
            assert dh == any(topk_hit(r, dist, 10, excluded) for r in rows)


def test_build_items_natural_only_from_natural_pool():
    from dataclasses import replace as dc_replace

    tok = tiny_tokenizer()
    qs = [q("popqa:1", "popqa", "fox"), dc_replace(q("tqa:9", "triviaqa", "12", answer_type="Numerical"), pool="number")]
    answers = [rec(tok, qs[0], "the answer is fox ."), rec(tok, qs[1], "the answer is 12 .")]
    labels = {"popqa:1": Label("correct_match", 0), "tqa:9": Label("correct_match", 0)}
    items, _ = build_items(qs, answers, labels, [], {}, tok, seed=1)
    assert [it.item_id for it in items] == ["popqa:1:natural"]


def test_capture_forwards_through_multimodal_base():
    m, tok, lm = setup()
    text, plen, span = item(tok)
    calls = []
    hb = m.model.register_forward_hook(lambda mod, i, o: calls.append("base"))
    ht = m.model.language_model.register_forward_hook(lambda mod, i, o: calls.append("text"))
    capture_item(lm, m, text, plen, span, [1], {})
    hb.remove(), ht.remove()
    assert calls == ["text", "base"]  # the text decoder runs inside the multimodal base, once


# ---------------------------------------------------------------- R25: surface forms must differ

def _cv_pairs(tok, values):
    """One planted entity-swap pair per (correct, distractor), PopQA, built for build_items."""
    qs, pairs = [], []
    for i, (correct, distractor) in enumerate(values):
        qs.append(q(f"popqa:{i}", "popqa", correct))
        base = f"the answer is {correct} and everyone knows ."
        err = base.replace(correct, "fox", 1)
        pairs.append(PlantedPair(f"popqa:{i}:entity_swap", f"popqa:{i}", "dev", "popqa", "entity_swap", base,
                                 err, base.replace(correct, "dog", 1), (14, 17), (14, 17), correct, "fox",
                                 distractor))
    items, counts = build_items(qs, [], {}, pairs, {}, tok, seed=1)
    return {it.pair_id: it for it in items if it.kind == "planted_error"}, counts


def test_cv_skips_overlapping_surface_forms_tiny():
    tok = tiny_tokenizer()
    # "zebra" and "yak" are out of the tiny vocabulary: every surface form is <unk>
    by, counts = _cv_pairs(tok, [("zebra", "yak"), ("river", "dog")])
    assert by["popqa:0:entity_swap"].correct_value is None
    assert by["popqa:1:entity_swap"].correct_value == "river" and by["popqa:1:entity_swap"].distractor == "dog"
    assert counts["cv_skipped"] == {"surface_forms_overlap": 1}


@pytest.mark.gemma_tokenizer
@pytest.mark.skipif(not os.environ.get("GEMMA_TOKENIZER_DIR"), reason="GEMMA_TOKENIZER_DIR not set")
def test_cv_skips_overlapping_surface_forms_real_tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.environ["GEMMA_TOKENIZER_DIR"])
    by, counts = _cv_pairs(tok, [("1969", "1975"), ("Paris", "Lyon")])
    assert by["popqa:0:entity_swap"].correct_value is None  # digits: both start with "1"
    assert by["popqa:1:entity_swap"].correct_value == "Paris" and by["popqa:1:entity_swap"].distractor == "Lyon"
    assert counts["cv_skipped"] == {"surface_forms_overlap": 1}


# ---------------------------------------------------------------- R27: end-of-turn token after the answer

def test_build_items_append_end_of_turn_token_tiny():
    from error_probes.capture import end_of_turn_text

    tok = tiny_tokenizer()
    assert end_of_turn_text(tok) == "<eos>"
    qs = [q("popqa:1", "popqa", "politician")]
    answers = [rec(tok, qs[0], "the answer is politician")]  # span runs to the last character
    base = "the answer is politician ."
    pairs = [PlantedPair("popqa:1:negation", "popqa:1", "dev", "popqa", "negation", base,
                         "the answer is not politician .", "the answer is indeed politician .", (10, 14), (10, 17),
                         None, "not", None)]
    items, _ = build_items(qs, answers, {"popqa:1": Label("correct_match", 0)}, pairs, {}, tok, seed=1)
    assert [it.text[it.prompt_len:] for it in items] == [
        "the answer is politician<eos>", "the answer is not politician .<eos>",
        "the answer is indeed politician .<eos>"]
    nat = items[0]
    loc = locate(tok, nat.text, nat.prompt_len, nat.span)
    assert len(loc.windows["after32"]) == 1 and tok.decode(loc.ids[loc.windows["after32"][0]]) == "<eos>"


def test_cv_value_check_reads_answer_without_end_of_turn():
    tok = tiny_tokenizer()
    qs = [q("popqa:1", "popqa", "fox"), q("popqa:2", "popqa", "dog")]
    answers = [rec(tok, qs[0], "the answer is not fox"), rec(tok, qs[1], "the answer is river .")]
    labels = {"popqa:1": Label("wrong_judged", 1), "popqa:2": Label("correct_match", 0)}
    items, counts = build_items(qs, answers, labels, [], {}, tok, seed=1)
    # the correct value ends the answer: found in the answer, not hidden by the appended "<eos>"
    assert items[0].correct_value is None and counts["cv_skipped"] == {"value_in_answer": 1}


@pytest.mark.gemma_tokenizer
@pytest.mark.skipif(not os.environ.get("GEMMA_TOKENIZER_DIR"), reason="GEMMA_TOKENIZER_DIR not set")
def test_answer_without_final_punctuation_kept_real_tokenizer():
    from transformers import AutoTokenizer
    from error_probes.capture import end_of_turn_text

    tok = AutoTokenizer.from_pretrained(os.environ["GEMMA_TOKENIZER_DIR"])
    assert end_of_turn_text(tok) == "<turn|>"
    qs = [q("tqa:1", "triviaqa", "Elfriede Jelinek", answer_type="WikipediaEntity",
            question="Who wrote The Piano Teacher?")]
    answers = [rec(tok, qs[0], "The answer is Elfriede Jelinek")]
    items, counts = build_items(qs, answers, {"tqa:1": Label("correct_match", 0)}, [], {}, tok, seed=1)
    assert counts["natural_skipped"] == {}
    (it,) = items
    assert it.text.endswith("Elfriede Jelinek<turn|>") and it.text[slice(*it.span)].endswith("Elfriede Jelinek")
    loc = locate(tok, it.text, it.prompt_len, it.span)
    assert len(loc.windows["after32"]) == 1
    assert loc.ids[loc.windows["after32"][0]] == tok.convert_tokens_to_ids("<turn|>")


# ---------------------------------------------------------------- lens files: format and target block

def _jlens(path, layers=(0, 2), rel=-1, d=64):
    from workspace_lens.config import LensConfig
    from workspace_lens.lenses.jacobian_lens import JacobianLens

    conf = LensConfig(hf_model_name="tiny", checkpoint_name="t", source_layers=list(layers), d_model=d,
                      relative_end_transport_layer=rel)
    JacobianLens({l: torch.eye(d) for l in layers}, config=conf).save(str(path), dtype=torch.float32)
    return path


def test_lens_matrices_accepts_last_block_lenses(tmp_path):
    from error_probes.capture import lens_matrices

    mats, meta = lens_matrices(_jlens(tmp_path / "j.pt"), 4, 64)
    assert sorted(mats) == [0, 2] and mats[2].dtype == torch.float32 and torch.equal(mats[2], torch.eye(64))
    assert meta["format"] == "BaseLens.save" and meta["file_dtypes"] == ["float32"]
    for prov in ({"target_layer": 3}, None):
        ckpt = {"J": {1: torch.eye(64)}, "n_prompts": 1, "source_layers": [1], "d_model": 64}
        if prov:
            ckpt["provenance"] = prov
        torch.save(ckpt, tmp_path / "r.pt")
        mats, meta = lens_matrices(tmp_path / "r.pt", 4, 64)
        assert sorted(mats) == [1] and meta["format"] == "released"


def test_lens_matrices_refuses_other_target_blocks_and_experts(tmp_path):
    from error_probes.capture import lens_matrices

    with pytest.raises(ValueError, match="relative_end_transport_layer -2"):
        lens_matrices(_jlens(tmp_path / "j.pt", rel=-2), 4, 64)
    torch.save({"J": {1: torch.eye(64)}, "n_prompts": 1, "source_layers": [1], "d_model": 64,
                "provenance": {"target_layer": 2}}, tmp_path / "r.pt")
    with pytest.raises(ValueError, match="target_layer 2 is not the last block"):
        lens_matrices(tmp_path / "r.pt", 4, 64)
    torch.save({"experts": {0: torch.zeros(2, 64, 64)}, "pooled": {}, "config": {}}, tmp_path / "e.pt")
    with pytest.raises(ValueError, match="ExpertJacobians"):
        lens_matrices(tmp_path / "e.pt", 4, 64)
    with pytest.raises(ValueError, match=r"not \[64, 64\]"):
        lens_matrices(_jlens(tmp_path / "s.pt", d=32), 4, 64)


# ---------------------------------------------------------------- preflight helpers

def test_check_labels_requires_resolved_natural_labels():
    from dataclasses import replace as dc_replace
    from error_probes.capture import check_labels

    tok = tiny_tokenizer()
    qs = [q("popqa:1", "popqa", "fox"), q("popqa:2", "popqa", "dog"), q("popqa:3", "popqa", "river"),
          dc_replace(q("tqa:9", "triviaqa", "12", answer_type="Numerical"), pool="number")]
    answers = [rec(tok, x, "the answer is fox .") for x in qs]
    ok = {"popqa:1": Label("correct_match", 0), "popqa:2": Label("excluded", None),
          "popqa:3": Label("wrong_hand", 1)}
    check_labels(qs, answers, ok)  # number-pool answers are not checked
    with pytest.raises(ValueError, match=r"2 natural-pool answers .*popqa:2 \(needs_hand_check\), popqa:3 \(missing\)"):
        check_labels(qs, answers, {"popqa:1": ok["popqa:1"], "popqa:2": Label("needs_hand_check", None)})


def test_retokenised_mismatches_counts():
    from error_probes.capture import retokenised_mismatches

    tok = tiny_tokenizer()
    x = q("popqa:1", "popqa", "fox")
    r = rec(tok, x, "the answer is fox .")
    from dataclasses import replace as dc_replace
    got = retokenised_mismatches(tok, [dc_replace(r, n_new_tokens=5), dc_replace(r, qid="b", n_new_tokens=6), dc_replace(r, qid="c")])
    assert got == {"answers": 3, "differs": 1, "unknown": 1}


# ---------------------------------------------------------------- R33: entropy and self-check

def test_max_entropy_reads_the_previous_position_and_the_answer_without_the_eot():
    m, tok, lm = setup()
    text, plen, span = item(tok, answer=ANSWER + "<eos>", word="france")
    res = capture_item(lm, m, text, plen, span, [1], {})
    ids, _, logits = manual(m, tok, text)
    n_prompt = len(tok(text[:plen], add_special_tokens=False).input_ids)
    assert res.windows["answer"] == list(range(n_prompt, len(ids) - 1))  # every answer token, not <eos>
    assert int(ids[-1]) == tok.eos_token_id and res.windows["after32"][-1] == len(ids) - 1
    lp = torch.log_softmax(logits, -1)
    ent = -(lp.exp() * lp).sum(-1)
    assert set(res.output_max_entropy) == {"span", "after32", "answer"}
    for w, got in res.output_max_entropy.items():
        want = [ent[p - 1].item() for p in res.windows[w]]
        assert got == pytest.approx(max(want), abs=1e-4)
        assert res.output_mean_entropy[w] == pytest.approx(sum(want) / len(want), abs=1e-4)


@pytest.mark.gemma_tokenizer
@pytest.mark.skipif(not os.environ.get("GEMMA_TOKENIZER_DIR"), reason="GEMMA_TOKENIZER_DIR not set")
def test_answer_window_keeps_whitespace_tokens():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.environ["GEMMA_TOKENIZER_DIR"])
    prompt = tok.apply_chat_template([{"role": "user", "content": USER}], tokenize=False, add_generation_prompt=True)
    text = prompt + "The answer is\n\n1969.\n<turn|>"
    s = text.index("1969")
    loc = locate(tok, text, len(prompt), (s, s + 4))
    n_prompt = len(tok(prompt, add_special_tokens=False).input_ids)
    assert loc.windows["answer"] == list(range(n_prompt, len(loc.ids) - 1))


def test_p_true_score_is_the_log_ratio_of_wrong_to_correct():
    from error_probes.capture import p_true_score, p_true_text, p_true_word_ids

    m, tok, lm = setup()
    cfg = {"prompt": "{question} {answer} yes or no ?", "correct_word": "Yes", "wrong_word": "No"}
    yes, no = p_true_word_ids(tok, cfg)
    text = p_true_text(tok, "what is the capital of france ?", "paris {is} it", cfg["prompt"])
    assert "what is the capital of france ? paris {is} it yes or no ?" in text  # braces in an answer are kept
    _, _, logits = manual(m, tok, text)
    p = torch.softmax(logits[-1], -1)
    want = torch.log(p[sorted(no)].sum() / p[sorted(yes)].sum()).item()
    assert p_true_score(lm, text, yes, no) == pytest.approx(want, abs=1e-4)
    assert p_true_score(lm, text, no, yes) == pytest.approx(-want, abs=1e-4)
    with pytest.raises(ValueError, match="share a first token"):
        p_true_word_ids(tok, dict(cfg, wrong_word="yes"))
