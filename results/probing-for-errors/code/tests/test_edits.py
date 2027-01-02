import numpy as np

from error_probes.answers import AnswerRecord, Label, match_gold
from error_probes.data import Question
from error_probes.edits import (
    PlantedPair, build_all, build_entity_swap, build_negation, build_number_change,
    natural_distractor, read_pairs, validate_pair, write_pairs,
)
from error_probes.swaps import SwapValues


def rng(seed=0):
    return np.random.default_rng(seed)


def pq(qid, canonical, prop="capital", aliases=None, pool="natural", question="What is the capital of X?"):
    return Question(qid, "popqa", question, canonical, tuple(aliases or (canonical,)), prop, pool, "dev")


def tq(qid, canonical, aliases=None, answer_type="WikipediaEntity", pool="natural", question="Which city is on the Seine?"):
    return Question(qid, "triviaqa", question, canonical, tuple(aliases or (canonical,)), answer_type, pool, "dev")


BY_PROP = {"capital": ["Berlin", "Madrid", "Paris", "Rome"]}


def test_entity_swap_popqa_same_prop():
    q = pq("popqa:1", "Paris", aliases=("Paris", "City of Light"))
    ans = "The capital is Paris."
    p = build_entity_swap(q, ans, match_gold(ans, q.aliases), BY_PROP, {}, rng())
    assert p.edit_type == "entity_swap"
    assert p.error_value in {"Berlin", "Madrid", "Rome"}
    assert p.distractor in {"Berlin", "Madrid", "Rome"} and p.distractor != p.error_value
    assert p.base_answer == ans and p.replaced_value == "Paris"
    assert p.error_answer == f"The capital is {p.error_value}."
    assert p.neutral_answer == "The capital is City of Light."
    assert p.error_answer[slice(*p.error_span)] == p.error_value
    assert p.neutral_answer[slice(*p.neutral_span)] == "City of Light"
    assert p.pair_id == "popqa:1:entity_swap" and validate_pair(p) == []


def test_entity_swap_triviaqa_uses_frozen_values():
    q = tq("tqa:9", "Paris", aliases=("Paris", "Paname"))
    ans = "It is Paris."
    sw = {"tqa:9": SwapValues("tqa:9", "Lyon", "Nice")}
    p = build_entity_swap(q, ans, match_gold(ans, q.aliases), {}, sw, rng())
    assert (p.error_value, p.distractor) == ("Lyon", "Nice")
    assert p.error_answer == "It is Lyon." and p.neutral_answer == "It is Paname."


def test_entity_swap_drops_without_neutral_alias():
    q = tq("tqa:9", "Paris", aliases=("Paris", "Pa", "paris!", "Paris France"))
    ans = "It is Paris."
    sw = {"tqa:9": SwapValues("tqa:9", "Lyon", "Nice")}
    assert build_entity_swap(q, ans, match_gold(ans, q.aliases), {}, sw, rng()) is None


def test_negation_inserts_not_and_indeed():
    p = build_negation(tq("tqa:1", "Paris"), "Paris is the capital of France.", rng())
    assert p.error_answer == "Paris is not the capital of France."
    assert p.neutral_answer == "Paris is indeed the capital of France."
    assert p.error_answer[slice(*p.error_span)].strip() == "not"
    assert p.neutral_answer[slice(*p.neutral_span)].strip() == "indeed"
    assert p.replaced_value is None and p.distractor is None and validate_pair(p) == []


def test_negation_needs_lowercase_copula():
    assert build_negation(tq("tqa:1", "Paris"), "Paris, France. Is it? IS", rng()) is None


def test_number_change_basic():
    q = tq("tqa:5", "1066", aliases=("1066",), answer_type="Numerical", pool="number")
    ans = "It happened in 1066."
    p = build_number_change(q, ans, match_gold(ans, q.aliases), rng())
    assert p.neutral_answer == "It happened in the year 1066."
    assert 1 <= abs(int(p.error_value) - 1066) <= 20
    assert p.distractor != p.error_value and p.replaced_value == "1066"
    assert p.error_answer[slice(*p.error_span)] == p.error_value
    assert validate_pair(p) == []


def test_number_change_drops_non_number_and_no_neutral():
    q = tq("tqa:5", "250", aliases=("250",), answer_type="Numerical", pool="number")
    ans = "About 250 of them."
    assert build_number_change(q, ans, match_gold(ans, q.aliases), rng()) is None
    q2 = tq("tqa:6", "Everest", aliases=("Everest",), answer_type="Numerical", pool="number")
    assert build_number_change(q2, "Everest.", (0, 7), rng()) is None
    q3 = tq("tqa:7", "Three", aliases=("Three",), answer_type="WikipediaEntity", pool="number")
    assert build_number_change(q3, "Three.", (0, 5), rng()) is None


def test_number_change_redraws_when_error_is_gold(monkeypatch):
    import error_probes.edits as edits

    q = tq("tqa:5", "10", aliases=("10", "eleven", "12"), answer_type="Numerical", pool="number")
    ans = "It was 10."
    draws = iter([11, 12, 15, 15, 16])  # 11 gold by value, 12 gold by text, 15 ok; distractor: 15 repeats, 16 ok
    monkeypatch.setattr(edits, "change", lambda value, rng, form: next(draws))
    p = build_number_change(q, ans, match_gold(ans, q.aliases), rng())
    assert (p.error_value, p.distractor) == ("15", "16")
    assert next(draws, None) is None


def test_triviaqa_swap_values_checked_against_answer():
    from error_probes.edits import _entity_swap

    q = tq("tqa:9", "Paris", aliases=("Paris", "Paname"))
    ans = "Paris, not Lyon or Nice."
    span = match_gold(ans, q.aliases)
    assert _entity_swap(q, ans, span, {}, {"tqa:9": SwapValues("tqa:9", "Lyon", "Rome")}, rng())[1] == "error_in_context"
    assert _entity_swap(q, ans, span, {}, {"tqa:9": SwapValues("tqa:9", "Rome", "Nice")}, rng())[1] == "distractor_in_context"
    p = build_entity_swap(q, ans, span, {}, {"tqa:9": SwapValues("tqa:9", "Rome", "Oslo")}, rng())
    assert (p.error_value, p.distractor) == ("Rome", "Oslo")


def good_pair(**kw):
    base = dict(pair_id="a:negation", qid="a", split="dev", source="triviaqa", edit_type="negation",
                base_answer="X is Y.", error_answer="X is not Y.", neutral_answer="X is indeed Y.",
                error_span=(4, 8), neutral_span=(4, 11), replaced_value=None, error_value="not", distractor=None)
    base.update(kw)
    return PlantedPair(**base)


def test_validate_pair_catches_changed_context():
    assert validate_pair(good_pair()) == []
    assert validate_pair(good_pair(error_answer="X was not Y.")) != []
    assert validate_pair(good_pair(neutral_answer="X is indeed Z.")) != []
    assert validate_pair(good_pair(error_span=(4, 4))) != []
    assert validate_pair(good_pair(neutral_answer="X is not Y.", neutral_span=(4, 8))) != []


def test_pairs_round_trip(tmp_path):
    ps = [good_pair(), good_pair(pair_id="b:negation", qid="b")]
    write_pairs(ps, tmp_path / "p.jsonl")
    assert read_pairs(tmp_path / "p.jsonl") == ps


def synthetic(n_nat=300, n_num=60, n_top=100):
    qs, ans, labels, swaps = [], [], {}, {}

    def add(q, text):
        qs.append(q)
        ans.append(AnswerRecord(q.qid, "p", text, 1, "m", "r", "bf16", "f"))
        labels[q.qid] = Label("correct_match", 0)

    for i in range(n_nat):
        c = f"City{i}"
        add(pq(f"popqa:{i}", c, aliases=(c, f"Alias{i}y")), f"The capital is {c} and it is old.")
        c2 = f"Town{i}"
        add(tq(f"tqa:{i}", c2, aliases=(c2, f"Alias{i}x")), f"It is {c2}.")
        swaps[f"tqa:{i}"] = SwapValues(f"tqa:{i}", f"Swap{i}", f"Dist{i}")
    for pool, n, tag in (("number", n_num, "n"), ("number_topup", n_top, "t")):
        for i in range(n):
            v = 10 + i % 80
            add(tq(f"tqa:{tag}{i}", str(v), aliases=(str(v),), answer_type="Numerical", pool=pool), f"It was {v}.")
    return qs, ans, labels, swaps


CFG = {"seed": 20261107, "pairs_per_type": 50}


def test_build_all_rejects_duplicate_answer_qids():
    import pytest

    qs, ans, labels, swaps = synthetic(n_nat=3, n_num=0, n_top=0)
    with pytest.raises(ValueError, match="duplicate qid in answers"):
        build_all(qs, ans + [ans[0]], labels, swaps, CFG)


def test_build_all_caps_per_type():
    qs, ans, labels, swaps = synthetic()
    pairs, counts = build_all(qs, ans, labels, swaps, {**CFG, "pairs_per_type": 334})
    by = {t: [p for p in pairs if p.edit_type == t] for t in ("entity_swap", "number_change", "negation")}
    assert len(by["entity_swap"]) == 334 and len(by["negation"]) == 334
    assert len(by["number_change"]) == 60 + 100 and counts["topup_used"] == 100
    assert counts["built"]["number_change"] == 160
    assert len({p.pair_id for p in pairs}) == len(pairs)
    assert all(validate_pair(p) == [] for p in pairs)
    # TriviaQA numerical never used for entity swap
    assert not any(p.edit_type == "entity_swap" and "tqa:n" in p.qid for p in pairs)


def test_build_all_topup_only_when_short_and_deterministic():
    qs, ans, labels, swaps = synthetic()
    a, ca = build_all(qs, ans, labels, swaps, CFG)
    b, cb = build_all(qs, ans, labels, swaps, CFG)
    assert a == b and ca == cb
    assert ca["topup_used"] == 0
    nums = [p for p in a if p.edit_type == "number_change"]
    assert len(nums) == 50 and all(":n" in p.qid and ":t" not in p.qid for p in nums)


def test_build_all_skips_unlabelled_and_wrong():
    qs, ans, labels, swaps = synthetic(n_nat=5, n_num=0, n_top=0)
    labels["popqa:0"] = Label("wrong_judged", 1)
    del labels["tqa:0"]
    pairs, _ = build_all(qs, ans, labels, swaps, CFG)
    assert not any(p.qid in ("popqa:0", "tqa:0") for p in pairs)


import pytest


@pytest.mark.parametrize("wrap", ["**{}**", '"{}"', "({})", "'{}'"])
def test_entity_swap_edits_inside_wrapping_punctuation(wrap):
    q = tq("tqa:9", "Paris", aliases=("Paris", "Paname"))
    ans = f"It is {wrap.format('Paris')}."
    sw = {"tqa:9": SwapValues("tqa:9", "Lyon", "Nice")}
    p = build_entity_swap(q, ans, match_gold(ans, q.aliases), {}, sw, rng())
    assert p.replaced_value == "Paris"
    assert p.error_answer == f"It is {wrap.format('Lyon')}."
    assert p.neutral_answer == f"It is {wrap.format('Paname')}."
    assert p.error_answer[slice(*p.error_span)] == "Lyon"
    assert validate_pair(p) == []


@pytest.mark.parametrize("wrap", ["**{}**", '"{}"', "({})"])
def test_number_change_edits_inside_wrapping_punctuation(wrap):
    q = tq("tqa:5", "21", aliases=("21",), answer_type="Numerical", pool="number")
    ans = f"It was {wrap.format('21')}."
    p = build_number_change(q, ans, match_gold(ans, q.aliases), rng())
    assert p is not None and p.replaced_value == "21"
    assert p.neutral_answer == f"It was {wrap.format('twenty-one')}."
    assert p.error_answer == f"It was {wrap.format(p.error_value)}."
    assert p.error_answer[slice(*p.error_span)] == p.error_value


@pytest.mark.parametrize("ans", ["It was in July 1969.", "In the year 1969.", "1969."])
def test_year_without_in_has_no_neutral(ans):
    q = tq("tqa:5", "1969", aliases=("1969",), answer_type="Numerical", pool="number")
    assert build_number_change(q, ans, match_gold(ans, q.aliases), rng()) is None


def test_year_after_in_capitalised():
    q = tq("tqa:5", "1969", aliases=("1969",), answer_type="Numerical", pool="number")
    ans = "In 1969 it ended."
    p = build_number_change(q, ans, match_gold(ans, q.aliases), rng())
    assert p.neutral_answer == "In the year 1969 it ended."


def test_popqa_distractor_and_error_absent_from_question_and_answer():
    q = pq("popqa:1", "Paris", aliases=("Paris", "City of Light"), question="What is the capital of Berlin province?")
    ans = "Paris, unlike Madrid, is the capital."
    # Berlin (question) and Madrid (answer outside span) excluded: only Rome left, so no distractor
    assert build_entity_swap(q, ans, match_gold(ans, q.aliases), BY_PROP, {}, rng()) is None
    ans2 = "The capital is Paris."
    for s in range(30):
        p = build_entity_swap(q, ans2, match_gold(ans2, q.aliases), BY_PROP, {}, rng(s))
        assert {p.error_value, p.distractor} == {"Madrid", "Rome"}


def test_number_values_absent_from_question_and_answer():
    q = tq("tqa:5", "30", aliases=("30",), answer_type="Numerical", pool="number", question="Is it 33 or 30?")
    ans = "It was 30, not 34."
    for s in range(300):
        p = build_number_change(q, ans, match_gold(ans, q.aliases), rng(s))
        if p:
            assert not {p.error_value, p.distractor} & {"33", "34"}


def test_number_gold_by_value():
    q = tq("tqa:5", "10", aliases=("10", "eleven", "twelve", "nine", "eight"), answer_type="Numerical", pool="number")
    ans = "It was 10."
    built = 0
    for s in range(200):
        p = build_number_change(q, ans, match_gold(ans, q.aliases), rng(s))
        if p:
            built += 1
            assert p.error_value not in {"8", "9", "11", "12"} and p.distractor not in {"8", "9", "11", "12"}
    assert built > 150


def test_negation_skips_already_negated_copula():
    q = tq("tqa:1", "Paris")
    assert build_negation(q, "Paris is not the capital.", rng()) is None
    assert build_negation(q, "Paris isn't the capital.", rng()) is None
    p = build_negation(q, "It is not Lyon but was Paris.", rng())
    assert p.error_answer == "It is not Lyon but was not Paris."
    assert p.neutral_answer == "It is not Lyon but was indeed Paris."


def test_negation_drop_reason_already_negated():
    from error_probes.edits import _negation

    assert _negation(tq("t", "P"), "P is not X.", rng())[1] == "already_negated"
    assert _negation(tq("t", "P"), "P walks.", rng())[1] == "no_copula"


def test_neutral_alias_drops_duplicate_leading_article():
    q = tq("tqa:9", "Hague", aliases=("Hague", "The Den Haag"))
    ans = "It is the Hague."
    sw = {"tqa:9": SwapValues("tqa:9", "Lyon", "Nice")}
    p = build_entity_swap(q, ans, match_gold(ans, q.aliases), {}, sw, rng())
    assert p.neutral_answer == "It is the Den Haag."
    ans = "It is Hague."
    p = build_entity_swap(q, ans, match_gold(ans, q.aliases), {}, sw, rng())
    assert p.neutral_answer == "It is The Den Haag."


def test_config_has_pairs_per_type():
    import json
    from pathlib import Path

    cfg = json.loads((Path(__file__).parent.parent / "configs/data.json").read_text())
    assert cfg["pairs_per_type"] == 334
    with pytest.raises(KeyError):
        build_all([], [], {}, {}, {"seed": 1})


# ---------------------------------------------------------------- natural distractor (task 9)

def test_natural_distractor_popqa_same_prop_not_gold_question_or_answer():
    q = pq("popqa:1", "Paris", question="What is the capital of Rome?")
    for seed in range(20):
        d = natural_distractor(q, "The capital is Madrid.", BY_PROP, {}, rng(seed))
        assert d == "Berlin"  # Paris is gold, Rome in the question, Madrid in the answer


def test_natural_distractor_popqa_none_when_pool_empty():
    q = pq("popqa:1", "Paris", prop="unknown")
    assert natural_distractor(q, "It is Rome.", BY_PROP, {}, rng()) is None


def test_natural_distractor_triviaqa_uses_frozen_distractor():
    q = tq("tqa:1", "Paris")
    swaps = {"tqa:1": SwapValues("tqa:1", "Lyon", "Marseille")}
    assert natural_distractor(q, "It is Rome.", BY_PROP, swaps, rng()) == "Marseille"
    assert natural_distractor(q, "It is Rome.", BY_PROP, {}, rng()) is None


def test_natural_distractor_numerical_changes_canonical_value():
    q = tq("tqa:2", "1969", answer_type="Numerical", question="When did it land?")
    for seed in range(20):
        d = natural_distractor(q, "It landed in 1970.", BY_PROP, {}, rng(seed))
        assert d is not None and d.isdigit() and d not in ("1969", "1970")
        assert 1 <= abs(int(d) - 1969) <= 20
    assert natural_distractor(tq("tqa:3", "many", answer_type="Numerical"), "x", BY_PROP, {}, rng()) is None


def test_natural_distractor_deterministic_from_rng():
    q = pq("popqa:1", "Paris")
    a = [natural_distractor(q, "It is Oslo.", BY_PROP, {}, rng(7)) for _ in range(3)]
    assert len(set(a)) == 1


def test_build_all_never_edits_the_restated_question():
    q = tq("tqa:9", "Quebec City", aliases=("Quebec", "Quebec City", "Ville de Québec", "Stadacona"),
           question="What is the capital of Quebec?")
    ans = [AnswerRecord(q.qid, "", "The capital of Quebec is Quebec City.", 0, "m", "r", "d", "f")]
    pairs, _ = build_all([q], ans, {q.qid: Label("correct_match", 0)}, {q.qid: SwapValues(q.qid, "Montreal", "Laval")}, CFG)
    swap = next(p for p in pairs if p.edit_type == "entity_swap")
    assert swap.error_answer == "The capital of Quebec is Montreal." and swap.replaced_value == "Quebec City"
    # an accepted answer that the question already names is no neutral wording either: it would say nothing
    q = tq("tqa:8", "Dandruff", aliases=("Dandruff", "Pityriasis capitis", "Scurf"),
           question="Pityriasis capitis is the technical term for what?")
    ans = [AnswerRecord(q.qid, "", "Pityriasis capitis is the technical term for dandruff.", 0, "m", "r", "d", "f")]
    pairs, _ = build_all([q], ans, {q.qid: Label("correct_match", 0)}, {q.qid: SwapValues(q.qid, "Ringworm", "Eczema")}, CFG)
    swap = next(p for p in pairs if p.edit_type == "entity_swap")
    assert swap.neutral_answer == "Pityriasis capitis is the technical term for Scurf."
    assert swap.replaced_value == "dandruff"
