import numpy as np
import pytest

from error_probes.numbers import change, neutral_form, parse_number, render


@pytest.mark.parametrize("text,value,form", [
    ("Three", 3, "Words"), ("three", 3, "words"), ("twenty-one", 21, "words"), ("Twenty-one", 21, "Words"),
    ("100", 100, "digits"), ("1,000", 1000, "digits_comma"), ("1066", 1066, "digits"),
    ("one hundred", 100, "words"),
])
def test_number_words_round_trip(text, value, form):
    assert parse_number(text) == (value, form)
    assert render(value, form) == text


@pytest.mark.parametrize("text", ["", "1,00", "three apples", "TWENTY", "1.5", "101st", "one hundred one"])
def test_parse_rejects(text):
    assert parse_number(text) is None


def test_change_never_returns_input_or_nonpositive():
    rng = np.random.default_rng(0)
    for v in [1, 2, 3, 5, 10, 99, 100, 1066, 1000, 2100, 5000, 123456]:
        for _ in range(1000 // 12 + 1):
            n = change(v, rng, form='digits')
            assert n != v and n > 0


def test_year_change_within_20():
    rng = np.random.default_rng(1)
    for _ in range(500):
        assert 1 <= abs(change(1066, rng, form='digits') - 1066) <= 20


def test_non_year_change_scale():
    rng = np.random.default_rng(2)
    for _ in range(500):
        n = change(200, rng, form='digits')
        assert 100 <= n <= 300 and n != 200


def test_neutral_form_cases():
    assert neutral_form(3, "digits", False) == "three"
    assert neutral_form(21, "words", False) == "21"
    assert neutral_form(21, "Words", False) == "21"
    assert neutral_form(1000, "digits_comma", False) == "1000"
    assert neutral_form(5000, "digits", False) == "5,000"
    assert neutral_form(1066, "digits", True) == "the year 1066"
    assert neutral_form(1066, "digits", False) is None
    assert neutral_form(2500, "digits", False) == "2,500"
    assert neutral_form(250, "digits", False) is None
    assert neutral_form(250, "digits", True) is None


def test_comma_form_thousands_are_not_years():
    rng = np.random.default_rng(3)
    deltas = [abs(change(1500, rng, form="digits_comma") - 1500) for _ in range(500)]
    assert max(deltas) > 20 and all(150 - 1 <= d <= 750 + 1 for d in deltas if d > 20)
    assert min(deltas) >= 1
    assert all(1 <= abs(change(1500, rng, form="digits") - 1500) <= 20 for _ in range(200))
