"""Integer parsing, rendering and perturbation for number-change pairs (spec section 5)."""
from __future__ import annotations

import re

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
         "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy", 8: "eighty", 9: "ninety"}

MAX_WORD_VALUE = 100


def _words(n: int) -> str:
    if n < 0 or n > MAX_WORD_VALUE:
        raise ValueError(f"cannot spell {n} as words (supported 0-{MAX_WORD_VALUE})")
    if n < 20:
        return _ONES[n]
    if n == 100:
        return "one hundred"
    tens, ones = divmod(n, 10)
    return _TENS[tens] + (f"-{_ONES[ones]}" if ones else "")


_WORD_VALUES = {_words(n): n for n in range(MAX_WORD_VALUE + 1)}
_DIGITS = re.compile(r"\d+")
_DIGITS_COMMA = re.compile(r"\d{1,3}(,\d{3})+")


def parse_number(text: str) -> tuple[int, str] | None:
    """(value, form) for a whole-text integer, else None. Forms: digits, digits_comma, words, Words."""
    t = text.strip()
    if _DIGITS_COMMA.fullmatch(t):
        return int(t.replace(",", "")), "digits_comma"
    if _DIGITS.fullmatch(t):
        return int(t), "digits"
    if t in _WORD_VALUES:
        return _WORD_VALUES[t], "words"
    if t[:1].isupper() and t.lower() in _WORD_VALUES and t[1:] == t[1:].lower():
        return _WORD_VALUES[t.lower()], "Words"
    return None


def render(value: int, form: str) -> str:
    if form == "digits":
        return str(value)
    if form == "digits_comma":
        return f"{value:,}"
    if form == "words":
        return _words(value)
    if form == "Words":
        return _words(value).capitalize()
    raise ValueError(f"unknown number form: {form}")


def is_year(value: int) -> bool:
    return 1000 <= value <= 2100


def change(value: int, rng, form: str) -> int:
    """A different positive integer: plain-digit years +-1..20, other values x(1 +- 0.10..0.50) rounded."""
    sign = 1 if rng.random() < 0.5 else -1
    if form == "digits" and is_year(value):
        new = value + sign * int(rng.integers(1, 21))
    else:
        new = round(value * (1 + sign * float(rng.uniform(0.10, 0.50))))
    if new == value or new <= 0:
        new = value + 1 if (new <= 0 or value <= 1) else value + sign
    return new


def neutral_form(value: int, form: str, preceded_by_in: bool) -> str | None:
    """A reformatting of the same value, or None when no natural one exists."""
    if form == "digits" and is_year(value):
        return f"the year {value}" if preceded_by_in else None
    if form == "digits":
        if 0 <= value <= MAX_WORD_VALUE:
            return render(value, "words")
        if value >= 1000:
            return render(value, "digits_comma")
        return None
    if form == "digits_comma":
        return render(value, "digits") if value >= 1000 else None
    if form in ("words", "Words"):
        return render(value, "digits")
    return None
