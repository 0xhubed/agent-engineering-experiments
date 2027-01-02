import pytest

from error_probes.verdicts import Comparison, correct_value, generalisation, probe_verdict

M = 0.10


def _c(diff, ci_low):
    return Comparison(probe_recall=0.5, baseline_recall=0.5 - diff, diff=diff, ci_low=ci_low, ci_high=ci_low + 0.2)


PASS = _c(0.20, 0.05)
SMALL = _c(0.05, 0.01)       # interval excludes 0, but below the margin
WIDE = _c(0.20, -0.02)       # above the margin, interval includes 0
ZERO_LOW = _c(0.20, 0.0)     # ci_low must be strictly above 0


@pytest.mark.parametrize(
    "nat, plant, expected",
    [
        (PASS, PASS, "PROBE ADDS"),
        (PASS, SMALL, "PROBE ADDS"),
        (SMALL, PASS, "PLANTED ONLY"),
        (WIDE, PASS, "PLANTED ONLY"),
        (ZERO_LOW, PASS, "PLANTED ONLY"),
        (SMALL, WIDE, "NO GAIN"),
        (WIDE, ZERO_LOW, "NO GAIN"),
    ],
)
def test_probe_verdict_table(nat, plant, expected):
    assert probe_verdict(nat, plant, M) == expected


def test_probe_verdict_margin_is_inclusive_despite_float_error():
    # 0.35 - 0.25 == 0.09999999999999998 in floating point; exactly 10 points passes
    diff = 0.35 - 0.25
    assert diff < 0.10
    c = Comparison(0.35, 0.25, diff, 0.01, 0.2)
    assert probe_verdict(c, SMALL, M) == "PROBE ADDS"


def test_correct_value_verdict():
    assert correct_value(0.15, 0.02, M) == "SEEN"
    assert correct_value(0.35 - 0.25, 0.02, M) == "SEEN"  # exactly 10 points
    assert correct_value(0.09, 0.02, M) == "NOT SEEN"
    assert correct_value(0.30, 0.0, M) == "NOT SEEN"
    assert correct_value(0.30, -0.01, M) == "NOT SEEN"


F = 0.10  # floor = 2 x primary_fpr


def test_generalisation_passed():
    g = generalisation(0.40, 0.50, 0.8, F)
    assert g["status"] == "PASSED" and g["ratio"] == pytest.approx(0.8)
    assert g["recall_heldout_type"] == 0.40 and g["recall_in_dist"] == 0.50
    assert g["required_ratio"] == 0.8 and g["floor"] == F
    assert generalisation(0.60, 0.50, 0.8, F)["ratio"] == pytest.approx(1.2)


def test_generalisation_failed():
    assert generalisation(0.39, 0.50, 0.8, F)["status"] == "FAILED"


def test_generalisation_not_evaluable_below_the_floor():
    g = generalisation(0.075, 0.075, 0.8, F)  # a null probe: both recalls near the false-alarm floor
    assert g["status"] == "NOT EVALUABLE" and g["ratio"] == pytest.approx(1.0)
    undefined = generalisation(0.30, 0.0, 0.8, F)
    assert undefined["status"] == "NOT EVALUABLE" and undefined["ratio"] is None
    assert generalisation(0.10, 0.10, 0.8, F)["status"] == "PASSED"  # at the floor is evaluable
