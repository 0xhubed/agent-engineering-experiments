"""Pre-registered verdicts (draft 8 sections 2 and 5; spec section 8).

Each verdict returns its label plus, where it has them, the numbers that decided it.
Comparisons against a margin are inclusive ("at least 10 points") and allow EPS of
floating-point error, so that e.g. 0.35 - 0.25 (= 0.0999...98) counts as 10 points.
"""
from __future__ import annotations

from dataclasses import dataclass

EPS = 1e-9


@dataclass
class Comparison:
    probe_recall: float
    baseline_recall: float
    diff: float  # probe_recall - baseline_recall
    ci_low: float  # paired cluster-bootstrap 95% interval of diff
    ci_high: float


def _passes(diff: float, ci_low: float, margin: float) -> bool:
    return diff >= margin - EPS and ci_low > 0


def comparison_passes(c: Comparison, margin: float) -> bool:
    return _passes(c.diff, c.ci_low, margin)


def probe_verdict(nat: Comparison, plant: Comparison, margin: float) -> str:
    """PROBE ADDS if the probe beats the strongest output baseline (chosen on dev) on natural errors; PLANTED ONLY if only on planted; else NO GAIN."""
    if comparison_passes(nat, margin):
        return "PROBE ADDS"
    if comparison_passes(plant, margin):
        return "PLANTED ONLY"
    return "NO GAIN"


def generalisation(recall_heldout_type: float, recall_in_dist: float, ratio: float, floor: float) -> dict:
    """Status of the generalisation check (draft 8 section 2; floor from rulings R21).

    NOT EVALUABLE when in-distribution recall is below `floor` (the analysis passes 2 x primary_fpr):
    a probe that learned nothing has both recalls near the false-alarm rate, and their ratio is then
    noise. Otherwise PASSED if recall on the held-out edit type is at least `ratio` of in-distribution
    recall, else FAILED. The ratio is reported whenever in-distribution recall is above 0 (else null).
    """
    observed = recall_heldout_type / recall_in_dist if recall_in_dist > 0 else None
    if recall_in_dist < floor - EPS:
        status = "NOT EVALUABLE"
    else:
        status = "PASSED" if observed >= ratio - EPS else "FAILED"
    return {
        "status": status,
        "ratio": observed,
        "required_ratio": ratio,
        "floor": floor,
        "recall_heldout_type": recall_heldout_type,
        "recall_in_dist": recall_in_dist,
    }


def correct_value(diff: float, ci_low: float, margin: float) -> str:
    """SEEN if correct-value hits exceed distractor hits by at least `margin` and the interval excludes 0."""
    return "SEEN" if _passes(diff, ci_low, margin) else "NOT SEEN"
