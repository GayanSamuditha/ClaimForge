import pytest

from noteforge.extraction.grounding import grounding_score, has_meat_signal


NOTE = (
    "Patient is a 65-year-old male with hypertension managed with lisinopril. "
    "Blood pressure monitored at 148/92 mmHg. Assessment: essential hypertension. "
    "Plan: continue antihypertensive therapy and follow up in 4 weeks."
)


# ---------------------------------------------------------------------------
# grounding_score
# ---------------------------------------------------------------------------

def test_exact_match_is_one():
    span = "Blood pressure monitored at 148/92 mmHg."
    assert grounding_score(span, NOTE) == 1.0


def test_full_note_substring_scores_one():
    span = "hypertension managed with lisinopril"
    assert grounding_score(span, NOTE) == 1.0


def test_fuzzy_near_match_high_score():
    # single-word typo in the span
    span = "Blood presure monitored at 148/92 mmHg."
    assert grounding_score(span, NOTE) >= 0.85


def test_completely_unrelated_span_low_score():
    span = "patient underwent appendectomy without complications"
    assert grounding_score(span, NOTE) < 0.6


def test_empty_span_returns_zero():
    assert grounding_score("", NOTE) == 0.0


def test_span_longer_than_note_handled():
    long_span = NOTE * 3
    score = grounding_score(long_span, NOTE)
    assert 0.0 <= score <= 1.0


def test_score_bounded():
    for span in ["x", "hypertension", NOTE, "zzzzzzzzz"]:
        s = grounding_score(span, NOTE)
        assert 0.0 <= s <= 1.0, f"out of bounds for span={span!r}"


# ---------------------------------------------------------------------------
# has_meat_signal
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("span,expected", [
    ("Blood pressure monitored at 148 mmHg", True),
    ("hypertension evaluated during visit", True),
    ("diabetes assessed, HbA1c 8.1%", True),
    ("treated with lisinopril daily", True),
    ("therapy continued as prescribed", True),
    ("patient managed on metformin", True),
    ("follow-up scheduled in 4 weeks", True),
    ("referred to cardiology", True),
    # no MEAT keyword
    ("hypertension noted in history", False),
    ("history of diabetes", False),
    ("", False),
])
def test_meat_signal(span: str, expected: bool):
    assert has_meat_signal(span) is expected


def test_meat_keyword_with_punctuation():
    # punctuation attached to keyword should not break detection
    assert has_meat_signal("hypertension monitored.") is True
    assert has_meat_signal("condition assessed,") is True
