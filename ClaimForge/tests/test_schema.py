import pytest
from pydantic import ValidationError

from noteforge.app.schemas import CodeFlag, CodedFinding


# ---------------------------------------------------------------------------
# CodeFlag
# ---------------------------------------------------------------------------

def test_codeflag_values():
    assert CodeFlag.no_meat_evidence == "no_meat_evidence"
    assert CodeFlag.weak_support == "weak_support"


def test_codeflag_from_string():
    assert CodeFlag("weak_support") is CodeFlag.weak_support


# ---------------------------------------------------------------------------
# CodedFinding — valid construction
# ---------------------------------------------------------------------------

def test_valid_three_char_code():
    f = CodedFinding(icd10="I10", confidence=0.9, evidence_span="bp monitored")
    assert f.icd10 == "I10"
    assert f.hcc is None
    assert f.flags == []


def test_valid_code_with_decimal():
    f = CodedFinding(icd10="E11.9", confidence=0.8, evidence_span="diabetes managed")
    assert f.icd10 == "E11.9"


def test_valid_code_with_long_suffix():
    f = CodedFinding(icd10="S93.401A", confidence=0.7, evidence_span="ankle sprain assessed")
    assert f.icd10 == "S93.401A"


def test_all_fields():
    f = CodedFinding(
        icd10="J20.9",
        hcc=None,
        confidence=0.95,
        evidence_span="acute bronchitis treated with inhaler",
        flags=[CodeFlag.weak_support],
    )
    assert f.flags == [CodeFlag.weak_support]


def test_hcc_positive_integer():
    f = CodedFinding(icd10="E11.9", confidence=0.9, evidence_span="diabetes", hcc=19)
    assert f.hcc == 19


# ---------------------------------------------------------------------------
# CodedFinding — invalid inputs rejected
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_code", [
    "i10",         # lowercase
    "1I0",         # digit first
    "TOOLONG",     # too long prefix
    "E11.99999",   # decimal part too long
    "",            # empty
    "E-1.9",       # hyphen
])
def test_invalid_icd10_pattern(bad_code):
    with pytest.raises(ValidationError):
        CodedFinding(icd10=bad_code, confidence=0.5, evidence_span="x")


def test_confidence_below_zero_rejected():
    with pytest.raises(ValidationError):
        CodedFinding(icd10="I10", confidence=-0.1, evidence_span="x")


def test_confidence_above_one_rejected():
    with pytest.raises(ValidationError):
        CodedFinding(icd10="I10", confidence=1.1, evidence_span="x")


def test_empty_evidence_span_rejected():
    with pytest.raises(ValidationError):
        CodedFinding(icd10="I10", confidence=0.5, evidence_span="")


def test_hcc_zero_rejected():
    with pytest.raises(ValidationError):
        CodedFinding(icd10="I10", confidence=0.5, evidence_span="x", hcc=0)


def test_hcc_negative_rejected():
    with pytest.raises(ValidationError):
        CodedFinding(icd10="I10", confidence=0.5, evidence_span="x", hcc=-1)


# ---------------------------------------------------------------------------
# Serialisation round-trip
# ---------------------------------------------------------------------------

def test_roundtrip_json():
    f = CodedFinding(
        icd10="J32.9",
        confidence=0.85,
        evidence_span="chronic sinusitis managed",
        flags=[CodeFlag.no_meat_evidence],
    )
    restored = CodedFinding.model_validate_json(f.model_dump_json())
    assert restored == f
