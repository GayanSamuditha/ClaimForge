"""
Call Ollama for ICD-10 extraction and parse the response into CodedFinding objects.

Uses Ollama's structured-output (format=schema) for schema-constrained decoding.
Falls back to plain JSON parsing if constrained decoding fails.
"""

from __future__ import annotations

import json
import re
import time

import ollama
from pydantic import BaseModel, Field, ValidationError

from noteforge.app.schemas import CodeFlag, CodedFinding
from noteforge.extraction.grounding import grounding_score, has_meat_signal
from noteforge.extraction.prompts import SYSTEM_PROMPT, build_prompt

_ICD10_RE = re.compile(r"^[A-Z][0-9]{2}(\.[A-Z0-9]{1,4})?$")
_GROUNDING_THRESHOLD = 0.9


# Relaxed schema for Ollama structured output — no regex constraint on icd10
# so grammar-constrained sampling doesn't choke on the pattern.
class _RawFinding(BaseModel):
    icd10: str
    hcc: int | None = None
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    evidence_span: str = ""
    flags: list[str] = Field(default_factory=list)


class _RawOutput(BaseModel):
    findings: list[_RawFinding]


def _coerce_to_finding(raw: _RawFinding, note_text: str) -> tuple[CodedFinding | None, bool]:
    """
    Try to coerce a RawFinding to a validated CodedFinding.
    Returns (finding_or_None, schema_valid).
    Also applies grounding and MEAT flags.
    """
    icd10 = raw.icd10.strip().upper()
    if not _ICD10_RE.match(icd10):
        return None, False

    flags: list[CodeFlag] = []
    for f in raw.flags:
        try:
            flags.append(CodeFlag(f))
        except ValueError:
            pass

    score = grounding_score(raw.evidence_span, note_text)
    if score < _GROUNDING_THRESHOLD:
        flags.append(CodeFlag.weak_support)

    if not has_meat_signal(raw.evidence_span):
        flags.append(CodeFlag.no_meat_evidence)

    # deduplicate flags
    flags = list(dict.fromkeys(flags))

    try:
        finding = CodedFinding(
            icd10=icd10,
            hcc=raw.hcc,
            confidence=raw.confidence,
            evidence_span=raw.evidence_span or "see note",
            flags=flags,
        )
        return finding, True
    except ValidationError:
        return None, False


def extract(
    note_text: str,
    model: str = "qwen2.5:7b",
) -> tuple[list[CodedFinding], dict]:
    """
    Call Ollama to extract ICD-10 codes from `note_text`.

    Returns:
        findings: validated CodedFinding objects
        meta: {toks_generated, toks_per_s, latency_s, schema_valid, raw_count}
    """
    t0 = time.perf_counter()

    try:
        response = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(note_text)},
            ],
            format=_RawOutput.model_json_schema(),
            options={"temperature": 0.0, "num_predict": 800},
        )
    except Exception as exc:
        raise RuntimeError(f"Ollama call failed: {exc}") from exc

    latency_s = time.perf_counter() - t0

    # Ollama duration metadata (nanoseconds)
    eval_count: int = response.eval_count or 0
    eval_duration_ns: int = response.eval_duration or 0
    toks_per_s = eval_count / (eval_duration_ns / 1e9) if eval_duration_ns else 0.0

    raw_text = response.message.content or "{}"

    # Parse structured output
    try:
        raw_obj = _RawOutput.model_validate_json(raw_text)
        raw_findings = raw_obj.findings
    except (ValidationError, json.JSONDecodeError):
        # Fallback: try to pull a JSON array directly from the text
        try:
            arr = json.loads(raw_text)
            if isinstance(arr, list):
                raw_findings = [_RawFinding.model_validate(item) for item in arr]
            else:
                raw_findings = []
        except Exception:
            raw_findings = []

    findings: list[CodedFinding] = []
    schema_valid_count = 0
    for raw in raw_findings:
        finding, valid = _coerce_to_finding(raw, note_text)
        if valid and finding is not None:
            schema_valid_count += 1
            findings.append(finding)

    schema_valid = len(raw_findings) > 0 and schema_valid_count == len(raw_findings)

    meta = {
        "toks_generated": eval_count,
        "toks_per_s": round(toks_per_s, 1),
        "latency_s": round(latency_s, 3),
        "schema_valid": schema_valid,
        "raw_count": len(raw_findings),
        "valid_count": schema_valid_count,
    }

    return findings, meta
