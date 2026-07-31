"""
Integration smoke test: run extraction over 5 committed fixture notes.

Requires a live Ollama instance. Skipped automatically when Ollama is
unreachable. In CI this runs in the separate `smoke-eval` job only.

Run locally:
    pytest tests/test_smoke_eval.py -m integration -v
"""

import json
from pathlib import Path

import pytest

_FIXTURE = Path(__file__).parent / "fixtures" / "smoke_notes.jsonl"
_TINY_MODEL = "llama3.2:1b"


def _ollama_available() -> bool:
    try:
        import ollama
        ollama.list()
        return True
    except Exception:
        return False


@pytest.fixture(scope="module")
def smoke_records():
    with _FIXTURE.open() as f:
        return [json.loads(line) for line in f if line.strip()]


@pytest.mark.integration
@pytest.mark.skipif(not _ollama_available(), reason="Ollama not reachable")
def test_smoke_eval_runs(smoke_records, tmp_path):
    from noteforge.evals.run_eval import run_eval

    metrics = run_eval(
        model=_TINY_MODEL,
        eval_path=_FIXTURE,
        n=5,
        quiet=True,
        out_dir=tmp_path,
    )

    # Pipeline plumbing: correct number of notes processed
    assert metrics["n_notes"] == len(smoke_records)

    # All metric keys present
    for key in (
        "recall", "precision", "f1",
        "schema_valid_pct", "hallucination_rate", "grounding_accuracy",
        "p50_latency_s", "p99_latency_s", "mean_toks_per_s",
    ):
        assert key in metrics, f"missing metric: {key}"

    # Bounds checks (not quality assertions — tiny model is lenient)
    assert 0.0 <= metrics["recall"] <= 1.0
    assert 0.0 <= metrics["precision"] <= 1.0
    assert 0.0 <= metrics["schema_valid_pct"] <= 1.0
    assert 0.0 <= metrics["hallucination_rate"] <= 1.0
    assert 0.0 <= metrics["grounding_accuracy"] <= 1.0
    assert metrics["p50_latency_s"] >= 0.0
    assert metrics["p99_latency_s"] >= metrics["p50_latency_s"]

    # Result files written to tmp_path
    assert (tmp_path / "results_llama3.2_1b.jsonl").exists()
    assert (tmp_path / "metrics_llama3.2_1b.json").exists()


@pytest.mark.integration
@pytest.mark.skipif(not _ollama_available(), reason="Ollama not reachable")
def test_smoke_extract_single_note():
    """Each extracted finding must have a valid ICD-10 format and non-empty span."""
    import re

    from noteforge.extraction.postprocess import extract

    note = (
        "65-year-old male with hypertension managed with lisinopril. "
        "Blood pressure monitored at 148/92. Assessment: essential hypertension. "
        "Plan: continue therapy."
    )
    findings, meta = extract(note, model=_TINY_MODEL)

    icd10_re = re.compile(r"^[A-Z][0-9]{2}(\.[A-Z0-9]{1,4})?$")
    for f in findings:
        assert icd10_re.match(f.icd10), f"bad ICD-10: {f.icd10}"
        assert len(f.evidence_span) > 0
        assert 0.0 <= f.confidence <= 1.0

    # meta keys present regardless of findings count
    assert "latency_s" in meta
    assert "schema_valid" in meta
