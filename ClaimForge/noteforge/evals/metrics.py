"""
Pure metric computation — no I/O, no Ollama calls.

Matching strategy: ICD-10 codes are compared at the 3-character category level
(e.g., E11.9 and E11.40 both map to "E11"). This tolerates the approximate
SNOMED→ICD-10 crosswalk used to generate ground truth.
"""

from __future__ import annotations

import statistics
from typing import Any

from noteforge.extraction.grounding import grounding_score

_GROUNDING_THRESHOLD = 0.9


def normalize(code: str) -> str:
    return code.upper().strip()


def category3(code: str) -> str:
    """ICD-10 3-character category: E11.9 → E11, I10 → I10."""
    return normalize(code)[:3]


def recall_precision(
    pred_codes: list[str], truth_codes: list[str]
) -> tuple[float, float]:
    """Category-level recall and precision. Returns (0,0) when both sets are empty."""
    pred_cats = {category3(c) for c in pred_codes}
    truth_cats = {category3(c) for c in truth_codes}

    if not truth_cats and not pred_cats:
        return 1.0, 1.0
    if not truth_cats:
        return 1.0, 0.0
    if not pred_cats:
        return 0.0, 1.0

    tp = len(pred_cats & truth_cats)
    recall = tp / len(truth_cats)
    precision = tp / len(pred_cats)
    return recall, precision


def per_note_grounding(findings: list[Any], note_text: str) -> list[float]:
    """Grounding score for each finding's evidence_span."""
    return [grounding_score(f.evidence_span, note_text) for f in findings]


def hallucination_rate(findings: list[Any], note_text: str) -> float:
    """Fraction of findings whose evidence_span is clearly absent from note (score < 0.5)."""
    if not findings:
        return 0.0
    scores = per_note_grounding(findings, note_text)
    hallucinated = sum(1 for s in scores if s < 0.5)
    return hallucinated / len(findings)


def grounding_accuracy(findings: list[Any], note_text: str) -> float:
    """Mean grounding score across all findings."""
    scores = per_note_grounding(findings, note_text)
    return statistics.mean(scores) if scores else 1.0


def aggregate(results: list[dict]) -> dict:
    """
    Aggregate per-note result dicts into summary metrics.

    Each result dict expected keys:
        recall, precision, schema_valid (bool),
        findings (list[CodedFinding]), note_text (str),
        latency_s (float), toks_per_s (float)
    """
    if not results:
        return {}

    recalls = [r["recall"] for r in results]
    precisions = [r["precision"] for r in results]
    schema_valids = [r["schema_valid"] for r in results]
    latencies = sorted(r["latency_s"] for r in results)
    toks_rates = [r["toks_per_s"] for r in results if r["toks_per_s"] > 0]

    halluc_rates = [
        hallucination_rate(r["findings"], r["note_text"]) for r in results
    ]
    grounding_accs = [
        grounding_accuracy(r["findings"], r["note_text"]) for r in results
    ]

    def pct(vals: list[float], p: int) -> float:
        if not vals:
            return 0.0
        idx = max(0, int(len(vals) * p / 100) - 1)
        return round(sorted(vals)[idx], 3)

    n = len(results)
    return {
        "n_notes": n,
        "recall": round(statistics.mean(recalls), 3),
        "precision": round(statistics.mean(precisions), 3),
        "f1": round(
            2
            * statistics.mean(recalls)
            * statistics.mean(precisions)
            / (statistics.mean(recalls) + statistics.mean(precisions) + 1e-9),
            3,
        ),
        "schema_valid_pct": round(sum(schema_valids) / n, 3),
        "hallucination_rate": round(statistics.mean(halluc_rates), 3),
        "grounding_accuracy": round(statistics.mean(grounding_accs), 3),
        "p50_latency_s": pct(latencies, 50),
        "p99_latency_s": pct(latencies, 99),
        "mean_toks_per_s": round(statistics.mean(toks_rates), 1) if toks_rates else 0.0,
    }
