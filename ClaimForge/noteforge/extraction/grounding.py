"""
Grounding guard: every evidence_span must be traceable to the source note.
MEAT heuristic: span must contain a monitor/evaluate/assess/treat signal.
"""

from __future__ import annotations

from difflib import SequenceMatcher

_MEAT_TOKENS = {
    # Monitor
    "monitor", "monitoring", "monitored",
    # Evaluate
    "evaluate", "evaluated", "evaluation",
    # Assess / Addressed
    "assess", "assessed", "assessment", "addressed",
    # Treat / Therapy
    "treat", "treated", "treatment", "therapy", "therapeutic",
    # Clinical synonyms that satisfy MEAT intent
    "managed", "management", "prescribed", "started", "continued",
    "follow", "follow-up", "scheduled", "referred", "ordered",
    "adjusted", "titrated", "initiated", "discontinued",
}


def grounding_score(span: str, note: str) -> float:
    """
    Return the best fuzzy-substring similarity of `span` against `note`.
    Exact substring → 1.0. Uses a sliding window of len(span) chars.
    """
    span = span.strip()
    if not span:
        return 0.0
    if span in note:
        return 1.0

    span_len = len(span)
    note_len = len(note)
    if span_len > note_len:
        return SequenceMatcher(None, span, note).ratio()

    best = 0.0
    step = max(1, span_len // 4)
    for start in range(0, note_len - span_len + 1, step):
        window = note[start : start + span_len]
        score = SequenceMatcher(None, span, window).ratio()
        if score > best:
            best = score
        if best >= 1.0:
            break
    return best


def has_meat_signal(span: str) -> bool:
    """Return True if the span contains at least one MEAT keyword."""
    tokens = span.lower().split()
    return any(t.rstrip(".,;:") in _MEAT_TOKENS for t in tokens)
