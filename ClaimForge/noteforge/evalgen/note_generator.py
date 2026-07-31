"""
Generate realistic clinical progress notes from Synthea patient summaries via Ollama,
then write {note_text, truth_codes[]} pairs to data/eval_set.jsonl.

Run:
    python -m noteforge.evalgen.note_generator
    python -m noteforge.evalgen.note_generator --n 200 --model qwen2.5:7b
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import ollama

from noteforge.evalgen.synthea_loader import (
    extract_conditions,
    extract_patient_summary,
    iter_bundles,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SYNTHEA_DIR = _REPO_ROOT / "synthea_1m_fhir_1_8"
_OUTPUT_PATH = _REPO_ROOT / "noteforge" / "data" / "eval_set.jsonl"

_SYSTEM_PROMPT = """\
You are a clinical documentation specialist. Write realistic inpatient or \
outpatient progress notes. Use proper medical terminology, natural clinical \
phrasing, and SOAP structure (Subjective, Objective, Assessment, Plan). \
Do not include patient names or MRN numbers. Output only the note text.\
"""


def _build_user_prompt(summary: dict) -> str:
    p = summary["patient"]
    gender_word = {"male": "male", "female": "female"}.get(p["gender"], "patient")
    age = p["age"]

    active = [c for c in summary["conditions"] if c["status"] == "active"]
    other = [c for c in summary["conditions"] if c["status"] != "active"]

    def fmt_conditions(conds: list[dict]) -> str:
        return "\n".join(f"  - {c['display']}" for c in conds) or "  None"

    meds = (
        "\n".join(f"  - {m}" for m in summary["medications"])
        if summary["medications"]
        else "  None documented"
    )
    procs = (
        "\n".join(f"  - {p}" for p in summary["procedures"])
        if summary["procedures"]
        else "  None documented"
    )

    return f"""\
Write a detailed clinical progress note for the following patient. \
Include relevant history, physical exam findings (make clinically plausible \
details), assessment for each active condition, and a clear plan. \
The note should be 250-400 words and read as if written by an attending physician.

PATIENT:
  Age: {age} years old
  Sex: {gender_word}

ACTIVE CONDITIONS (must appear in Assessment):
{fmt_conditions(active)}

HISTORICAL / RESOLVED CONDITIONS (mention in history if clinically relevant):
{fmt_conditions(other)}

CURRENT MEDICATIONS:
{meds}

RECENT PROCEDURES:
{procs}
"""


def generate_note(summary: dict, model: str = "qwen2.5:7b") -> str:
    """Call Ollama to produce a progress note for one patient summary."""
    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(summary)},
        ],
        options={"temperature": 0.7, "num_predict": 600},
    )
    return response.message.content.strip()


def build_eval_set(
    synthea_dir: str | Path = _SYNTHEA_DIR,
    output_path: str | Path = _OUTPUT_PATH,
    n_patients: int = 200,
    model: str = "qwen2.5:7b",
) -> list[dict]:
    """
    Main pipeline: stream Synthea bundles → generate notes → write JSONL.
    Returns all written records (useful for spot-checking).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []

    with output_path.open("w") as fout:
        for i, bundle in enumerate(iter_bundles(synthea_dir, max_patients=n_patients)):
            summary = extract_patient_summary(bundle)
            truth_codes = extract_conditions(bundle)

            if not truth_codes:
                continue

            print(
                f"[{i + 1}/{n_patients}] patient {summary['patient'].get('id', '?')[:8]}… "
                f"({len(truth_codes)} conditions) generating note…",
                flush=True,
            )

            try:
                note_text = generate_note(summary, model=model)
            except Exception as exc:
                print(f"  WARNING: Ollama error — {exc}", file=sys.stderr)
                continue

            record = {
                "patient_id": summary["patient"].get("id", ""),
                "note_text": note_text,
                "truth_codes": truth_codes,
            }
            fout.write(json.dumps(record) + "\n")
            records.append(record)

    print(f"\nWrote {len(records)} records to {output_path}")
    return records


def print_samples(records: list[dict], n: int = 2) -> None:
    samples = random.sample(records, min(n, len(records)))
    for idx, rec in enumerate(samples, 1):
        print(f"\n{'=' * 70}")
        print(f"SAMPLE {idx}  |  patient {rec['patient_id'][:8]}")
        print(f"{'=' * 70}")
        print("\nTRUTH CODES:")
        for tc in rec["truth_codes"]:
            icd = tc["icd10"] or "no mapping"
            print(f"  [{tc['status']:8s}] SNOMED {tc['snomed']:15s} ICD10 {icd:12s} {tc['display']}")
        print("\nGENERATED NOTE:")
        print(rec["note_text"])


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build NoteForge M1 eval set")
    p.add_argument("--n", type=int, default=200, help="Number of patients (default 200)")
    p.add_argument("--model", default="qwen2.5:7b", help="Ollama model tag")
    p.add_argument(
        "--synthea-dir",
        default=str(_SYNTHEA_DIR),
        help="Path to synthea tarball directory",
    )
    p.add_argument("--output", default=str(_OUTPUT_PATH), help="Output JSONL path")
    p.add_argument(
        "--samples", type=int, default=2, help="Sample pairs to print when done"
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    records = build_eval_set(
        synthea_dir=args.synthea_dir,
        output_path=args.output,
        n_patients=args.n,
        model=args.model,
    )
    if args.samples > 0 and records:
        print_samples(records, n=args.samples)
