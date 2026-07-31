"""
Evaluate one model against eval_set.jsonl.

Usage:
    python -m noteforge.evals.run_eval --model qwen2.5:7b
    python -m noteforge.evals.run_eval --model llama3.2:3b --n 50
    python -m noteforge.evals.run_eval --model qwen2.5:7b --n 200 --quiet
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from noteforge.evals.metrics import aggregate, recall_precision
from noteforge.extraction.postprocess import extract

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_EVAL = _REPO_ROOT / "noteforge" / "data" / "eval_set.jsonl"
_OUT_DIR = _REPO_ROOT / "noteforge" / "data"


def _safe_model_name(model: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]", "_", model)


def _load_eval_set(path: Path, n: int) -> list[dict]:
    records = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records[:n]


def _print_metrics(model: str, metrics: dict) -> None:
    print(f"\n{'─' * 60}")
    print(f"  Model : {model}")
    print(f"  Notes : {metrics['n_notes']}")
    print(f"{'─' * 60}")
    print(f"  Recall             {metrics['recall']:.1%}")
    print(f"  Precision          {metrics['precision']:.1%}")
    print(f"  F1                 {metrics['f1']:.1%}")
    print(f"  Schema valid       {metrics['schema_valid_pct']:.1%}")
    print(f"  Hallucination rate {metrics['hallucination_rate']:.1%}")
    print(f"  Grounding accuracy {metrics['grounding_accuracy']:.1%}")
    print(f"  p50 latency        {metrics['p50_latency_s']:.2f}s")
    print(f"  p99 latency        {metrics['p99_latency_s']:.2f}s")
    print(f"  tok/s              {metrics['mean_toks_per_s']:.0f}")
    print(f"{'─' * 60}\n")


def run_eval(
    model: str,
    eval_path: Path = _DEFAULT_EVAL,
    n: int = 200,
    quiet: bool = False,
    out_dir: Path = _OUT_DIR,
) -> dict:
    """
    Run extraction over up to `n` notes and return aggregate metrics dict.
    Saves per-note results to data/results_{model}.jsonl
    and aggregate metrics to data/metrics_{model}.json.
    """
    records = _load_eval_set(eval_path, n)
    if not records:
        print(f"ERROR: no records found at {eval_path}", file=sys.stderr)
        sys.exit(1)

    if not quiet:
        print(f"Running eval: model={model}, notes={len(records)}")

    per_note: list[dict] = []

    for i, rec in enumerate(records):
        note_text = rec["note_text"]
        truth_codes = [tc["icd10"] for tc in rec["truth_codes"] if tc.get("icd10")]

        if not quiet:
            print(
                f"  [{i + 1}/{len(records)}] extracting… ",
                end="",
                flush=True,
            )

        try:
            findings, meta = extract(note_text, model=model)
        except RuntimeError as exc:
            print(f"SKIP ({exc})", flush=True)
            continue

        pred_codes = [f.icd10 for f in findings]
        recall, precision = recall_precision(pred_codes, truth_codes)

        result = {
            "patient_id": rec.get("patient_id", ""),
            "note_text": note_text,
            "findings": [f.model_dump() for f in findings],
            "truth_codes": truth_codes,
            "pred_codes": pred_codes,
            "recall": recall,
            "precision": precision,
            "schema_valid": meta["schema_valid"],
            "latency_s": meta["latency_s"],
            "toks_per_s": meta["toks_per_s"],
            # keep originals for grounding re-computation in aggregate()
            "_findings_obj": findings,
        }
        per_note.append(result)

        if not quiet:
            print(
                f"recall={recall:.0%} prec={precision:.0%} "
                f"codes={len(pred_codes)} latency={meta['latency_s']:.1f}s",
                flush=True,
            )

    # aggregate() needs the actual finding objects for grounding
    results_for_agg = [
        {**r, "findings": r["_findings_obj"]} for r in per_note
    ]
    metrics = aggregate(results_for_agg)
    metrics["model"] = model

    # Persist results
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = _safe_model_name(model)

    results_path = out_dir / f"results_{safe}.jsonl"
    with results_path.open("w") as f:
        for r in per_note:
            row = {k: v for k, v in r.items() if not k.startswith("_")}
            f.write(json.dumps(row) + "\n")

    metrics_path = out_dir / f"metrics_{safe}.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))

    if not quiet:
        _print_metrics(model, metrics)
        print(f"Saved → {results_path.name}, {metrics_path.name}")

    return metrics


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="NoteForge eval harness")
    p.add_argument("--model", required=True, help="Ollama model tag, e.g. qwen2.5:7b")
    p.add_argument("--n", type=int, default=200, help="Max notes to evaluate")
    p.add_argument("--eval-set", default=str(_DEFAULT_EVAL), help="Path to eval_set.jsonl")
    p.add_argument("--out-dir", default=str(_OUT_DIR), help="Directory for result files")
    p.add_argument("--quiet", action="store_true", help="Suppress per-note progress")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_eval(
        model=args.model,
        eval_path=Path(args.eval_set),
        n=args.n,
        quiet=args.quiet,
        out_dir=Path(args.out_dir),
    )
