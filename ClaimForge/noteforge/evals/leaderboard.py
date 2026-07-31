"""
Run all configured models through the eval harness and produce a leaderboard.

Usage:
    python -m noteforge.evals.leaderboard
    python -m noteforge.evals.leaderboard --models qwen2.5:7b,llama3.2:3b,gemma3:4b
    python -m noteforge.evals.leaderboard --n 50 --no-run   # use cached metrics only

Writes:
    noteforge/data/leaderboard.json     — machine-readable
    README.md                           — markdown table injected between sentinels
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DATA_DIR = _REPO_ROOT / "noteforge" / "data"
_README = _REPO_ROOT / "README.md"

_SENTINEL_START = "<!-- LEADERBOARD:START -->"
_SENTINEL_END = "<!-- LEADERBOARD:END -->"

_DEFAULT_MODELS = ["qwen2.5:7b", "llama3.2:3b", "gemma3:4b"]


def _safe(model: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]", "_", model)


def _load_cached_metrics(model: str) -> dict | None:
    path = _DATA_DIR / f"metrics_{_safe(model)}.json"
    if path.exists():
        return json.loads(path.read_text())
    return None


def _run_model(model: str, n: int, eval_path: Path) -> dict:
    from noteforge.evals.run_eval import run_eval
    return run_eval(model=model, eval_path=eval_path, n=n, out_dir=_DATA_DIR)


def _build_markdown(rows: list[dict]) -> str:
    header = (
        "| Model | Recall | Precision | F1 | Schema Valid | Halluc Rate "
        "| Grounding | p50 lat | p99 lat | tok/s |\n"
        "|---|---|---|---|---|---|---|---|---|---|\n"
    )
    lines = []
    for m in sorted(rows, key=lambda x: x.get("f1", 0), reverse=True):
        lines.append(
            f"| {m['model']} "
            f"| {m['recall']:.1%} "
            f"| {m['precision']:.1%} "
            f"| {m['f1']:.1%} "
            f"| {m['schema_valid_pct']:.1%} "
            f"| {m['hallucination_rate']:.1%} "
            f"| {m['grounding_accuracy']:.1%} "
            f"| {m['p50_latency_s']:.2f}s "
            f"| {m['p99_latency_s']:.2f}s "
            f"| {m['mean_toks_per_s']:.0f} |"
        )
    note = (
        "\n> Evaluated on synthetic Synthea notes. "
        "Recall/precision at ICD-10 3-character category level. "
        "Grounding: mean fuzzy-substring score of evidence spans. "
        "Codes extracted on synthetic data only — not clinical-grade accuracy."
    )
    return header + "\n".join(lines) + note


def _update_readme(md_table: str) -> None:
    readme = _README.read_text()
    block = f"{_SENTINEL_START}\n{md_table}\n{_SENTINEL_END}"

    if _SENTINEL_START in readme:
        readme = re.sub(
            rf"{re.escape(_SENTINEL_START)}.*?{re.escape(_SENTINEL_END)}",
            block,
            readme,
            flags=re.DOTALL,
        )
    else:
        readme = readme.rstrip() + f"\n\n## Model Leaderboard\n\n{block}\n"

    _README.write_text(readme)
    print(f"README updated → {_README}")


def build_leaderboard(
    models: list[str],
    n: int,
    eval_path: Path,
    no_run: bool = False,
) -> list[dict]:
    all_metrics: list[dict] = []

    for model in models:
        cached = _load_cached_metrics(model)
        if cached and no_run:
            print(f"  {model}: loaded cached metrics (n={cached.get('n_notes')})")
            all_metrics.append(cached)
            continue

        if cached and not no_run:
            print(f"  {model}: re-running eval (--no-run to skip)")

        print(f"\n{'=' * 60}")
        print(f"  Evaluating: {model}")
        print(f"{'=' * 60}")
        try:
            metrics = _run_model(model, n=n, eval_path=eval_path)
            all_metrics.append(metrics)
        except Exception as exc:
            print(f"  ERROR running {model}: {exc}", file=sys.stderr)

    if not all_metrics:
        print("No metrics collected — nothing to write.", file=sys.stderr)
        return []

    # Save leaderboard JSON
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    lb_path = _DATA_DIR / "leaderboard.json"
    lb_path.write_text(json.dumps(all_metrics, indent=2))
    print(f"\nLeaderboard JSON → {lb_path}")

    md = _build_markdown(all_metrics)
    _update_readme(md)

    return all_metrics


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="NoteForge model leaderboard")
    p.add_argument(
        "--models",
        default=",".join(_DEFAULT_MODELS),
        help=f"Comma-separated model tags (default: {','.join(_DEFAULT_MODELS)})",
    )
    p.add_argument("--n", type=int, default=200, help="Notes per model")
    p.add_argument(
        "--eval-set",
        default=str(_DATA_DIR / "eval_set.jsonl"),
        help="Path to eval_set.jsonl",
    )
    p.add_argument(
        "--no-run",
        action="store_true",
        help="Only load cached metrics; skip running eval",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    build_leaderboard(
        models=models,
        n=args.n,
        eval_path=Path(args.eval_set),
        no_run=args.no_run,
    )
