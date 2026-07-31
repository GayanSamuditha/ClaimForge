# NoteForge — Build Plan

Repo layout:
```
noteforge/
├── app/            # FastAPI: main.py, routes.py, ollama_client.py, schemas.py
├── extraction/     # prompts.py, postprocess.py, grounding.py
├── evalgen/        # synthea_loader.py, note_generator.py (FHIR → synthetic note + truth codes)
├── evals/          # run_eval.py, metrics.py, leaderboard.py
├── data/           # synthea sample (gitignore the 1M set; commit ~200-patient slice)
├── tests/
├── docker-compose.yml
├── .github/workflows/ci.yml
└── README.md
```

## M0 — Setup (1 evening)
- [ ] `ollama pull llama3.1:8b qwen2.5:7b` — verify Metal inference works
- [ ] FastAPI skeleton + `/health`; pin deps in `pyproject.toml`
- [ ] Pydantic output schema: `CodedFinding {icd10, hcc?, confidence, evidence_span, flags[]}`

## M1 — Eval data first (1 day) ← do BEFORE extraction
- [ ] Load 200 Synthea patients; pull Condition resources → ground-truth ICD-10/SNOMED
- [ ] Narrativize: prompt LLM to write a realistic progress note from each FHIR bundle
- [ ] Store pairs: `{note_text, truth_codes[]}` → `data/eval_set.jsonl`
- [ ] Spot-check 10 notes manually for realism

## M2 — Extraction service (1–2 days)
- [ ] `POST /extract`: note → Ollama w/ JSON-schema `format` → CodedFinding[]
- [ ] Grounding guard: each evidence_span must be a real substring of the note (fuzzy match ≥0.9); else flag/drop
- [ ] MEAT heuristic: span must contain monitor/evaluate/assess/treat signal → else `no_meat_evidence`
- [ ] Model router param: `?model=llama3.1:8b`

## M3 — Eval harness + leaderboard (1 day)
- [ ] `run_eval.py --model X`: recall/precision on truth codes, schema-valid %, hallucinated-code rate, latency, tok/s
- [ ] 4-model leaderboard → markdown table in README + JSON artifact
- [ ] Optional: Streamlit dashboard

## M4 — Ship polish (half day)
- [ ] docker-compose (ollama + api), pytest (schema, grounding, API), CI smoke eval (5 notes, tiny model)
- [ ] README: leaderboard table, demo GIF, honest limitations section

## Honest-claims guardrails
- ICD-10 mapping from Synthea SNOMED is approximate → say "code extraction on synthetic data," don't claim production coding accuracy
- HCC mapping: use CMS-HCC v28 crosswalk for the subset you cover; state coverage %
- Don't claim "MEAT compliance" — claim "MEAT-inspired evidence heuristic"