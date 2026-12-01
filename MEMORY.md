# Project Memory — AgentBench Deployment Evidence

Compressed record of the paper + study as of 2026-11-30. Read this to resume work.

## What this is

Paper: **"From Agent Benchmarks to Deployment Evidence: A Reproducible
Small-Scale Study with an Open Multi-Agent System"** (Daniel Sam Pete Thiyagu),
backed by an end-to-end N=10 empirical study. Origin: a 4-page evidence-empty
draft (`Downloads/main (1).pdf`) → rewritten → full system + benchmarks built
from scratch → scored → published open-source → reformatted for submission.

## The study (N=10, frozen)

- **System** (`masys/`): planner → executor (ReAct) → critic, strict handoffs,
  full JSONL traces. Shared model: Qwen3-8B Q4_K_M GGUF, llama-cpp-python
  0.3.38, CPU-only (8 threads, n_ctx 8192, temp 0.2).
- **Benchmarks** (`bench/`): tau-bench 0.1.0 retail (test ids 0–3) + airline
  (test ids 0–1), official env/tools/reward, 12-turn budget. Rule-based
  template user (NOT GPT-4o user) → absolute scores not comparable to
  published tau-bench; only within-study gaps claimed.
- **Stress** (`stress/`, production proxy): retail ids 0–1, fresh episodes,
  p=0.15 transient 503s, +800 ms/tool call, 9-turn budget, seeded
  `20261130 + crc32(suite:task) % 100000`.
- **Replay**: both stress tasks, verbatim scripted user, same fault seeds.
- **Taxonomy** (failures only, first match wins): cascading_retries (same
  tool+args ≥2) → tool_misuse (≥2 errors incl. trace scan) → coordination
  breakdown (FIX verdict / transfer tool) → context_loss (truncation ≥1) →
  other. Success ⇒ `none`.

## Headline results (`tables.json`, from `records.jsonl` + `traces/`)

| Regime | Success | Turns | Tokens | Sec |
|---|---|---|---|---|
| Benchmark (n=6) | 16.7% (1/6) | 12.0 | 1093 | 1200.4 |
| Stress (n=2) | 0% (0/2) | 9.0 | 733 | 598.5 |
| Replay (n=2) | 0% (0/2) | 6.5 | 645 | 334.4 |

Gap 16.7 pp (25.0 pp within retail). All 7 bench+stress failures =
cascading_retries; both replays = coordination_breakdown (fewer repeats,
one ends early when scripted utterances run out). Fidelity: 2/2 reward
agreement, 0/2 label agreement — outcome fidelity ≠ mechanism fidelity.
Critic verdict FIX on 10/10 (uncalibrated reviewer). Inference $0 (local).

## History that matters

- A 52-task full run was trimmed mid-flight to the designed 10
  (6 bench + 2 stress + 2 replay). The 7 spare retail traces in the working
  dir's `traces_extra/` lost their records in the trim and are **unscored —
  never merge them** (token counts unrecoverable). Stray `benchmark_retail_11`
  and pilot/validate traces are also excluded from this repo.
- Replays ran last (236 s, 433 s); scoring is aggregation only
  (`analysis/score.py`), no LLM calls.

## Artifacts

- `paper/main.tex` — archival manuscript (article class, 8 pp).
- `paper/main-aaai.tex` + `paper/paper-aaai.pdf` — **submission build**,
  AAAI-27 format, **6 pages** (Full 6–8 ✓), verified: clean pdflatex+bibtex,
  0 undefined refs, 0 overfull, all numbers cross-checked.
- `paper/make_pdf.py` — pip-only PDF fallback (fpdf2); superseded by real
  LaTeX builds.
- License MIT. Model weights NOT in repo (HF hub cache).

## Submission status

- Venue: AAAI-27 Bridge **Bench2Evidence**
  (https://bench-to-evidence.github.io/), Montréal Feb 16–17 2027.
  Non-archival; published work welcome.
- **Deadline Dec 1 2026 (AoE)** → submit `paper-aaai.pdf` as Full paper on
  OpenReview. Author has an OpenReview profile. Independent (unaffiliated)
  submission; author block is email-only.
- Kit rule for later: camera-ready source must be a single `.tex`
  (bibliography inlined) — not needed for today's PDF submission.

## Toolchain notes

- Real LaTeX: TinyTeX at `~/Library/TinyTeX` (user install, in PATH via
  full path only). Tectonic (`/tmp/tectonic`) CANNOT build the AAAI kit
  (XeTeX lacks `\pdfinfo`).
- Study venv (working dir only): `.venv` has tau_bench 0.1.0,
  llama-cpp-python 0.3.38 (rebuilt `GGML_METAL=OFF`), fpdf2, pypdf.
- Reproduce: `python exps/run_suite.py` then
  `python analysis/score.py records.jsonl`. Scoring alone regenerates every
  number from committed records+traces.

## Repos / remotes

- Working dirs (local only): `~/agentbench-study`, `~/paper-work`.
- This repo → https://github.com/danielsamfdo/agentbench-deployment-evidence
