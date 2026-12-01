# Agent Benchmarks vs Deployment Evidence — Reproducible Study

End-to-end rebuild: an open multi-agent LLM system evaluated on public
benchmark subsets, under a production-stress arm, with a replay arm.
All numbers in the paper come from JSONL traces in `traces/`.

## Layout
- `masys/` — the multi-agent system (planner → executor → critic)
- `bench/` — benchmark adapters (tau-bench retail + airline, rule-based user)
- `stress/` — production-stress fault injection + replay protocol
- `exps/` — experiment configs and runner
- `analysis/` — scoring → paper tables
- `traces/` — raw run logs (the evidence; exactly the N=10 paper traces)
- `paper/` — manuscript (`main.tex`, archival source), reading PDF, tables
- `records.jsonl`, `tables.json`, `run_meta.json` — scored records + run provenance
- `MEMORY.md` — compressed project history (how this was built, what's frozen)

## Regimes
1. **benchmark** — official tasks, clean tools, generous step budgets.
2. **stress** (production-like proxy, honestly labeled) — same task families
   with flaky tools, latency/cost budgets, and user drift.
3. **replay** — logged stress tasks replayed in a sandbox; fidelity measured.

## Model
Local CPU inference (sandbox blocks GPU/Metal and loopback, so no mlx/ollama):
`Qwen/Qwen3-8B-GGUF` (`qwen3-8b-q4_k_m`) via llama-cpp-python, `n_gpu_layers=0`.
Deterministic-ish decoding (temp 0.2). All runs logged with tokens/latency.

## Reproduce (N=10)

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
# download Qwen3-8B Q4_K_M GGUF into your HF hub cache
# (or set MASYS_MODEL_GLOB to its path)
.venv/bin/python exps/run_suite.py   # ~1-3 h on CPU, resumable via records.jsonl
.venv/bin/python analysis/score.py records.jsonl   # prints summary, writes tables.json
```

`records.jsonl` + `traces/` committed here are the paper's exact inputs, so
`analysis/score.py` alone regenerates every number without re-running the model.
`paper/make_pdf.py` regenerates the reading PDF (`paper/paper.pdf`).

## Paper

`paper/main.tex` is the archival manuscript source (Overleaf/TeX Live ready);
`paper/paper.pdf` is the reading PDF. If you use this work, please cite the paper.

## License

MIT — see [LICENSE](LICENSE).
