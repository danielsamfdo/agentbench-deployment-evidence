"""Pilot: 3 tau-retail tasks to measure signal + speed before sizing the full run."""
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.tau_local import install_user_shim, run_tau_task
from masys import LocalLLM, Trace

MODEL = glob.glob(os.environ.get(
    "MASYS_MODEL_GLOB",
    os.path.expanduser("~/.cache/huggingface/hub/"
                       "models--Qwen--Qwen3-8B-GGUF/snapshots/*/*.gguf")))[0]

llm = LocalLLM(MODEL, n_ctx=8192, n_threads=8)
for tid in [0, 1, 2]:
    tr = Trace(f"traces/pilot_tau_{tid}.jsonl", run="pilot", regime="benchmark",
               task=f"tau-retail-test-{tid}")
    install_user_shim(llm, trace=tr)
    t0 = time.time()
    rec = run_tau_task("retail", "test", tid, llm, tr, max_turns=8)
    rec["task_time"] = round(time.time() - t0, 1)
    print(json.dumps({k: rec.get(k) for k in
                      ["task_id", "reward", "done", "verdict", "user_turns",
                       "format_errors", "tool_errors", "repeated_actions",
                       "gen_tokens", "llm_calls", "task_time"]}), flush=True)
    tr.close()
print("LLM", json.dumps(llm.stats()), flush=True)
