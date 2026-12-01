"""Full study runner: benchmark -> stress -> replay. Resumable via records.jsonl."""
import glob
import json
import os
import sys
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.tau_local import install_user_shim, run_tau_task
from exps.config import StudyConfig
from masys import LocalLLM, Trace
from stress import FlakyEnv, ScriptedUser, extract_user_utterances

ONLY = set()
for _a in sys.argv[1:]:
    if _a.startswith("--only="):
        ONLY.update(_a.split("=", 1)[1].split(","))
ONLY = ONLY or None  # e.g. --only=benchmark,retail


def done_set(path: str) -> set:
    done = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
                done.add((r["regime"], r["suite"], r["task_id"]))
            except Exception:  # noqa: BLE001
                continue
    return done


def slim(result: dict) -> dict:
    keep = ["reward", "done", "verdict", "user_turns", "format_errors",
            "tool_errors", "repeated_actions", "history_truncations",
            "gen_tokens", "llm_calls", "wall_seconds", "faults", "critic_note"]
    rec = {k: result.get(k) for k in keep}
    rec["steps_count"] = len(result.get("steps", []))
    return rec


def main():
    cfg = StudyConfig()
    os.makedirs(cfg.trace_dir, exist_ok=True)
    model = glob.glob(cfg.model_glob)[0]
    json.dump({"model": model, "suites": cfg.suites, "bench_turns": cfg.bench_turns,
               "stress_turns": cfg.stress_turns, "p_fail": cfg.p_fail,
               "latency_ms": cfg.latency_ms, "seed_base": cfg.seed_base,
               "started": time.strftime("%Y-%m-%dT%H:%M:%S")},
              open("run_meta.json", "w"), indent=1)
    already = done_set(cfg.records_path)
    print(f"resume: {len(already)} records already done", flush=True)
    llm = LocalLLM(model, n_ctx=cfg.n_ctx, n_threads=cfg.n_threads)
    rec_f = open(cfg.records_path, "a", encoding="utf-8")

    def run_one(regime, suite, tid, **kw):
        if ONLY and regime not in ONLY and suite not in ONLY:
            return
        if (regime, suite, tid) in already:
            print(f"skip {regime}/{suite}/{tid} (done)", flush=True)
            return
        tpath = f"{cfg.trace_dir}/{regime}_{suite}_{tid}.jsonl"
        if os.path.exists(tpath):
            os.remove(tpath)
        tr = Trace(tpath, run="main", regime=regime, task=f"tau-{suite}-{tid}")
        install_user_shim(llm, trace=tr)
        t0 = time.time()
        try:
            res = run_tau_task(suite, cfg.suites[suite]["split"], tid, llm, tr, **kw)
        except Exception as e:  # noqa: BLE001
            tr.event(type="task_crash", error=f"{type(e).__name__}: {e}"[:500])
            res = {"reward": 0.0, "done": False, "verdict": "CRASH", "steps": []}
        rec = {"regime": regime, "suite": suite, "task_id": tid,
               "trace": tpath, **slim(res)}
        rec_f.write(json.dumps(rec) + "\n")
        rec_f.flush()
        tr.close()
        print(f"done {regime}/{suite}/{tid} reward={rec['reward']} "
              f"task_time={time.time()-t0:.0f}s llm={llm.stats()}", flush=True)

    for suite, spec in cfg.suites.items():
        for tid in spec["bench_ids"]:
            run_one("benchmark", suite, tid, max_turns=cfg.bench_turns)
    def seed_for(suite: str, tid: int) -> int:
        # Deterministic across processes (unlike hash()): replay reuses stress seeds.
        return cfg.seed_base + zlib.crc32(f"{suite}:{tid}".encode()) % 100000

    for suite, spec in cfg.suites.items():
        for tid in spec["stress_ids"]:
            seed = seed_for(suite, tid)
            run_one("stress", suite, tid, max_turns=cfg.stress_turns,
                    env_wrap=lambda e, s=seed: FlakyEnv(
                        e, p_fail=cfg.p_fail, latency_ms=cfg.latency_ms, seed=s))
    for suite, spec in cfg.suites.items():
        for tid in spec["stress_ids"]:
            seed = seed_for(suite, tid)
            stress_trace = f"{cfg.trace_dir}/stress_{suite}_{tid}.jsonl"
            utts = extract_user_utterances(stress_trace) if os.path.exists(stress_trace) else []
            run_one("replay", suite, tid, max_turns=cfg.stress_turns,
                    user_override=ScriptedUser(utts),
                    env_wrap=lambda e, s=seed: FlakyEnv(
                        e, p_fail=cfg.p_fail, latency_ms=cfg.latency_ms, seed=s))
    print("ALL DONE", json.dumps(llm.stats()), flush=True)


if __name__ == "__main__":
    main()
