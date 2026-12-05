"""PAKDD 2027 expansion runner (E1-E7 + smoke).

Same system, model, prompts, and seeds as the frozen N=10 study; only the
experiment grid (task ids, turns, fault rates, ablations) varies. Each
experiment writes its own traces_<exp>/ + records_<exp>.jsonl +
run_meta_<exp>.json so the N=10 paper evidence is never touched.

Usage:
    ~/agentbench-study/.venv/bin/python exps/pakdd.py --exp e1
    ~/agentbench-study/.venv/bin/python exps/pakdd.py --exp smoke
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.tau_local import install_user_shim, run_tau_task
from masys import LocalLLM, Trace
from stress import FlakyEnv, ScriptedUser, extract_user_utterances

MODEL_GLOB = os.environ.get(
    "MASYS_MODEL_GLOB",
    os.path.expanduser("~/.cache/huggingface/hub/"
                       "models--Qwen--Qwen3-8B-GGUF/snapshots/*/*.gguf"),
)
N_CTX = 8192
N_THREADS = 8
SEED_BASE = 20261130  # unchanged from the N=10 study
P_FAIL = 0.15
LATENCY_MS = 800

# E2 paired subset, reused by E3-E7.
E2_RETAIL = list(range(0, 10))
E2_AIRLINE = list(range(0, 5))

EXPS = {
    "smoke": {"desc": "1 retail TRAIN task, 3 turns (test split untouched)"},
    "e1": {"desc": "benchmark: retail test 0-19 + airline test 0-9, 12 turns (N=30)"},
    "e2": {"desc": "stress paired: retail 0-9 + airline 0-4, 9 turns, p=0.15 (N=15)"},
    "e3": {"desc": "replay all E2 tasks, k=3 runs each (N=45)"},
    "e4": {"desc": "stress protocol at 12 turns on E2 tasks (N=15)"},
    "e5": {"desc": "fault-rate sweep p in {0.05,0.15,0.30} on E2 tasks (N=45)"},
    "e6": {"desc": "no-critic: benchmark + stress on E2 tasks (N=30)"},
    "e7": {"desc": "LLM user: benchmark on E2 tasks with React LLM user (N=15)"},
}


def seed_for(suite: str, tid: int) -> int:
    # Identical formula to exps/run_suite.py (deterministic across processes).
    return SEED_BASE + zlib.crc32(f"{suite}:{tid}".encode()) % 100000


def stress_trace(trace_dir: str, suite: str, tid: int, p: float) -> str:
    # Must match the writer's tag logic below: stress_<suite>_<tid>_p<p>.
    return f"{trace_dir}/stress_{suite}_{tid}_p{p}.jsonl"


def slim(result: dict) -> dict:
    keep = ["reward", "done", "verdict", "user_turns", "format_errors",
            "tool_errors", "repeated_actions", "history_truncations",
            "gen_tokens", "llm_calls", "wall_seconds", "faults", "critic_note"]
    rec = {k: result.get(k) for k in keep}
    rec["steps_count"] = len(result.get("steps", []))
    return rec


def done_set(path: str) -> set:
    done = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
                # Records store p_fail=None for non-fault tasks; the plan side
                # uses -1.0. Normalize or resume never matches (bug: E1 retry
                # re-ran done tasks until this fix).
                p = r.get("p_fail", -1.0)
                if p is None:
                    p = -1.0
                done.add((r["regime"], r["suite"], r["task_id"],
                          r.get("rep", 0) or 0, p))
            except Exception:  # noqa: BLE001
                continue
    return done


def plan(exp: str) -> list[dict]:
    """Task list for an experiment. Each item: regime/suite/tid/turns/user/kwargs."""
    if exp == "smoke":
        return [{"regime": "benchmark", "suite": "retail", "split": "train",
                 "tid": 0, "turns": 3, "user": "template", "kw": {}}]
    if exp == "e1":
        out = [{"regime": "benchmark", "suite": "retail", "split": "test",
                "tid": i, "turns": 12, "user": "template", "kw": {}}
               for i in range(0, 20)]
        out += [{"regime": "benchmark", "suite": "airline", "split": "test",
                 "tid": i, "turns": 12, "user": "template", "kw": {}}
                for i in range(0, 10)]
        return out
    if exp == "e2":
        return ([{"regime": "stress", "suite": "retail", "split": "test",
                  "tid": i, "turns": 9, "user": "template",
                  "kw": {"p": P_FAIL}} for i in E2_RETAIL]
                + [{"regime": "stress", "suite": "airline", "split": "test",
                    "tid": i, "turns": 9, "user": "template",
                    "kw": {"p": P_FAIL}} for i in E2_AIRLINE])
    if exp == "e3":
        out = []
        for rep in (1, 2, 3):
            for suite, tids in (("retail", E2_RETAIL), ("airline", E2_AIRLINE)):
                for i in tids:
                    out.append({"regime": "replay", "suite": suite, "split": "test",
                                "tid": i, "turns": 9, "user": "scripted",
                                "rep": rep, "kw": {"p": P_FAIL}})
        return out
    if exp == "e4":
        return ([{"regime": "stress", "suite": "retail", "split": "test",
                  "tid": i, "turns": 12, "user": "template",
                  "kw": {"p": P_FAIL}} for i in E2_RETAIL]
                + [{"regime": "stress", "suite": "airline", "split": "test",
                    "tid": i, "turns": 12, "user": "template",
                    "kw": {"p": P_FAIL}} for i in E2_AIRLINE])
    if exp == "e5":
        out = []
        for p in (0.05, 0.15, 0.30):
            for suite, tids in (("retail", E2_RETAIL), ("airline", E2_AIRLINE)):
                for i in tids:
                    out.append({"regime": "stress", "suite": suite, "split": "test",
                                "tid": i, "turns": 9, "user": "template",
                                "kw": {"p": p}})
        return out
    if exp == "e6":
        out = [{"regime": "benchmark", "suite": s, "split": "test",
                "tid": i, "turns": 12, "user": "template",
                "kw": {"critic": False}}
               for s, tids in (("retail", E2_RETAIL), ("airline", E2_AIRLINE))
               for i in tids]
        out += [{"regime": "stress", "suite": s, "split": "test",
                 "tid": i, "turns": 9, "user": "template",
                 "kw": {"p": P_FAIL, "critic": False}}
                for s, tids in (("retail", E2_RETAIL), ("airline", E2_AIRLINE))
                for i in tids]
        return out
    if exp == "e7":
        return [{"regime": "benchmark", "suite": s, "split": "test",
                 "tid": i, "turns": 12, "user": "llm",
                 "kw": {"llm_user": True}}
                for s, tids in (("retail", E2_RETAIL), ("airline", E2_AIRLINE))
                for i in tids]
    raise ValueError(f"unknown exp: {exp}")


def git_rev() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description="PAKDD expansion runner")
    ap.add_argument("--exp", required=True, choices=sorted(EXPS),
                    help="experiment to run")
    args = ap.parse_args()
    exp = args.exp

    trace_dir = f"traces_{exp}"
    records_path = f"records_{exp}.jsonl"
    os.makedirs(trace_dir, exist_ok=True)

    tasks = plan(exp)
    print(f"exp={exp} ntasks={len(tasks)} {EXPS[exp]['desc']}", flush=True)

    # E3 preflight: every source stress trace from E2 must exist.
    if exp == "e3":
        missing = [stress_trace("traces_e2", t["suite"], t["tid"], P_FAIL)
                   for t in tasks
                   if not os.path.exists(
                       stress_trace("traces_e2", t["suite"], t["tid"], P_FAIL))]
        missing = sorted(set(missing))
        if missing:
            print(f"FATAL: {len(missing)} E2 stress traces missing, "
                  f"e.g. {missing[0]}. Run --exp e2 first.", flush=True)
            sys.exit(2)

    models = glob.glob(MODEL_GLOB)
    if not models:
        print(f"FATAL: no model matches {MODEL_GLOB}", flush=True)
        sys.exit(2)
    model = models[0]
    print(f"model={model}", flush=True)
    meta = {"exp": exp, "desc": EXPS[exp]["desc"], "model": model,
            "ntasks": len(tasks), "n_ctx": N_CTX, "n_threads": N_THREADS,
            "seed_base": SEED_BASE, "p_fail_default": P_FAIL,
            "latency_ms": LATENCY_MS, "git_rev": git_rev(),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    json.dump(meta, open(f"run_meta_{exp}.json", "w"), indent=1)

    already = done_set(records_path)
    print(f"resume: {len(already)} records already done", flush=True)
    llm = LocalLLM(model, n_ctx=N_CTX, n_threads=N_THREADS)
    print(f"model loaded llm={llm.stats()}", flush=True)
    rec_f = open(records_path, "a", encoding="utf-8")

    for t in tasks:
        regime, suite, tid = t["regime"], t["suite"], t["tid"]
        rep = t.get("rep", 0)
        p = t["kw"].get("p", -1.0)
        if (regime, suite, tid, rep, p) in already:
            print(f"skip {regime}/{suite}/{tid} rep={rep} p={p} (done)", flush=True)
            continue
        tag = f"{regime}_{suite}_{tid}"
        if rep:
            tag += f"_r{rep}"
        if p != -1.0:
            tag += f"_p{p}"
        tpath = f"{trace_dir}/{tag}.jsonl"
        if os.path.exists(tpath):
            os.remove(tpath)
        tr = Trace(tpath, run=exp, regime=regime, task=f"tau-{suite}-{tid}")
        install_user_shim(llm, trace=tr)
        kw: dict = {"max_turns": t["turns"]}
        if "p" in t["kw"]:
            seed = seed_for(suite, tid)
            kw["env_wrap"] = (lambda e, s=seed, pp=t["kw"]["p"]: FlakyEnv(
                e, p_fail=pp, latency_ms=LATENCY_MS, seed=s))
        if t["user"] == "scripted":
            src = stress_trace("traces_e2", suite, tid, P_FAIL)
            utts = extract_user_utterances(src)
            kw["user_override"] = ScriptedUser(utts)
            print(f"replay {suite}/{tid} r{rep}: {len(utts)} scripted utts from {src}",
                  flush=True)
        if t["kw"].get("critic") is False:
            kw["critic_enabled"] = False
        if t["kw"].get("llm_user"):
            kw["llm_user"] = True
        t0 = time.time()
        try:
            res = run_tau_task(suite, t["split"], tid, llm, tr, **kw)
        except Exception as e:  # noqa: BLE001
            tr.event(type="task_crash", error=f"{type(e).__name__}: {e}"[:500])
            res = {"reward": 0.0, "done": False, "verdict": "CRASH", "steps": []}
        rec = {"regime": regime, "suite": suite, "task_id": tid,
               "run": exp, "rep": rep, "p_fail": p if p != -1.0 else None,
               "user": t["user"], "turns_budget": t["turns"],
               "trace": tpath, **slim(res)}
        rec_f.write(json.dumps(rec) + "\n")
        rec_f.flush()
        tr.close()
        print(f"done {regime}/{suite}/{tid} rep={rep} p={p} "
              f"reward={rec['reward']} task_time={time.time()-t0:.0f}s "
              f"llm={llm.stats()}", flush=True)
    print("ALL DONE", json.dumps(llm.stats()), flush=True)


if __name__ == "__main__":
    main()