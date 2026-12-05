"""Aggregate records and classify failures with documented heuristics.

Primary-label rules (applied in precedence order to FAILED tasks only;
reward==1 -> 'none'):
  1. cascading_retries: repeated_actions >= 2 (same tool+args re-issued)
  2. tool_misuse: tool_errors >= 2 (env rejections, bad args, unknown tools)
  3. coordination_breakdown: critic verdict FIX, or transfer_to_human_agents used
  4. context_loss: history_truncations >= 1
  5. other: none of the above
These are trace heuristics, spot-checked by hand; the paper says so.
"""
from __future__ import annotations

import json
from collections import Counter


def _trace_uses_transfer(trace_path: str) -> bool:
    try:
        with open(trace_path, encoding="utf-8") as f:
            for line in f:
                if '"transfer_to_human_agents"' in line and "tool_call" in line:
                    return True
    except OSError:
        pass
    return False


def trace_error_obs(trace_path: str | None) -> tuple[int, int]:
    """Count (real tool-error obs, injected-transient obs) from a trace.

    tau-bench returns tool exceptions as 'Error: ...' observations instead of
    raising, so record-level tool_errors misses them; scan the trace instead.
    """
    real, transient = 0, 0
    if not trace_path:
        return real, transient
    try:
        with open(trace_path, encoding="utf-8") as f:
            for line in f:
                if '"type": "tool_out"' not in line:
                    continue
                try:
                    e = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                head = str(e.get("obs_head", ""))
                if head.startswith("Error:"):
                    if "transient" in head:
                        transient += 1
                    else:
                        real += 1
    except OSError:
        pass
    return real, transient


def classify(record: dict, trace_path: str | None = None) -> str:
    if record.get("verdict") == "CRASH":
        # Env-construction failure before the task started (no agent behavior).
        return "crash"
    if (record.get("reward", 0) or 0) >= 1.0:
        return "none"
    rep = record.get("repeated_actions", 0) or 0
    terr = record.get("tool_errors", 0) or 0
    if trace_path:
        terr = max(terr, trace_error_obs(trace_path)[0])
    truncs = record.get("history_truncations", 0) or 0
    if rep >= 2:
        return "cascading_retries"
    if terr >= 2:
        return "tool_misuse"
    if record.get("verdict") == "FIX":
        return "coordination_breakdown"
    if trace_path and _trace_uses_transfer(trace_path):
        return "coordination_breakdown"
    if truncs >= 1:
        return "context_loss"
    return "other"


def pct(n: int, d: int) -> float:
    return round(100.0 * n / d, 1) if d else 0.0


def summarize(records: list[dict]) -> dict:
    by: dict[tuple, list] = {}
    for r in records:
        by.setdefault((r["regime"], r["suite"]), []).append(r)
    out = {}
    for (regime, suite), rs in sorted(by.items()):
        n = len(rs)
        succ = sum(1 for r in rs if r.get("reward", 0) >= 1.0)
        labels = Counter(classify(r, r.get("trace")) for r in rs if r.get("reward", 0) < 1.0)
        turns = [r.get("steps_count", 0) or 0 for r in rs]
        toks = [r.get("gen_tokens", 0) or 0 for r in rs]
        secs = [r.get("wall_seconds", 0) or 0 for r in rs]
        errs = [max(r.get("tool_errors", 0) or 0, trace_error_obs(r.get("trace"))[0]) for r in rs]
        out[f"{regime}/{suite}"] = {
            "n": n, "success": succ, "success_rate": pct(succ, n),
            "mean_turns": round(sum(turns) / n, 1) if n else 0,
            "mean_gen_tokens": int(sum(toks) / n) if n else 0,
            "mean_seconds": round(sum(secs) / n, 1) if n else 0,
            "mean_tool_error_obs": round(sum(errs) / n, 1) if n else 0,
            "failures": n - succ, "failure_mix": dict(labels),
        }
    return out


def replay_fidelity(records: list[dict]) -> dict:
    stress = {(r["suite"], r["task_id"]): r for r in records if r["regime"] == "stress"}
    rep = {(r["suite"], r["task_id"]): r for r in records if r["regime"] == "replay"}
    keys = sorted(set(stress) & set(rep))
    agree = sum(1 for k in keys
                if (stress[k].get("reward", 0) >= 1.0) == (rep[k].get("reward", 0) >= 1.0))
    lab_agree = sum(1 for k in keys
                    if classify(stress[k], stress[k].get("trace"))
                    == classify(rep[k], rep[k].get("trace")))
    return {"pairs": len(keys), "reward_agreement": agree,
            "reward_agreement_rate": pct(agree, len(keys)),
            "label_agreement": lab_agree,
            "label_agreement_rate": pct(lab_agree, len(keys))}


def main(records_path: str = "records.jsonl"):
    records = [json.loads(l) for l in open(records_path, encoding="utf-8")]
    for r in records:
        r["label"] = classify(r, r.get("trace"))
        r["tool_error_obs"] = trace_error_obs(r.get("trace"))[0]
    summary = summarize(records)
    print("## regime/suite: n, success%, turns, gen_tok, secs, err_obs, failure mix")
    for k, v in summary.items():
        print(f"{k}: n={v['n']} sr={v['success_rate']}% turns={v['mean_turns']} "
              f"tok={v['mean_gen_tokens']} s={v['mean_seconds']} err={v['mean_tool_error_obs']} "
              f"mix={v['failure_mix']}")
    print("## replay fidelity:", json.dumps(replay_fidelity(records)))
    slim_keys = ["regime", "suite", "task_id", "reward", "done", "verdict",
                 "steps_count", "user_turns", "format_errors", "tool_errors",
                 "tool_error_obs", "repeated_actions", "history_truncations",
                 "gen_tokens", "llm_calls", "wall_seconds", "faults", "label"]
    json.dump({"summary": summary, "fidelity": replay_fidelity(records),
               "records": [{k: r.get(k) for k in slim_keys} for r in records]},
              open("tables.json", "w"), indent=1)


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "records.jsonl")
