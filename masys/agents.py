"""Planner -> Executor (ReAct) -> Critic multi-agent loop with JSONL traces."""
from __future__ import annotations

import re
import time

FINAL_MARK = "Final:"

EXEC_SYSTEM = """You are the Executor agent in a multi-agent system. A Planner gives you a plan; you carry it out with tools; a Critic reviews your answer.

Tools:
{tools}

Every reply must use EXACTLY one of these two formats (no other text outside them):

Format 1 — act:
Thought: <one or two sentences: what you know, what to do next>
Action: <tool_name>
Args: <single-line JSON object, e.g. {{"path": "notes.txt"}}>

Format 2 — finish (only when you can answer the task):
Thought: <why the evidence suffices>
Final: <the answer, and nothing else>

Rules: one action per reply; never invent tool outputs; if a tool errors, adapt (fix args, try another tool, or finish with what you have); keep Thoughts short.
Hard rules for identifiers: NEVER invent, guess, or hallucinate emails, names, zip codes, order IDs, item IDs, or any other identifier. user@example.com and 10001-style placeholders ALWAYS fail. If you need an identifier you do not have, ask the user for it with respond, ONE precise question at a time (e.g. 'What is your email address?' then 'What is your zip code?'). Vague requests ('provide additional details') do not work."""

PLAN_SYSTEM = """You are the Planner agent in a multi-agent system. Given a task and the available tools, write a short numbered plan (2-6 steps) for the Executor agent. Refer to tools by name. No preamble, just the plan."""

CRITIC_SYSTEM = """You are the Critic agent in a multi-agent system. Given the task, the plan, a summary of what the Executor did, and its proposed answer, judge whether the answer actually resolves the task.
Reply in EXACTLY this format:
Verdict: OK
or
Verdict: FIX
Note: <one or two sentences telling the Executor what is wrong and what to do differently>
Be strict but fair: OK means the answer is responsive and supported by tool evidence."""


def extract_json_args(text: str, marker: str = "Args:"):
    """Grab the first balanced {...} after marker, respecting strings/escapes."""
    i = text.find(marker)
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth, instr, esc = 0, False, False
    for k in range(j, len(text)):
        c = text[k]
        if instr:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                instr = False
        else:
            if c == '"':
                instr = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return text[j:k + 1]
    return None


def parse_step(text: str):
    """Return ('final', answer) | ('action', name, args_json) | ('format_error', detail)."""
    if FINAL_MARK in text:
        ans = text.split(FINAL_MARK, 1)[1].strip()
        return ("final", ans or "(empty final)")
    m = re.search(r"Action\s*:\s*([A-Za-z0-9_]+)", text)
    if not m:
        return ("format_error", "no Action: line")
    if "Args:" not in text:
        return ("action", m.group(1), "{}")  # no-arg tools may omit Args
    args = extract_json_args(text)
    if args is None:
        return ("format_error", "no balanced JSON after Args:")
    return ("action", m.group(1), args)


def summarize_steps(steps: list[dict], limit: int = 1500, obs_cap: int = 220) -> str:
    lines = []
    for s in steps:
        if s["kind"] == "action":
            lines.append(f"- {s['name']}({s['args'][:160]}) -> {s['obs'][:obs_cap]}")
        elif s["kind"] == "final":
            lines.append(f"- Final: {s['answer'][:220]}")
        else:
            lines.append(f"- format_error: {s['detail'][:120]}")
    out = "\n".join(lines)
    return out if len(out) <= limit else out[:limit] + "\n...(truncated)"


def render_history(steps: list[dict], budget: int = 8000, obs_cap: int = 1500):
    # Generous per-observation cap: IDs live inside tool outputs (e.g. item_ids
    # in get_order_details). Truncating them makes tasks unsolvable.
    full = summarize_steps(steps, limit=10**9, obs_cap=obs_cap)
    if len(full) <= budget:
        return full, False
    return "...[earlier steps truncated to fit context]\n" + full[-budget:], True


def execute(task: str, plan: str, registry, llm, trace, note: str = "",
            max_steps: int = 12, max_tokens: int = 320) -> dict:
    steps: list[dict] = []
    fmt_errors = tool_errors = timeouts = repeats = 0
    truncations = 0
    seen_actions: dict[str, int] = {}
    context = f"Task:\n{task}\n\nPlan from Planner:\n{plan}"
    if note:
        context += f"\n\nCritic note from previous attempt (must address):\n{note}"
    t_start = time.time()
    for step in range(max_steps):
        hist, truncated = render_history(steps)
        if truncated:
            truncations += 1
        user = context + f"\n\nTools may be used. History so far:\n{hist or '(no actions yet)'}\n\nNext reply:"
        sys = EXEC_SYSTEM.format(tools=registry.describe())
        trace.event(type="llm_call", agent="executor", step=step,
                    prompt_chars=len(sys) + len(user))
        text = llm.generate(sys, user, max_tokens=max_tokens)
        trace.event(type="llm_out", agent="executor", step=step, text=text[:2000])
        kind = parse_step(text)
        if kind[0] == "final":
            steps.append({"kind": "final", "answer": kind[1]})
            trace.event(type="final", agent="executor", step=step, answer=kind[1][:1000])
            break
        if kind[0] == "format_error":
            fmt_errors += 1
            steps.append({"kind": "format_error", "detail": kind[1], "raw": text[:500]})
            trace.event(type="format_error", agent="executor", step=step, detail=kind[1])
            if fmt_errors >= 3:
                break
            continue
        _, name, args = kind
        key = f"{name}|{args}"
        seen_actions[key] = seen_actions.get(key, 0) + 1
        if seen_actions[key] > 1:
            repeats += 1
        trace.event(type="tool_call", agent="executor", step=step, tool=name, args=args[:1000])
        obs = registry.call(name, args)
        if obs.startswith("ERROR"):
            tool_errors += 1
        if "TIMEOUT" in obs:
            timeouts += 1
        steps.append({"kind": "action", "name": name, "args": args, "obs": obs})
        trace.event(type="tool_out", agent="executor", step=step, tool=name,
                    obs_len=len(obs), obs_head=obs[:800])
    else:
        trace.event(type="budget_exhausted", agent="executor", steps=max_steps)
    answer = next((s["answer"] for s in reversed(steps) if s["kind"] == "final"), "")
    return {"answer": answer, "steps": steps, "format_errors": fmt_errors,
            "tool_errors": tool_errors, "timeouts": timeouts,
            "repeated_actions": repeats, "history_truncations": truncations,
            "seconds": round(time.time() - t_start, 1)}


def plan_task(task: str, registry, llm, trace) -> str:
    user = f"Task:\n{task}\n\nAvailable tools:\n{registry.describe()}"
    trace.event(type="llm_call", agent="planner")
    plan = llm.generate(PLAN_SYSTEM, user, max_tokens=220)
    trace.event(type="plan", agent="planner", plan=plan[:1500])
    return plan


def critique(task: str, plan: str, result: dict, registry, llm, trace) -> tuple[str, str]:
    proposed = result.get("answer")
    if not proposed:
        finals = [s.get("answer", "") for s in result.get("steps", [])
                  if s.get("kind") == "final"]
        proposed = finals[-1] if finals else "(no single answer; multi-turn episode)"
    status = ""
    if "done" in result:
        status = (f"\nUser ended conversation satisfied (###STOP###): {result.get('done')}."
                  " OK requires the user's request to be FULLY resolved in the trace;"
                  " if the episode stalled, ended early, or the goal is unaddressed, verdict FIX.")
    user = (f"Task:\n{task}\n\nPlan:\n{plan}\n\nExecutor trace:\n"
            f"{summarize_steps(result['steps'])}\n\nProposed answer:\n{proposed}{status}")
    trace.event(type="llm_call", agent="critic")
    text = llm.generate(CRITIC_SYSTEM, user, max_tokens=160)
    trace.event(type="critique", agent="critic", text=text[:800])
    verdict = "FIX" if "FIX" in text.upper() else "OK"
    note = ""
    if verdict == "FIX":
        m = re.search(r"Note\s*:\s*(.+)", text, re.S)
        note = (m.group(1).strip() if m else text)[:600]
    return verdict, note


def solve(task: str, registry, llm, trace, max_steps: int = 12,
          max_attempts: int = 2) -> dict:
    plan = plan_task(task, registry, llm, trace)
    trace.event(type="handoff", frm="planner", to="executor")
    result, verdict, note = None, "OK", ""
    for attempt in range(max_attempts):
        result = execute(task, plan, registry, llm, trace, note=note, max_steps=max_steps)
        result["attempt"] = attempt + 1
        trace.event(type="handoff", frm="executor", to="critic", attempt=attempt + 1)
        verdict, note = critique(task, plan, result, registry, llm, trace)
        result["verdict"] = verdict
        if verdict == "OK" or attempt == max_attempts - 1:
            break
        trace.event(type="retry", frm="critic", to="executor", note=note[:400])
    result["plan"] = plan
    return result
