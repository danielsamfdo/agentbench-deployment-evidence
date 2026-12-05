"""Run OUR multi-agent system on tau-bench with a LOCAL user simulator.

The stock tau-bench user simulator calls litellm (cloud). We monkeypatch
tau_bench.envs.user.completion to route to our local CPU model, so the whole
loop runs offline. Everything (agent + user tokens) is logged honestly.
"""
from __future__ import annotations

import json
import time
import types

import tau_bench.envs.user as tb_user
from tau_bench.envs import get_env
from tau_bench.types import RESPOND_ACTION_NAME, Action

from bench.template_user import TemplateUser
from masys.agents import critique, parse_step, plan_task, render_history, summarize_steps


class _Msg:
    def __init__(self, content: str):
        self.content = content
        self.role = "assistant"

    def model_dump(self):
        return {"role": self.role, "content": self.content}


def install_user_shim(llm, trace=None, max_tokens: int = 100):
    """Route tau-bench's litellm.completion calls to the local model."""
    state = {"calls": 0, "gen_tokens": 0}

    def local_completion(model=None, custom_llm_provider=None, messages=None, **kw):
        system, turns = "You are a helpful user.", []
        for m in messages or []:
            if m.get("role") == "system" and system == "You are a helpful user.":
                system = m.get("content", system)
            else:
                turns.append(f"{m.get('role')}: {m.get('content')}")
        before = llm.gen_tokens
        text = llm.generate(system, "\n".join(turns), max_tokens=max_tokens,
                            temperature=0.3)
        state["calls"] += 1
        state["gen_tokens"] += llm.gen_tokens - before
        if trace is not None:
            trace.event(type="user_sim", text=text[:600])
        res = types.SimpleNamespace()
        res.choices = [types.SimpleNamespace(message=_Msg(text))]
        res._hidden_params = {"response_cost": 0.0}
        return res

    tb_user.completion = local_completion
    return state


def compact_tools_info(tools_info) -> str:
    lines = []
    for t in tools_info:
        f = t["function"]
        params = f.get("parameters", {}).get("properties", {})
        req = f.get("parameters", {}).get("required", [])
        sig = ", ".join(f"{k}{'' if k in req else '?'}:{v.get('type', '?')}"
                        for k, v in params.items())
        lines.append(f"- {f['name']}({sig}): {f['description'][:150]}")
    lines.append('- respond(content): send ONE message to the user; returns their reply. End only when the user says ###STOP###.')
    return "\n".join(lines)


TAU_EXEC_SYSTEM = """You are the Executor agent in a multi-agent customer-service system. A Planner gives you a plan; you carry it out with tools and by talking to the user; a Critic reviews the episode.

Tools:
{tools}

Every reply must use EXACTLY this format (no other text outside it):
Thought: <one or two sentences: what you know, what to do next>
Action: <tool_name>
Args: <single-line JSON object, e.g. {{"content": "Hello!"}}>

To TALK to the user, use Action: respond with Args: {{"content": "<your message>"}}. The tool result is the user's reply. Serve the user across as many turns as needed.
The user ends the conversation with ###STOP### when fully satisfied. NEVER end the episode yourself: there is no Final action. If you believe the task is complete, summarize what was done with respond and ask the user to confirm.

Rules: one action per reply; never invent tool outputs; if a tool errors, adapt (fix args, try another tool); keep Thoughts short.
Hard rules for identifiers: NEVER invent, guess, or hallucinate emails, names, zip codes, order IDs, item IDs, or any other identifier. user@example.com and 10001-style placeholders ALWAYS fail. If you need an identifier you do not have, ask the user for it with respond, ONE precise question at a time. Vague requests ('provide additional details') do not work.
Use identifiers EXACTLY as stated, including any '#' prefix (e.g. order '#W6619432' — never strip it). If a lookup fails with 'not found', retry once with obvious variants (add/remove '#', trim spaces) before asking the user. If you still cannot locate an order, call get_user_details with the authenticated user_id to list their real orders and match by items, instead of asking the user the same question repeatedly.
For no-argument tools (e.g. list_all_product_types) you may omit the Args line.
After authentication, call get_user_details (and get_order_details for the user's open orders) BEFORE asking the user for anything else, so your questions are grounded in real data. Then ask for one missing fact at a time.
IDs such as item_id exist ONLY in tool outputs: copy them character-for-character (they are long digit strings, never product names). If a tool reports 'not found', re-read your earlier tool outputs for the exact ID and retry — do not ask the user for IDs that only exist in tool outputs, and never ask the same question twice in a row."""


def tau_execute(env, task_brief: str, tools_text: str, llm, trace,
                max_turns: int = 12, max_tokens: int = 220) -> dict:
    steps: list[dict] = []
    fmt_errors = tool_errors = repeats = truncs = user_turns = 0
    seen: dict[str, int] = {}
    sys = TAU_EXEC_SYSTEM.format(tools=tools_text)
    t0 = time.time()
    done, reward = False, 0.0
    history = task_brief
    for turn in range(max_turns):
        hist, truncated = render_history(steps, budget=8000, obs_cap=1500)
        truncs += bool(truncated)
        user = (history + f"\n\nConversation/tool history:\n{hist or '(start)'}\n\n"
                "Next reply (Action a tool, respond to the user, or if the user said ###STOP###, reply Final: done):")
        trace.event(type="llm_call", agent="executor", step=turn, prompt_chars=len(user))
        text = llm.generate(sys, user, max_tokens=max_tokens)
        trace.event(type="llm_out", agent="executor", step=turn, text=text[:1500])
        kind = parse_step(text)
        if kind[0] == "final":
            # tau episodes are multi-turn: Final is not allowed; deliver it as a user message.
            trace.event(type="final_converted", agent="executor", step=turn,
                        answer=kind[1][:400])
            kind = ("action", RESPOND_ACTION_NAME, json.dumps({"content": kind[1]}))
        if kind[0] == "format_error":
            fmt_errors += 1
            steps.append({"kind": "format_error", "detail": kind[1]})
            trace.event(type="format_error", agent="executor", step=turn, detail=kind[1])
            if fmt_errors >= 3:
                break
            continue
        _, name, args = kind
        key = f"{name}|{args}"
        seen[key] = seen.get(key, 0) + 1
        repeats += seen[key] > 1
        try:
            kwargs = json.loads(args)
        except Exception as e:  # noqa: BLE001
            tool_errors += 1
            steps.append({"kind": "action", "name": name, "args": args,
                          "obs": f"ERROR: Args JSON invalid: {e}"})
            continue
        trace.event(type="tool_call", agent="executor", step=turn, tool=name,
                    args=args[:800])
        if name == RESPOND_ACTION_NAME and not isinstance(kwargs.get("content"), str):
            kwargs = {"content": str(kwargs)}
        try:
            resp = env.step(Action(name=name, kwargs=kwargs))
        except Exception as e:  # noqa: BLE001
            tool_errors += 1
            steps.append({"kind": "action", "name": name, "args": args,
                          "obs": f"ERROR: env rejected action: {e}"})
            continue
        if resp.info.source == "user":
            user_turns += 1
        steps.append({"kind": "action", "name": name, "args": args, "obs": resp.observation})
        evt = {"type": "tool_out", "agent": "executor", "step": turn, "tool": name,
               "obs_head": str(resp.observation)[:600], "done": resp.done}
        if name == RESPOND_ACTION_NAME:
            evt["obs_full"] = str(resp.observation)  # verbatim user text for replay
        trace.event(**evt)
        if resp.done:
            done, reward = True, resp.reward
            break
    return {"steps": steps, "format_errors": fmt_errors, "tool_errors": tool_errors,
            "repeated_actions": repeats, "history_truncations": truncs,
            "user_turns": user_turns, "done": done, "reward": reward,
            "seconds": round(time.time() - t0, 1)}


def run_tau_task(env_name: str, split: str, task_id: int, llm, trace,
                 max_turns: int = 12, env_wrap=None, user_override=None,
                 critic_enabled: bool = True, llm_user: bool = False) -> dict:
    t0 = time.time()
    gen0, calls0 = llm.gen_tokens, llm.calls
    # TemplateUser is the default user side (deterministic, faithful). The LLM
    # user shim remains available for ablations but is not used: the local 8B
    # model proved unable to play the user role faithfully (task inversion).
    if llm_user and user_override is None:
        # PAKDD E7 ablation: tau-bench's stock React LLM user; its litellm
        # completions are routed to the local model by install_user_shim.
        env = get_env(env_name, user_strategy="react", user_model="unused",
                      task_split=split, user_provider="local")
    else:
        env = get_env(env_name, user_strategy="human", user_model="unused",
                      task_split=split)
        env.user = TemplateUser() if user_override is None else user_override
    if env_wrap is not None:
        env = env_wrap(env)
    first = env.reset(task_index=task_id)
    trace.event(type="task_start", bench=f"tau-{env_name}", split=split, task_id=task_id,
                first_obs=str(first.observation)[:800],
                first_obs_full=str(first.observation))
    tools_text = compact_tools_info(env.tools_info)
    brief = (f"You are solving a tau-bench {env_name} customer-service task.\nRules:\n"
             + "\n".join(f"- {r}" for r in env.rules)
             + f"\n\nDomain knowledge:\n{env.wiki}\n\nFirst user message:\n{first.observation}")
    tools_ns = types.SimpleNamespace(describe=lambda: tools_text)
    plan = plan_task(brief, tools_ns, llm, trace)
    trace.event(type="handoff", frm="planner", to="executor")
    result = tau_execute(env, brief, tools_text, llm, trace, max_turns=max_turns)
    trace.event(type="handoff", frm="executor", to="critic")
    if critic_enabled:
        verdict, note = critique(brief, plan, result, tools_ns, llm, trace)
    else:
        # PAKDD E6 ablation: planner -> executor only, no critic review.
        verdict, note = "SKIPPED", "no-critic ablation"
        trace.event(type="critique_skipped", agent="critic")
    if not result["done"]:
        try:
            result["reward"] = float(env.calculate_reward().reward)
        except Exception:  # noqa: BLE001
            result["reward"] = 0.0
    fault_stats = getattr(env, "fault_stats", None)
    if callable(fault_stats):
        result["faults"] = fault_stats()
    result.update({"task_id": task_id, "verdict": verdict, "critic_note": note,
                   "plan": plan, "gen_tokens": llm.gen_tokens - gen0,
                   "llm_calls": llm.calls - calls0,
                   "wall_seconds": round(time.time() - t0, 1)})
    trace.event(type="task_end", bench=f"tau-{env_name}", task_id=task_id,
                reward=result["reward"], done=result["done"], verdict=verdict)
    return result
