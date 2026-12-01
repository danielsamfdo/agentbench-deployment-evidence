"""Production-stress faults + scripted replay user. All injected, all disclosed."""
from __future__ import annotations

import random
import time

from tau_bench.types import RESPOND_ACTION_NAME


class FlakyEnv:
    """Wraps a tau-bench env: transient tool failures + latency, seeded.

    - Tool actions fail with prob p_fail WITHOUT touching backend state
      (caller sees 'Error: transient ...' and may retry).
    - Each tool call sleeps latency_ms (simulated downstream latency).
    - `respond` (user channel) is never faulted.
    - Reward calculation delegates to the inner env (no faults there).
    """

    def __init__(self, env, p_fail: float = 0.15, latency_ms: int = 800, seed: int = 0):
        self._env = env
        self.p_fail = p_fail
        self.latency_ms = latency_ms
        self.rng = random.Random(seed)
        self.injected_failures = 0
        self.tool_calls = 0
        self.injected_latency_s = 0.0

    def __getattr__(self, name):
        return getattr(self._env, name)

    def step(self, action):
        if action.name != RESPOND_ACTION_NAME:
            self.tool_calls += 1
            time.sleep(self.latency_ms / 1000.0)
            self.injected_latency_s += self.latency_ms / 1000.0
            if self.rng.random() < self.p_fail:
                self.injected_failures += 1
                # Build a fault observation without touching backend state.
                from tau_bench.types import EnvInfo, EnvResponse
                return EnvResponse(
                    observation="Error: transient backend failure (HTTP 503). The action was NOT applied; you may retry.",
                    reward=0, done=False,
                    info=EnvInfo(task=self._env.task, source=action.name),
                )
        return self._env.step(action)

    def fault_stats(self) -> dict:
        return {"injected_failures": self.injected_failures,
                "tool_calls": self.tool_calls,
                "injected_latency_s": round(self.injected_latency_s, 1)}


class ScriptedUser:
    """Replays logged user utterances verbatim (the replay arm's user side)."""

    def __init__(self, utterances: list[str]):
        self.utterances = list(utterances)
        self.i = 0

    def reset(self, instruction=None) -> str:
        self.i = 0
        return self._next()

    def step(self, content: str) -> str:
        return self._next()

    def _next(self) -> str:
        if self.i >= len(self.utterances):
            return "###STOP###"
        msg = self.utterances[self.i]
        self.i += 1
        return msg

    def get_total_cost(self) -> float:
        return 0.0


def extract_user_utterances(trace_path: str) -> list[str]:
    """Pull user-channel observations (respond results + first obs) from a trace."""
    import json
    utts = []
    with open(trace_path, encoding="utf-8") as f:
        for line in f:
            try:
                e = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            if e.get("type") == "task_start" and (e.get("first_obs_full") or e.get("first_obs")):
                utts.append(e.get("first_obs_full") or e["first_obs"])
            if e.get("type") == "tool_out" and e.get("tool") == RESPOND_ACTION_NAME:
                # obs_head is truncated; use full obs if present
                utts.append(e.get("obs_full") or e.get("obs_head", ""))
    # task_start first_obs duplicates reset message; keep order, drop empties
    return [u for u in utts if u]
