"""CPU inference backend: llama-cpp-python + Qwen3 GGUF, no network/GPU needed."""
from __future__ import annotations

import re
import time

from llama_cpp import Llama

S = "<|im_start|>"
E = "<|im_end|>"

_THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def strip_think(t: str) -> str:
    return _THINK_RE.sub("", t).strip()


class LocalLLM:
    def __init__(self, model_path: str, n_ctx: int = 8192, n_threads: int = 8,
                 temperature: float = 0.2):
        self.llm = Llama(model_path=model_path, n_ctx=n_ctx, n_threads=n_threads,
                         n_batch=512, n_gpu_layers=0, verbose=False)
        self.temperature = temperature
        self.calls = 0
        self.prompt_tokens = 0
        self.gen_tokens = 0
        self.seconds = 0.0

    def render(self, system: str, user: str) -> str:
        # Prefilled empty <think> block: keeps Qwen3 out of long thinking traces.
        return (f"{S}system\n{system}{E}\n{S}user\n{user}{E}\n"
                f"{S}assistant\n<think>\n\n</think>\n\n")

    def generate(self, system: str, user: str, max_tokens: int = 320,
                 stop: list[str] | None = None, temperature: float | None = None) -> str:
        prompt = self.render(system, user)
        stops = ["<|im_end|>", "<|im_start|>"] + list(stop or [])
        t0 = time.time()
        out = self.llm(prompt, max_tokens=max_tokens,
                       temperature=self.temperature if temperature is None else temperature,
                       top_p=0.9, stop=stops)
        dt = time.time() - t0
        txt = strip_think(out["choices"][0]["text"])
        usage = out.get("usage", {}) or {}
        self.calls += 1
        self.prompt_tokens += usage.get("prompt_tokens", 0)
        self.gen_tokens += usage.get("completion_tokens", 0)
        self.seconds += dt
        return txt

    def stats(self) -> dict:
        tps = self.gen_tokens / self.seconds if self.seconds else 0.0
        return {"calls": self.calls, "prompt_tokens": self.prompt_tokens,
                "gen_tokens": self.gen_tokens, "seconds": round(self.seconds, 1),
                "tok_per_s": round(tps, 1)}
