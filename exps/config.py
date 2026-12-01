"""Study configuration. Task IDs are fixed and disclosed in the paper."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class StudyConfig:
    # Override with MASYS_MODEL_GLOB=/path/to/*.gguf
    model_glob: str = os.environ.get(
        "MASYS_MODEL_GLOB",
        os.path.expanduser("~/.cache/huggingface/hub/"
                           "models--Qwen--Qwen3-8B-GGUF/snapshots/*/*.gguf"),
    )
    n_ctx: int = 8192
    n_threads: int = 8
    trace_dir: str = "traces"
    records_path: str = "records.jsonl"
    # Tentative N; calibrated from pilot timings before the full run.
    # Trimmed per author request: 10 runs total = 6 benchmark (4 retail done +
    # 2 airline) + 2 stress (retail 0-1) + 2 replay (retail 0-1, paired).
    suites: dict = field(default_factory=lambda: {
        "retail": {"split": "test", "bench_ids": list(range(0, 4)),
                   "stress_ids": list(range(0, 2))},
        "airline": {"split": "test", "bench_ids": list(range(0, 2)),
                    "stress_ids": []},
    })
    bench_turns: int = 12
    stress_turns: int = 9
    p_fail: float = 0.15
    latency_ms: int = 800
    seed_base: int = 20261130
