"""JSONL trace logging: every run's evidence lands here."""
from __future__ import annotations

import json
import time


class Trace:
    def __init__(self, path: str, **context):
        self.f = open(path, "a", encoding="utf-8")
        self.context = context

    def event(self, **kw):
        rec = {"t": round(time.time(), 3), **self.context, **kw}
        self.f.write(json.dumps(rec, ensure_ascii=True) + "\n")
        self.f.flush()

    def close(self):
        self.f.close()
