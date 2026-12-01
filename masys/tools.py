"""Tool registry. All tools are real: subprocess python, files, HTTP via urllib."""
from __future__ import annotations

import json
import subprocess
import threading
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

MAX_OUT = 3000


@dataclass
class Tool:
    name: str
    description: str
    func: callable
    side_effects: str = "none"


def _truncate(s: str, n: int = MAX_OUT) -> str:
    s = str(s)
    return s if len(s) <= n else s[:n] + f"\n...[truncated {len(s) - n} chars]"


def _run_with_timeout(fn, timeout: int):
    box: dict = {}
    def target():
        try:
            box["ok"] = fn()
        except Exception as e:  # noqa: BLE001
            box["err"] = f"{type(e).__name__}: {e}"
    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        return None, "TIMEOUT"
    if "err" in box:
        return None, box["err"]
    return box.get("ok"), None


def make_python_exec(workdir: str, timeout: int = 30):
    def run(code: str) -> str:
        def _do():
            p = subprocess.run(["python3", "-c", code], capture_output=True,
                               text=True, timeout=timeout, cwd=workdir)
            return (p.stdout or "") + (("\nSTDERR:\n" + p.stderr) if p.stderr else "")
        out, err = _run_with_timeout(_do, timeout + 5)
        if err:
            return f"ERROR: {err}"
        return _truncate(out or "(no output)")
    return run


def make_file_reader(root: str):
    def run(path: str) -> str:
        import os
        full = os.path.realpath(os.path.join(root, path))
        if not full.startswith(os.path.realpath(root)):
            return "ERROR: path escapes task root"
        try:
            with open(full, "r", errors="replace") as f:
                return _truncate(f.read(), 6000)
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {type(e).__name__}: {e}"
    return run


def web_fetch(url: str) -> str:
    def _do():
        req = urllib.request.Request(url, headers={"User-Agent": "masys-study/1.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            raw = r.read(60000).decode("utf-8", errors="replace")
        import re as _re
        text = _re.sub(r"<script.*?</script>", " ", raw, flags=_re.S | _re.I)
        text = _re.sub(r"<style.*?</style>", " ", text, flags=_re.S | _re.I)
        text = _re.sub(r"<[^>]+>", " ", text)
        text = _re.sub(r"\s+", " ", text)
        return text.strip()
    out, err = _run_with_timeout(_do, 25)
    if err:
        return f"ERROR: {err}"
    return _truncate(out or "(empty page)")


def wiki_search(query: str) -> str:
    def _do():
        q = urllib.parse.urlencode({"action": "query", "list": "search",
                                    "srsearch": query, "format": "json", "srlimit": 3})
        with urllib.request.urlopen(
                f"https://en.wikipedia.org/w/api.php?{q}", timeout=20) as r:
            hits = json.load(r)["query"]["search"]
        if not hits:
            return "no results"
        title = hits[0]["title"]
        q2 = urllib.parse.urlencode({"action": "query", "prop": "extracts",
                                     "exintro": 1, "explaintext": 1, "titles": title,
                                     "format": "json"})
        with urllib.request.urlopen(
                f"https://en.wikipedia.org/w/api.php?{q2}", timeout=20) as r:
            pages = json.load(r)["query"]["pages"]
        extract = next(iter(pages.values())).get("extract", "")
        others = ", ".join(h["title"] for h in hits[1:])
        return f"{title}: {extract[:2500]}" + (f"\n(other hits: {others})" if others else "")
    out, err = _run_with_timeout(_do, 30)
    if err:
        return f"ERROR: {err}"
    return _truncate(out or "(no summary)")


class Registry:
    def __init__(self, workdir: str):
        self.tools: dict[str, Tool] = {}
        self.register(Tool("python_exec", "Run python3 code. Args: {\"code\": \"...\"}. Returns stdout/stderr.",
                           make_python_exec(workdir), "executes code in task dir"))
        self.register(Tool("file_read", "Read a task file. Args: {\"path\": \"name\"}. Rooted at task dir.",
                           make_file_reader(workdir)))
        self.register(Tool("web_fetch", "Fetch a URL as text. Args: {\"url\": \"https://...\"}.",
                           web_fetch))
        self.register(Tool("wiki_search", "Search Wikipedia, return top summary. Args: {\"query\": \"...\"}.",
                           wiki_search))

    def register(self, tool: Tool):
        self.tools[tool.name] = tool

    def describe(self) -> str:
        return "\n".join(f"- {t.name}: {t.description}" for t in self.tools.values())

    def call(self, name: str, args_json: str) -> str:
        tool = self.tools.get(name)
        if tool is None:
            return f"ERROR: unknown tool '{name}'. Available: {sorted(self.tools)}"
        try:
            args = json.loads(args_json or "{}")
        except Exception as e:  # noqa: BLE001
            return f"ERROR: Args must be a JSON object: {e}"
        if not isinstance(args, dict):
            return "ERROR: Args must be a JSON object"
        try:
            return str(tool.func(**args))
        except TypeError as e:
            return f"ERROR: bad arguments for {name}: {e}"
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {type(e).__name__}: {e}"
