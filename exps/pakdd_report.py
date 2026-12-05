"""Per-experiment report: Appendix-style per-task rows + split summaries.

Reads records_<exp>.jsonl, reuses analysis/score.py labels. Prints TSV rows:
run regime suite id rep p reward turns tokens sec label
plus overall and (for e3/e5) split summaries.
"""
import json
import sys
from collections import Counter

sys.path.insert(0, __import__("os").path.dirname(
    __import__("os").path.dirname(__import__("os").path.abspath(__file__))))

from analysis.score import classify, pct, trace_error_obs  # noqa: E402


def main(path: str) -> None:
    records = [json.loads(l) for l in open(path, encoding="utf-8")]
    for r in records:
        r["label"] = classify(r, r.get("trace"))
    print("run\tregime\tsuite\tid\trep\tp\treward\tturns\ttokens\tsec\tlabel")
    for r in sorted(records, key=lambda x: (x["regime"], x["suite"], x["task_id"],
                                            x.get("rep", 0) or 0,
                                            x.get("p_fail", -1.0) or -1.0)):
        print(f"{r.get('run')}\t{r['regime']}\t{r['suite']}\t{r['task_id']}\t"
              f"{r.get('rep', 0)}\t{r.get('p_fail')}\t{r.get('reward')}\t"
              f"{r.get('steps_count')}\t{r.get('gen_tokens')}\t"
              f"{r.get('wall_seconds')}\t{r['label']}")

    def summ(rs, name):
        n = len(rs)
        if not n:
            return
        succ = sum(1 for r in rs if r.get("reward", 0) >= 1.0)
        mix = Counter(r["label"] for r in rs if r.get("reward", 0) < 1.0)
        mt = sum(r.get("steps_count", 0) or 0 for r in rs) / n
        mg = sum(r.get("gen_tokens", 0) or 0 for r in rs) / n
        ms = sum(r.get("wall_seconds", 0) or 0 for r in rs) / n
        print(f"## {name}: n={n} sr={pct(succ, n)}% "
              f"turns={mt:.1f} tok={mg:.0f} s={ms:.1f} mix={dict(mix)}")

    print(f"## records={path}")
    summ(records, "overall")
    by_suite: dict = {}
    for r in records:
        by_suite.setdefault(r["suite"], []).append(r)
    for s, rs in sorted(by_suite.items()):
        summ(rs, f"suite={s}")
    if any(r.get("rep") for r in records):
        by_rep: dict = {}
        for r in records:
            by_rep.setdefault(r.get("rep"), []).append(r)
        for k, rs in sorted(by_rep.items()):
            summ(rs, f"rep={k}")
    if any(r.get("p_fail") is not None for r in records):
        by_p: dict = {}
        for r in records:
            by_p.setdefault(r.get("p_fail"), []).append(r)
        for k, rs in sorted(by_p.items(), key=lambda x: (x[0] is None, x[0])):
            summ(rs, f"p={k}")
    if any(r.get("regime") != records[0]["regime"] for r in records):
        by_reg: dict = {}
        for r in records:
            by_reg.setdefault(r["regime"], []).append(r)
        for k, rs in sorted(by_reg.items()):
            summ(rs, f"regime={k}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "records.jsonl")
