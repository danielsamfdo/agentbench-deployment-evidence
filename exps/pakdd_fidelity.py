"""Cross-file replay fidelity: E2 stress vs E3 replay (k=3).

score.py only matches stress/replay pairs within one records file; the PAKDD
runs keep them in records_e2.jsonl / records_e3.jsonl. Reports per-rep and
pooled reward + label agreement over the 15 paired tasks.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.score import classify, pct  # noqa: E402


def main() -> None:
    stress = {}
    for line in open("records_e2.jsonl", encoding="utf-8"):
        r = json.loads(line)
        stress[(r["suite"], r["task_id"])] = r
    reps: dict = {}
    for line in open("records_e3.jsonl", encoding="utf-8"):
        r = json.loads(line)
        reps[(r["suite"], r["task_id"], r.get("rep"))] = r
    out = {}
    for rep in (1, 2, 3):
        keys = sorted(k for k in stress if (k[0], k[1], rep) in reps)
        rw = sum(1 for k in keys
                 if ((stress[k].get("reward") or 0) >= 1.0)
                 == ((reps[(k[0], k[1], rep)].get("reward") or 0) >= 1.0))
        lab = sum(1 for k in keys
                  if classify(stress[k], stress[k].get("trace"))
                  == classify(reps[(k[0], k[1], rep)],
                               reps[(k[0], k[1], rep)].get("trace")))
        out[f"rep{rep}"] = {"pairs": len(keys), "reward_agreement": rw,
                            "reward_agreement_rate": pct(rw, len(keys)),
                            "label_agreement": lab,
                            "label_agreement_rate": pct(lab, len(keys))}
        print(f"rep{rep}: pairs={len(keys)} reward_agree={rw} "
              f"({pct(rw, len(keys))}%) label_agree={lab} "
              f"({pct(lab, len(keys))}%)")
    keys = sorted(k for k in stress)
    allpairs = [(k, rep) for k in keys for rep in (1, 2, 3)
                if (k[0], k[1], rep) in reps]
    rw = sum(1 for k, rep in allpairs
             if ((stress[k].get("reward") or 0) >= 1.0)
             == ((reps[(k[0], k[1], rep)].get("reward") or 0) >= 1.0))
    lab = sum(1 for k, rep in allpairs
              if classify(stress[k], stress[k].get("trace"))
              == classify(reps[(k[0], k[1], rep)],
                           reps[(k[0], k[1], rep)].get("trace")))
    out["pooled"] = {"pairs": len(allpairs), "reward_agreement": rw,
                     "reward_agreement_rate": pct(rw, len(allpairs)),
                     "label_agreement": lab,
                     "label_agreement_rate": pct(lab, len(allpairs))}
    print(f"pooled: pairs={len(allpairs)} reward_agree={rw} "
          f"({pct(rw, len(allpairs))}%) label_agree={lab} "
          f"({pct(lab, len(allpairs))}%)")
    json.dump(out, open("scores/fidelity_e2e3.json", "w"), indent=1)
    print("wrote scores/fidelity_e2e3.json")


if __name__ == "__main__":
    main()
