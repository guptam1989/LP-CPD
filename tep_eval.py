"""TEP evaluation in process-monitoring terms: detection delay at a matched, calibrated false-alarm level.

F1 is degenerate on TEP (one change per run plus TCPDBench's implicit change at t = 0: never alarming scores 0.68),
so here every method uses the SAME threshold rule and only its score hyperparameters are selected:
    conformal block-max at alpha (LP-CPD: its own alpha; baselines: 'conf<alpha>'), or a classic/quantile rule.
Detection time = first RAW alarm at or after the onset (localised variants are change estimates, not detection times).
Selection: leave-one-fault-out, minimising the mean capped delay (misses count as the 800-sample horizon) on the other
20 fault runs. Reported: faults detected, median delay over detected faults, mean capped delay, and false alarms per 1000
normal samples (pre-onset parts of all 22 runs plus the normal test run d00_te), counted after a burn-in of BURN = 80
samples per run for every method, as in fa_validity.py (warm-up and start-up alarms excluded; presubmission audit).

usage: python tep_eval.py
"""
import json, glob, re, sys
from collections import defaultdict
import numpy as np

ONSET, HORIZON, BURN = 160, 800, 80
rows = [r for f in sorted(glob.glob("results/bench_tep_*.json")) for r in json.load(open(f))]
# candidate key -> name -> alarms ; rule -> family -> [configs]
cand = defaultdict(dict)
for r in rows:
    c = r["config"]
    if "|loc" in c or "|own" in c:
        continue
    if r["method"].startswith("lp"):  # lp, lp-rf: their own alpha is the conformal level
        rule = "conf" + re.search(r"-a([0-9.]+)$", c).group(1)
    elif r["method"] == "swcpd":
        rule = "swcpd-internal"
    elif r["method"].startswith("kcp"):
        continue
    else:
        rule = c.split("|")[1]
    cand[(rule, r["method"], c)][r["name"]] = r["alarms"]
names = sorted({n for v in cand.values() for n in v})
faults = [n for n in names if n != "tep00"]


def stats(al_by_name, which):
    det, fa = [], 0
    for n in which:
        al = al_by_name[n]
        if n == "tep00":
            fa += sum(a >= BURN for a in al); continue
        fa += sum(BURN <= a < ONSET for a in al)
        post = [a for a in al if a >= ONSET]
        det.append(post[0] - ONSET if post else None)
    return det, fa


normal = (960 - BURN) + len(faults) * (ONSET - BURN)
table = []  # written to results/tep_eval.json with --json
by_rule = defaultdict(lambda: defaultdict(list))
for (rule, fam, c), v in cand.items():
    if all(n in v for n in names):
        by_rule[rule][fam].append(c)
for rule in sorted(by_rule, key=lambda r: (not r.startswith("conf"), r)):
    print(f"== threshold rule: {rule}")
    print(f"   {'family':8s} {'#cfg':>4s} | {'detected':>8s} {'median delay':>12s} {'mean capped':>11s} {'FA/1000':>8s} | most frequent pick")
    for fam, cfgs in sorted(by_rule[rule].items()):
        sel = {}
        picks = []
        for held in faults:  # leave-one-fault-out selection by mean capped delay
            tr = [n for n in faults if n != held]
            def cost(c):
                det, _ = stats(cand[(rule, fam, c)], tr)
                return np.mean([HORIZON if d is None else d for d in det])
            best = min(cfgs, key=cost)
            picks.append(best)
            sel[held] = cand[(rule, fam, best)][held]
        # normal run and false alarms: use the most frequently selected configuration
        top = max(set(picks), key=picks.count)
        sel["tep00"] = cand[(rule, fam, top)]["tep00"]
        det, fa = stats(sel, names)
        d = [x for x in det if x is not None]
        print(f"   {fam:8s} {len(cfgs):4d} | {len(d):4d}/21 {np.median(d) if d else float('nan'):12.1f} "
              f"{np.mean([HORIZON if x is None else x for x in det]):11.1f} {1000 * fa / normal:8.2f} | {top} ({picks.count(top)}/21)")
        table.append(dict(rule=rule, family=fam, ncfg=len(cfgs), detected=len(d), faults=len(faults),
                          median=float(np.median(d)) if d else None,
                          mean_capped=float(np.mean([HORIZON if x is None else x for x in det])),
                          fa1000=1000 * fa / normal, normal_samples=normal, top=top, top_count=picks.count(top),
                          delays=[None if x is None else int(x) for x in det]))
if "--json" in sys.argv:
    json.dump(table, open("results/tep_eval.json", "w"), indent=1)
