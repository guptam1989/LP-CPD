"""Nested (leave-one-subject-out) hyperparameter selection for both methods, removing test-set tuning.

For every held-out subject, each method's configuration is chosen by mean F1 on the OTHER subjects only,
then scored on the held-out subject. LP-CPD chooses among channel sets x alpha x re-arm (localised alarms);
SWCPD chooses q (both as reported and localised; the better of the two selected the same nested way).
Paired Wilcoxon on per-series metrics, Holm-corrected.

usage: python nested.py {har|hasc} [criterion=f1|cov]
"""
import json, sys, glob, os
import numpy as np
from scipy.stats import wilcoxon

ds = sys.argv[1]
crit = sys.argv[2] if len(sys.argv) > 2 else "f1"
lp = []
for f in (f"results/stage4b_{ds}.json", f"results/stage4b_{ds}_dep.json"):
    if os.path.exists(f):
        lp += [r for r in json.load(open(f)) if "error" not in r]
files = [f"results/swcpd_grid_{ds}.json"] if os.path.exists(f"results/swcpd_grid_{ds}.json") \
    else sorted(glob.glob(f"results/swcpd_grid_{ds}_s*of*.json"))
sw = list({(r["name"], r["q"]): r for f in files for r in json.load(open(f))}.values())

# candidate configurations -> {series name: (f1, cov, fp, subject)}
cands = {}
for r in lp:
    key = ("LP", r["channels"], r["alpha"], r["rearm"])
    cands.setdefault(key, {})[r["name"]] = (r["f1_loc"], r["cov_loc"], r["fp_loc"], r["subject"])
for r in sw:
    for suf, lab in (("", "rep"), ("_loc", "loc")):
        cands.setdefault(("SW", lab, r["q"]), {})[r["name"]] = (r["f1" + suf], r["cov" + suf], r["fp" + suf], r["subject"])

for extra in (f"results/offline_{ds}.json", f"results/bocpd_{ds}.json"):
    if not os.path.exists(extra):
        continue
    for r in json.load(open(extra)):
        cands.setdefault((r["method"].upper(), r["c"]), {})[r["name"]] = (r["f1"], r["cov"], r["fp"], r["subject"])
names = sorted(set.intersection(*[set(v) for v in cands.values()]))
subj = {n: next(iter(cands.values()))[n][3] for n in names}
subjects = sorted(set(subj.values()))
ci = {"f1": 0, "cov": 1}[crit]
fams = sorted(set(k[0] for k in cands))
out = {m: {} for m in fams}
picks = {m: [] for m in fams}
for s in subjects:
    train = [n for n in names if subj[n] != s]
    test = [n for n in names if subj[n] == s]
    for m in fams:
        keys = [k for k in cands if k[0] == m]
        best = max(keys, key=lambda k: np.mean([cands[k][n][ci] for n in train]))
        picks[m].append(best)
        for n in test:
            out[m][n] = cands[best][n][:3]

print(f"{ds}: nested LOSO selection by {crit}, {len(subjects)} subjects, {len(names)} series")
from collections import Counter
for m in fams:
    print(f"  {m} picks:", Counter(picks[m]).most_common(4))
tests = []
for fam in [m for m in fams if m != "LP"]:
  print(f"  --- LP vs {fam} (both nested-selected)")
  for i, k in enumerate(("f1", "cov", "fp")):
    x = np.array([out["LP"][n][i] for n in names]); y = np.array([out[fam][n][i] for n in names])
    better = (x < y).sum() if k == "fp" else (x > y).sum()
    worse = (x > y).sum() if k == "fp" else (x < y).sum()
    p = wilcoxon(x, y).pvalue if np.any(x != y) else 1.0
    tests.append(p)
    print(f"  {k:4s} LP {x.mean():.3f}  {fam} {y.mean():.3f}  diff {np.mean(x - y):+.3f}  better/worse {better}/{worse}  p={p:.2g}")
order = np.argsort(tests); mm = len(tests); adj = np.empty(mm); run = 0
for i, j in enumerate(order):
    run = max(run, (mm - i) * tests[j]); adj[j] = min(1, run)
print("  Holm-adjusted p:", np.round(adj, 4).tolist())
