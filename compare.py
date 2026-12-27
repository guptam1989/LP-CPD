"""Paired per-series comparison of an LP-CPD v2 configuration against tuned SWCPD (Wilcoxon, Holm).

usage: python compare.py {har|hasc} channels alpha rearm q_loc q_reported
"""
import json, sys
import numpy as np
from scipy.stats import wilcoxon

ds, ch, a, rearm, q_loc, q_rep = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], float(sys.argv[5]), float(sys.argv[6])
lpfile = sys.argv[7] if len(sys.argv) > 7 else f"results/stage4b_{ds}.json"
lp = [r for r in json.load(open(lpfile))
      if "error" not in r and r["channels"] == ch and r["alpha"] == a and r["rearm"] == rearm]
import glob, os
files = [f"results/swcpd_grid_{ds}.json"] if os.path.exists(f"results/swcpd_grid_{ds}.json") \
    else sorted(glob.glob(f"results/swcpd_grid_{ds}_s*of*.json"))
sw = list({(r["name"], r["q"]): r for f in files for r in json.load(open(f))}.values())
tests = []
for q, suf, lab in ((q_loc, "_loc", "localised"), (q_rep, "", "reported")):
    S = {r["name"]: r for r in sw if r["q"] == q}
    names = [r["name"] for r in lp if r["name"] in S]
    L = {r["name"]: r for r in lp}
    print(f"--- LP-CPD v2 [{ch}, alpha={a}, rearm={rearm}, localised] vs SWCPD q={q} ({lab}), n={len(names)}")
    for k in ("f1", "cov", "fp"):
        x = np.array([L[n][k + "_loc"] for n in names]); y = np.array([S[n][k + suf] for n in names])
        better = (x < y).sum() if k == "fp" else (x > y).sum()
        p = wilcoxon(x, y).pvalue if np.any(x != y) else 1.0
        tests.append(p)
        print(f"  {k:4s} LP {x.mean():.3f}  SWCPD {y.mean():.3f}  diff {np.mean(x - y):+.3f}  LP better {better}/{len(x)}  "
              f"ties {(x == y).sum()}  p={p:.2g}")
# Holm correction across all tests printed above
order = np.argsort(tests); m = len(tests); adj = np.empty(m); run = 0
for i, j in enumerate(order):
    run = max(run, (m - i) * tests[j]); adj[j] = min(1, run)
print("Holm-adjusted p:", np.round(adj, 4).tolist())
