"""Real-data false-alarm validity: block false-alarm rate on change-free real data, per method and threshold rule.

Change-free data:
    SKAB anomaly-free.csv (stage9_bench skabfree): calibration = first 400 samples, test = remaining 9,005 samples
    TEP normal operation (stage9_bench tep): d00_te (960 samples) + the 160 pre-fault samples of each fault run
A block is B = 5 consecutive steps (the calibration block of both benchmarks). Block false-alarm rate = alarms on
change-free steps / number of change-free blocks. Re-arm after w steps (w >= B) allows at most one alarm per block,
so this is the operational rate.
Burn-in (presubmission audit, 2026-12-25): every series restarts the detector, and its statistic is undefined during a
warm-up (w-1 steps for LP-CPD, up to 2w for NEWMA, (J+1)w/2-1 for the MMD scan, w+1 for SWCPD), while BOCPD alarms at
t = 0 because its run-length posterior starts at zero. TEP's change-free stream is 22 short pieces, so these start-up
effects distorted the rates differently per method. The first BURN = 80 steps of every piece (the longest warm-up of
any method at w <= 40) are therefore excluded for every method: alarms and steps are counted from t = BURN on.
Rules:
    conf{a}  : block-max conformal at level a (guarantee: rate <= a under block exchangeability)
    q0.99/q0.999 : per-step calibration quantile (no block-level guarantee)
    classic  : PCA 99% T^2 / SPE limits; BOCPD P(r_t < m) > 0.5
    swcpd-q  : SWCPD's internal Gamma rule at significance q
    arl{a}   : ICM's own rule h = log(B / a) (mean time to false alarm >= B / a under i.i.d. data; icm.py)
Only raw alarms are used (no |loc or |own variants).

usage: python fa_validity.py [--json]
"""
import sys, glob, json, re
from collections import defaultdict
import numpy as np

B = 5
TEP_ONSET = 160
BURN = 80


def rule_of(method, config):
    if method == "swcpd":
        return "swcpd-q" + config.split("-q")[1]
    if method.startswith("lp"):
        return "conf" + config.split("-a")[1]
    return config.split("|")[1]


def load(pattern):
    rows = []
    for f in sorted(glob.glob(pattern)):
        rows += json.load(open(f))
    return [r for r in rows if not r["config"].endswith(("|loc", "|own"))]


def collect():
    """-> {(method, rule): {dataset: [rate per config]}}"""
    out = defaultdict(lambda: defaultdict(list))
    # SKAB anomaly-free: one series, every alarm false
    n_skab = 9405 - 400
    for r in load("results/bench_skabfree_*.json"):
        fa = sum(a >= BURN for a in r["alarms"])
        out[(r["method"], rule_of(r["method"], r["config"]))]["skabfree"].append(fa / ((n_skab - BURN) / B))
    # TEP: normal run + pre-fault parts; pool per config over the 22 series
    acc = defaultdict(lambda: [0, 0])
    for r in load("results/bench_tep_*.json"):
        if r["method"].startswith("kcp"):
            continue
        normal = r["name"] == "tep00"
        n = (960 if normal else TEP_ONSET) - BURN
        fa = sum(BURN <= a < (960 if normal else TEP_ONSET) for a in r["alarms"])
        a = acc[(r["method"], r["config"])]
        a[0] += fa; a[1] += n
    for (m, cfg), (fa, n) in acc.items():
        out[(m, rule_of(m, cfg))]["tep"].append(fa / (n / B))
    return out


def nominal(rule):
    m = re.match(r"(?:conf|arl)([\d.]+)", rule)  # arl{a}: nominal a false alarms per block (icm.py)
    return float(m.group(1)) if m else None


if __name__ == "__main__":
    res = collect()
    order = ["lp", "lp-rf", "newma", "mmd", "pca", "mewma", "bocpd", "swcpd", "icm", "ae"]
    print(f"block false-alarm rate on change-free real data (B = {B}); mean over configs [max over configs]")
    print(f"{'method':7s} {'rule':12s} {'nominal':>7s} | {'SKAB anomaly-free':>20s} | {'TEP normal':>20s} | valid")
    table = []
    for m in order:
        for rule in sorted({k[1] for k in res if k[0] == m}, key=lambda s: (s[0] != "c", s)):
            cell = res[(m, rule)]
            nom = nominal(rule)
            parts, ok = [], []
            for ds in ("skabfree", "tep"):
                v = cell.get(ds, [])
                if v:
                    parts.append(f"{np.mean(v):.4f} [{np.max(v):.4f}] n={len(v):2d}")
                    if nom is not None:
                        ok.append(np.mean(v) <= nom)
                else:
                    parts.append(f"{'-':>20s}")
            flag = ("yes" if all(ok) else "NO") if ok else ""
            print(f"{m:7s} {rule:12s} {nom if nom is not None else '':>7} | {parts[0]:>20s} | {parts[1]:>20s} | {flag}")
            table.append(dict(method=m, rule=rule, nominal=nom,
                              **{ds: [float(np.mean(cell[ds])), float(np.max(cell[ds])), len(cell[ds])]
                                 for ds in ("skabfree", "tep") if cell.get(ds)}))
    if "--json" in sys.argv:
        json.dump(table, open("results/fa_validity.json", "w"), indent=1)
