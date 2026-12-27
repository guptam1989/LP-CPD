"""Nested leave-one-subject-out selection for EVERY method family on one dataset, then paired comparisons.

Families: lp (LP-CPD), swcpd, newma, mmd, pca, mewma, bocpd, icm (conformal martingale), ae (convolutional
autoencoder) (online) and kcp-rbf, kcp-linear (offline reference).
For each held-out subject, each family's configuration (hyperparameters x threshold rule x raw/localised alarms)
is the one with the best mean F1 on the other subjects; the held-out series are then scored with it.
Reports mean F1 / covering / false positives per series, paired Wilcoxon tests of LP-CPD vs each family (Holm over
all tests of the dataset), and Friedman average ranks over series with the Nemenyi critical difference.
For TEP it also prints per-fault detection delays and false alarms in normal operation.

usage: python nested_bench.py {har|hasc|tep|skab} [--json out.json]
"""
import json, glob, os, sys
from collections import defaultdict, Counter
import numpy as np
from scipy.stats import wilcoxon, friedmanchisquare, rankdata

ONLINE = ["lp", "swcpd", "newma", "mmd", "pca", "mewma", "bocpd", "icm", "ae"]  # icm, ae: round-2 baselines (E4, E2)
OFFLINE = ["kcp-rbf", "kcp-linear"]
NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def load(ds):
    C = defaultdict(lambda: defaultdict(dict))  # family -> config -> name -> (f1, cov, fp, subject, alarms)
    if ds in ("har", "hasc"):
        for fam, sfx in (("lp", ""), ("lp-rf", "_rf")):  # lp-rf: with the resolution floor (stage4b RES_FLOOR=1)
            for f in (f"results/stage4b_{ds}{sfx}.json", f"results/stage4b_{ds}_dep{sfx}.json"):
                if not os.path.exists(f):
                    continue
                for r in json.load(open(f)):
                    if "error" in r:
                        continue
                    b = f"{r['channels']}|a{r['alpha']:g}|{r['rearm']}"
                    C[fam][b + "|raw"][r["name"]] = (r["f1"], r["cov"], r["fp"], r["subject"], r["alarms"])
                    C[fam][b + "|loc"][r["name"]] = (r["f1_loc"], r["cov_loc"], r["fp_loc"], r["subject"], r["loc"])
        one = f"results/swcpd_grid_{ds}.json"
        files = [one] if os.path.exists(one) else sorted(glob.glob(f"results/swcpd_grid_{ds}_s*of*.json"))
        for f in files:
            for r in json.load(open(f)):
                C["swcpd"][f"q{r['q']:g}|raw"][r["name"]] = (r["f1"], r["cov"], r["fp"], r["subject"], r["alarms"])
                C["swcpd"][f"q{r['q']:g}|loc"][r["name"]] = (r["f1_loc"], r["cov_loc"], r["fp_loc"], r["subject"], r["loc"])
        for r in json.load(open(f"results/offline_{ds}.json")):
            C[r["method"]][f"c{r['c']:.3g}"][r["name"]] = (r["f1"], r["cov"], r["fp"], r["subject"], r["alarms"])
    for f in sorted(glob.glob(f"results/bench_{ds}_*.json")):
        for r in json.load(open(f)):
            C[r["method"]][r["config"]][r["name"]] = (r["f1"], r["cov"], r["fp"], r["subject"], r["alarms"])
    return C


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj


def main(ds, out_json=None, lpvar=None):
    C = load(ds)
    if lpvar:  # compare this LP variant (e.g. lp-rf) as "lp"; the other LP variant is dropped
        if lpvar not in C:
            raise SystemExit(f"no rows for {lpvar}")
        C["lp"] = C.pop(lpvar)
    C.pop("lp-rf", None)  # never rank two LP variants against each other
    names = sorted(set(n for fam in C.values() for cfg in fam.values() for n in cfg))
    subj = {}
    for fam in C.values():
        for cfg in fam.values():
            for n, v in cfg.items():
                subj[n] = v[3]
    subjects = sorted(set(subj.values()))
    fams = [f for f in ONLINE + OFFLINE if f in C]
    sel, picks, ncfg = {}, {}, {}
    for f in fams:
        cfgs = {k: v for k, v in C[f].items() if all(n in v for n in names)}
        ncfg[f] = len(cfgs)
        if not cfgs:
            print(f"  {f}: no configuration covers all {len(names)} series; skipped"); continue
        sel[f], picks[f] = {}, []
        for s in subjects:
            tr = [n for n in names if subj[n] != s]
            best = max(cfgs, key=lambda k: np.mean([cfgs[k][n][0] for n in tr]))
            picks[f].append(best)
            for n in names:
                if subj[n] == s:
                    sel[f][n] = cfgs[best][n]
    fams = [f for f in fams if f in sel]
    print(f"== {ds}: {len(names)} series, {len(subjects)} selection groups; nested selection by F1")
    print(f"{'family':11s} {'type':7s} {'#cfg':>5s} | {'F1':>6s} {'COV':>6s} {'FP':>6s} | most frequent pick")
    summary = {}
    for f in fams:
        x = np.array([sel[f][n][:3] for n in names])
        summary[f] = dict(f1=x[:, 0].mean(), cov=x[:, 1].mean(), fp=x[:, 2].mean())
        print(f"{f:11s} {'offline' if f in OFFLINE else 'online':7s} {ncfg[f]:5d} | {x[:, 0].mean():6.3f} "
              f"{x[:, 1].mean():6.3f} {x[:, 2].mean():6.2f} | {Counter(picks[f]).most_common(1)[0]}")
    tests, labels = [], []
    if "lp" in sel:
        print("-- LP-CPD vs each family: mean difference, LP better/worse, Wilcoxon p (Holm over all rows)")
        rows = []
        for f in fams:
            if f == "lp":
                continue
            for i, k in enumerate(("f1", "cov", "fp")):
                x = np.array([sel["lp"][n][i] for n in names]); y = np.array([sel[f][n][i] for n in names])
                bet = int((x < y).sum() if k == "fp" else (x > y).sum()); wor = int((x > y).sum() if k == "fp" else (x < y).sum())
                p = wilcoxon(x, y).pvalue if np.any(x != y) else 1.0
                tests.append(p); rows.append((f, k, np.mean(x - y), bet, wor))
        adj = holm(tests)
        for (f, k, dmean, bet, wor), p, pa in zip(rows, tests, adj):
            print(f"   {f:11s} {k:4s} diff {dmean:+7.3f}  better/worse {bet:3d}/{wor:3d}  p={p:.2g}  Holm={pa:.2g}")
        summary["_tests"] = [dict(family=f, metric=k, diff=float(dm), better=b, worse=w, p=float(p), holm=float(pa))
                             for (f, k, dm, b, w), p, pa in zip(rows, tests, adj)]
    summary["_n_series"] = len(names)
    summary["_ncfg"] = {f: int(ncfg[f]) for f in fams}
    on = [f for f in fams if f in ONLINE]
    if len(on) >= 3:
        F = np.array([[sel[f][n][0] for f in on] for n in names])
        R = np.array([rankdata(-row) for row in F])  # rank 1 = best F1
        st = friedmanchisquare(*F.T)
        k, N = len(on), len(names)
        cd = NEMENYI_Q05[k] * np.sqrt(k * (k + 1) / (6 * N))
        avg = dict(zip(on, R.mean(0)))
        print(f"-- Friedman over {N} series, {k} online families: chi2={st.statistic:.1f}, p={st.pvalue:.2g}; "
              f"Nemenyi CD(0.05)={cd:.2f}")
        print("   average F1 rank: " + ", ".join(f"{f} {r:.2f}" for f, r in sorted(avg.items(), key=lambda t: t[1])))
        summary["_ranks"] = avg; summary["_cd"] = cd
        summary["_friedman"] = dict(chi2=float(st.statistic), p=float(st.pvalue), k=k, n=N)
    if ds == "tep":
        tep_table(sel, fams, names)
    if out_json:
        json.dump(dict(summary=summary, picks={f: Counter(p).most_common() for f, p in picks.items()}),
                  open(out_json, "w"), default=float, indent=1)


def tep_table(sel, fams, names):
    onset = 160
    print("-- TEP per fault: detection delay in samples (first alarm at/after onset; '-' = never); "
          "'*' marks a false alarm before onset")
    print("fault " + " ".join(f"{f:>8s}" for f in fams))
    det, fa_norm = defaultdict(list), defaultdict(int)
    for n in names:
        cells = []
        for f in fams:
            al = sel[f][n][4]
            if n == "tep00":
                fa_norm[f] += len(al); cells.append(f"{len(al):>7d}a"); continue
            post = [a for a in al if a >= onset]; pre = [a for a in al if a < onset]
            fa_norm[f] += len(pre)
            dly = (post[0] - onset) if post else None
            det[f].append(dly)
            cells.append(f"{('-' if dly is None else str(dly)) + ('*' if pre else ''):>8s}")
        print(f"{n:5s} " + " ".join(cells))
    norm_samples = 960 + 21 * onset
    print("summary: faults detected / median delay / false alarms per 1000 normal samples")
    for f in fams:
        d = [x for x in det[f] if x is not None]
        print(f"   {f:11s} {len(d):2d}/21  median delay {np.median(d) if d else float('nan'):6.1f}  "
              f"FA/1000 {1000 * fa_norm[f] / norm_samples:6.2f}")


if __name__ == "__main__":
    ds = sys.argv[1]
    oj = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    lv = sys.argv[sys.argv.index("--lpvar") + 1] if "--lpvar" in sys.argv else None
    main(ds, oj, lv)
