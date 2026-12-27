"""Offline reference baselines (they see the whole series, so they are an upper-reference, not online rivals):
kernel change-point detection (KCP, ruptures KernelCPD + PELT) with RBF (median-heuristic bandwidth) and
linear kernels, over a grid of penalties c * scale * log(T); the penalty is later chosen by nested LOSO
selection in nested.py exactly like the online methods' hyperparameters.

usage: python stage6_offline.py {har|hasc}
"""
import os, sys, json, time
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "SWCPD_Code"))
import data
from stage4_real import metrics, MARGIN

C_GRID = np.logspace(-2, 2, 13)
JUMP = {"har": 1, "hasc": 25}
MIN_SIZE = {"har": 3, "hasc": 100}


def job(args):
    ds, i = args
    import ruptures as rpt
    s = (data.load_har() if ds == "har" else data.load_hasc())[i]
    X = s["X"].astype(np.float64)
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    T, d = X.shape
    r = np.random.default_rng(i)
    sub = X[r.choice(T, min(T, 1000), replace=False)]
    d2 = ((sub[:, None, :] - sub[None, :, :]) ** 2).sum(-1)
    gamma = 1.0 / np.median(d2[d2 > 0])
    out = []
    for kern, params, scale in (("rbf", {"gamma": gamma}, 1.0), ("linear", {}, float(d))):
        t0 = time.time()
        algo = rpt.KernelCPD(kernel=kern, params=params, min_size=MIN_SIZE[ds], jump=JUMP[ds]).fit(X)
        for c in C_GRID:
            al = [int(b) for b in algo.predict(pen=c * scale * np.log(T))[:-1]]
            rec = metrics(s["cps"], al, T, MARGIN[ds])
            rec.update(name=s["name"], subject=str(s["subject"]), method=f"kcp-{kern}", c=float(c), alarms=al,
                       sec=time.time() - t0)
            out.append(rec)
    return out


if __name__ == "__main__":
    ds = sys.argv[1]
    n = len(data.load_har() if ds == "har" else data.load_hasc())
    t0 = time.time()
    with Pool(23) as p:
        res = p.map(job, [(ds, i) for i in range(n)], chunksize=1)
    rows = [r for o in res for r in o]
    json.dump(rows, open(f"results/offline_{ds}.json", "w"), default=float)
    print(f"{ds}: {n} series, {time.time() - t0:.0f}s")
    print(f"{'method':12s} {'c':>8s} | {'F1':>5s} {'COV':>5s} {'FP':>5s}")
    for m in ("kcp-rbf", "kcp-linear"):
        for c in C_GRID:
            R = [r for r in rows if r["method"] == m and r["c"] == c]
            print(f"{m:12s} {c:8.3f} | {np.mean([r['f1'] for r in R]):5.3f} {np.mean([r['cov'] for r in R]):5.3f} "
                  f"{np.mean([r['fp'] for r in R]):5.2f}")
