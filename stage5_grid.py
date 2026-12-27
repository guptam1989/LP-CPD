"""Synthetic grid (plan Section 5): d in {5,20,100} x share changed {1 feature, 10%, 100%} x change type
{mean, var, corr} x noise {gauss, t3, ar0.3}, w=100, alpha=0.05, block=100. Detectors share raw scores:
  sw (SWCPD-like dense channel, block-calibrated) | sw+mean (plan's hybrid) | sw+mean+scale (v2)
Change sizes are fixed per type so the dense baseline ranges from weak to strong across d.
n seeds per cell; hit = first alarm in [tau, tau+w).
"""
import json, sys, time, itertools
import numpy as np
from multiprocessing import Pool
from lpcpd2 import LPCPD2
from gen import noise, inject

W, ALPHA, BLOCK = 100, 0.05, 100
SIZE = {"mean": 0.6, "var": 0.6, "corr": 0.7}
CHS = [("sw",), ("sw", "mean"), ("sw", "mean", "scale"), ("sw", "mean", "scale", "dep")]
KID = {"gauss": 1, "t3": 2, "ar0.3": 4}


def nfeat(d, share):
    return {"one": 1, "10%": max(2, d // 10), "all": d}[share]


def one(args):
    d, kind, s = args
    r = np.random.default_rng([KID[kind], 5, d, s])
    Xc = noise(kind, 11000, d, r)
    Xn = noise(kind, 1000 + W - 1, d, r)
    base = LPCPD2(w=W, block=BLOCK, seed=s).prepare(d, with_dep=True)
    Sc = base.raw(Xc); Sn = base.raw(Xn)
    tau = 3 * W
    streams = {}
    for ct, sh in itertools.product(SIZE, ("one", "10%", "all")):
        k = nfeat(d, sh)
        if ct == "corr" and k < 2:
            continue
        X = inject(noise(kind, 5 * W, d, r), tau, ct, k, SIZE[ct])
        streams[(ct, sh)] = (X, base.raw(X))
    out = {}
    for ch in CHS:
        m = LPCPD2(w=W, block=BLOCK, alpha=ALPHA, channels=ch, seed=s).fit(Xc, S=Sc)
        z = m.score(Xn, S=Sn)
        z = z[~np.isnan(z)][:1000]
        rec = {"fa": float((z.reshape(10, BLOCK).max(1) > 1.0).mean())}
        for key, (X, S) in streams.items():
            al, _ = m.detect(X, S=S)
            rec["|".join(key)] = any(tau <= a < tau + W for a in al)
        out["+".join(ch)] = rec
    return d, kind, s, out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    jobs = [(d, k, s) for d in (5, 20, 100) for k in KID for s in range(n)]
    t0 = time.time()
    with Pool(22) as p:
        res = p.map(one, jobs, chunksize=2)
    json.dump(res, open("results/stage5b_grid.json", "w"))
    print(f"time {time.time() - t0:.0f}s, {n} seeds per cell; detection rate (FA per block in last column)")
    keys = [k for k in res[0][3]["sw"] if k != "fa"]
    for d in (5, 20, 100):
        for kind in KID:
            R = [o for dd, kk, s, o in res if dd == d and kk == kind]
            print(f"\n d={d} {kind}: " + " ".join(f"{k:>10s}" for k in keys) + "      FA")
            for ch in R[0]:
                print(f"  {ch:15s}" + " ".join(f"{np.mean([o[ch][k] for o in R]):10.2f}" for k in keys)
                      + f"  {np.mean([o[ch]['fa'] for o in R]):6.3f}")


