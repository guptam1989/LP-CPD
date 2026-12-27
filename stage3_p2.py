"""Stage 3 (problem P2): autocorrelation. Residual inputs (none / AR(1) / AR(2) whitening fitted on
calibration data only) crossed with window length w in {50, 100, 200}.

Change at tau = 3w in a stream of length 5w; hit = first alarm in [tau, tau + w).
d=20, alpha=0.05, block=100, L=200. 200 seeds per cell. Modes: sw, learned, hybrid-either.
"""
import json, sys, time
import numpy as np
from multiprocessing import Pool
from lpcpd import LPCPD
from gen import noise, inject

D, ALPHA, BLOCK = 20, 0.05, 100
CH = {"sparse": (1, 1.5), "dense": (20, 0.5)}
CONFIGS = [("sw", "max"), ("learned", "max"), ("hybrid", "either")]
NAME = {c: (c[0] if c[0] != "hybrid" else "hybrid-" + c[1]) for c in CONFIGS}
KID = {"gauss": 1, "t3": 2, "ar0.7": 3, "ar0.3": 4}


def one(args):
    kind, w, wh, s = args
    r = np.random.default_rng([KID[kind], 3, w, s])  # same data across whitening levels
    Xc = noise(kind, 7000, D, r)
    Xn = noise(kind, 1000 + w - 1 + 2, D, r)
    tau, T = 3 * w, 5 * w
    Xs = {c: inject(noise(kind, T, D, r), tau, "mean", k, dl) for c, (k, dl) in CH.items()}
    base = LPCPD(w=w, alpha=ALPHA, block=BLOCK, whiten=wh, seed=s).prepare(Xc)
    Sc = base.raw(Xc); Sn = base.raw(Xn); Ss = {c: base.raw(X) for c, X in Xs.items()}
    out = {}
    for cfg in CONFIGS:
        m = LPCPD(w=w, alpha=ALPHA, block=BLOCK, mode=cfg[0], combine=cfg[1], whiten=wh, seed=s).fit(Xc, S=Sc)
        z = m.score(Xn, S=Sn)
        z = z[~np.isnan(z)][:1000]
        rec = {"fa": float((z.reshape(10, BLOCK).max(1) > m.h).mean())}
        for c in CH:
            al, _ = m.detect(Xs[c], S=Ss[c])
            hit = [a for a in al if tau <= a < tau + w]
            rec[c] = hit[0] - tau if hit else None
        out[NAME[cfg]] = rec
    return kind, w, wh, s, out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    kinds, ws, whs = ("ar0.7", "ar0.3", "gauss"), (50, 100, 200), (0, 1, 2)
    jobs = [(k, w, wh, s) for k in kinds for w in ws for wh in whs for s in range(n)]
    t0 = time.time()
    with Pool(22) as p:
        res = p.map(one, jobs, chunksize=2)
    json.dump(res, open("results/stage3_p2.json", "w"))
    print(f"time {time.time() - t0:.0f}s, {n} seeds per cell")
    print(f"{'noise':6s} {'w':>4s} {'AR':>3s} {'mode':14s} {'FA/blk':>7s} {'sparse':>7s} {'dense':>7s}")
    for k in kinds:
        for w in ws:
            for wh in whs:
                R = [o for kk, ww, hh, s, o in res if (kk, ww, hh) == (k, w, wh)]
                for nm in NAME.values():
                    fa = np.mean([o[nm]["fa"] for o in R])
                    sp = np.mean([o[nm]["sparse"] is not None for o in R])
                    de = np.mean([o[nm]["dense"] is not None for o in R])
                    print(f"{k:6s} {w:4d} {wh:3d} {nm:14s} {fa:7.3f} {sp:7.2f} {de:7.2f}")
