"""Stage 2 (problem P1): how to combine the dense SW channel and the sparse learned channel.

Setting of the plan's Section 3: d=20, w=50, alpha=0.05, block=100, L=200.
Per seed: one calibration stream (6000 steps), one null test stream (10 blocks),
one sparse-change and one dense-change stream (change at t=150, hit if first alarm in [150,200)).
Raw scores are computed once per stream and shared by every mode.
"""
import json, sys, time
import numpy as np
from multiprocessing import Pool
from lpcpd import LPCPD, raw_scores
from gen import noise, inject

D, W, ALPHA, BLOCK = 20, 50, 0.05, 100
CH = {"sparse": (1, 1.5), "dense": (20, 0.5)}
CONFIGS = [("sw", "max"), ("learned", "max"), ("hybrid", "max"), ("hybrid", "either"), ("hybrid", "minp")]
NAME = {c: (c[0] if c[0] != "hybrid" else "hybrid-" + c[1]) for c in CONFIGS}


def one(args):
    kind, s = args
    r = np.random.default_rng([{"gauss": 1, "t3": 2, "ar0.7": 3, "ar0.3": 4}[kind], 2, s])  # fixed, published seeds
    Xc = noise(kind, 6000, D, r)
    Xn = noise(kind, 1000 + W - 1, D, r)
    Xs = {c: inject(noise(kind, 250, D, r), 150, "mean", k, dl) for c, (k, dl) in CH.items()}
    base = LPCPD(w=W, alpha=ALPHA, block=BLOCK, seed=s).prepare(Xc)
    Sc = base.raw(Xc); Sn = base.raw(Xn); Ss = {c: base.raw(X) for c, X in Xs.items()}
    out = {}
    for cfg in CONFIGS:
        m = LPCPD(w=W, alpha=ALPHA, block=BLOCK, mode=cfg[0], combine=cfg[1], seed=s).fit(Xc, S=Sc)
        z = m.score(Xn, S=Sn)[W - 1:]
        fa = (z[:1000].reshape(10, BLOCK).max(1) > m.h).mean()
        rec = {"fa": float(fa)}
        for c in CH:
            al, _ = m.detect(Xs[c], S=Ss[c])
            hit = [a for a in al if 150 <= a < 200]
            rec[c] = hit[0] - 150 if hit else None
            rec[c + "_pre"] = int(any(a < 150 for a in al))
        out[NAME[cfg]] = rec
    return kind, s, out


def summarise(res, kinds):
    rows = []
    for kind in kinds:
        R = [o for k, s, o in res if k == kind]
        for nm in NAME.values():
            fa = np.array([o[nm]["fa"] for o in R])
            row = {"noise": kind, "mode": nm, "fa": fa.mean(), "fa_se": fa.std(ddof=1) / np.sqrt(len(fa)), "n": len(R)}
            for c in CH:
                v = [o[nm][c] for o in R]
                det = np.array([x is not None for x in v])
                row[c] = det.mean(); row[c + "_se"] = det.std(ddof=1) / np.sqrt(len(det))
                row[c + "_delay"] = float(np.median([x for x in v if x is not None])) if det.any() else np.nan
            rows.append(row)
    return rows


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    kinds = ("gauss", "t3", "ar0.7")
    t0 = time.time()
    with Pool(22) as p:
        res = p.map(one, [(k, s) for k in kinds for s in range(n)], chunksize=2)
    rows = summarise(res, kinds)
    json.dump({"raw": res, "rows": rows}, open("results/stage2_p1.json", "w"), default=float)
    print(f"time {time.time() - t0:.0f}s, {n} seeds per noise")
    print(f"{'noise':6s} {'mode':15s} {'FA/block':>9s} {'sparse det':>11s} {'dense det':>10s}  delay(s/d)")
    for r in rows:
        print(f"{r['noise']:6s} {r['mode']:15s} {r['fa']:9.3f} {r['sparse']:8.2f}±{1.96*r['sparse_se']:.2f} "
              f"{r['dense']:7.2f}±{1.96*r['dense_se']:.2f}  {r['sparse_delay']:.0f}/{r['dense_delay']:.0f}")
