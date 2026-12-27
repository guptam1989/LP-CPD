"""Ablation A3: same trimmed sliced-Wasserstein score, three ways to set the alarm threshold.

  gamma-step : Gamma (method of moments) fitted to per-step calibration scores, 1-alpha quantile
               (SWCPD's per-step logic; no correction for scanning many steps)
  gamma-bmax : Gamma (MoM) fitted to calibration block maxima, 1-alpha quantile (parametric block-max)
  conformal  : order statistic ceil((m+1)(1-alpha)) of calibration block maxima (LP-CPD)

Target: P(any alarm in a block of B steps) <= alpha on fresh change-free data from the same process.
Reports the empirical block false-alarm rate and the excess over alpha.

usage: python stage7_calib_ablation.py [seeds]
"""
import sys, json, time, itertools
import numpy as np
from multiprocessing import Pool
from scipy.stats import gamma as G
import gen
from lpcpd2 import LPCPD2

W, B, ALPHA, TCAL, TTEST = 100, 100, 0.05, 5100, 20100
DIMS = (5, 20, 100)
NOISE = ("gauss", "t3", "ar0.3", "ar0.7")


def gq(x, a):
    m, v = np.mean(x), np.var(x)
    return G.ppf(1 - a, m * m / v, scale=v / m)


def bmax(s):
    s = s[~np.isnan(s)]
    n = len(s) // B
    return s[:n * B].reshape(n, B).max(1)


def job(args):
    d, kind, seed = args
    r = np.random.default_rng([{"gauss": 1, "t3": 2, "ar0.3": 4, "ar0.7": 3}[kind], d, seed])
    m = LPCPD2(w=W, L=500, block=B, channels=("sw",), seed=seed).prepare(d)
    sc = m.raw(gen.noise(kind, TCAL, d, r))[:, 0]
    st = m.raw(gen.noise(kind, TTEST, d, r))[:, 0]
    bc, bt = bmax(sc), bmax(st)
    k = int(np.ceil((len(bc) + 1) * (1 - ALPHA))) - 1
    thr = {"gamma-step": gq(sc[~np.isnan(sc)], ALPHA), "gamma-bmax": gq(bc, ALPHA), "conformal": np.sort(bc)[k]}
    return d, kind, {n: float(np.mean(bt > t)) for n, t in thr.items()}


if __name__ == "__main__":
    S = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    t0 = time.time()
    with Pool(23) as p:
        res = p.map(job, list(itertools.product(DIMS, NOISE, range(S))), chunksize=4)
    out = {}
    for d, kind, fa in res:
        for n, v in fa.items():
            out.setdefault(f"{d}|{kind}|{n}", []).append(v)
    json.dump(out, open("results/stage7_calib.json", "w"))
    print(f"{time.time() - t0:.0f}s, {S} seeds; block false-alarm rate (target {ALPHA}), mean [90th pct over seeds]")
    print(f"{'d':>4s} {'noise':6s} | " + " | ".join(f"{n:>17s}" for n in ("gamma-step", "gamma-bmax", "conformal")))
    for d, kind in itertools.product(DIMS, NOISE):
        cells = [out[f"{d}|{kind}|{n}"] for n in ("gamma-step", "gamma-bmax", "conformal")]
        print(f"{d:4d} {kind:6s} | " + " | ".join(f"{np.mean(c):6.3f} [{np.quantile(c, .9):5.3f}]   " for c in cells))
