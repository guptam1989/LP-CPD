"""Ablation A3b: calibrate on real change-free blocks, or on blocks simulated from a null model fitted to them?

Same data, statistic and order statistic as stage7_calib_ablation.py (the calibration and test streams are regenerated
from the same seeds, so the 'conformal' column must reproduce stage 7 exactly). Only the source of the m calibration
block maxima changes:
  conformal : the m real calibration blocks (LP-CPD)
  sim-iid   : m blocks simulated from N(mean, covariance) fitted to the calibration stream (i.i.d. Gaussian null)
  sim-ar1   : m blocks simulated from a Gaussian AR(1) per coordinate with correlated innovations, fitted by
              lag-1 autocorrelation (well specified for the Gaussian and AR noise, not for Student-t tails)
Each rule takes the order statistic ceil((m+1)(1-alpha)) of its block maxima; the test is the block false-alarm
rate on an independent change-free stream of 200 blocks.

usage: python stage7b_sim.py [seeds]
"""
import sys, json, time, itertools
import numpy as np
from multiprocessing import Pool
import gen
from lpcpd2 import LPCPD2

W, B, ALPHA, TCAL, TTEST = 100, 100, 0.05, 5100, 20100   # as in stage7_calib_ablation.py
DIMS = (5, 20, 100)
NOISE = ("gauss", "t3", "ar0.3", "ar0.7")
SEED_ID = {"gauss": 1, "t3": 2, "ar0.3": 4, "ar0.7": 3}


def bmax(s):
    s = s[~np.isnan(s)]
    n = len(s) // B
    return s[:n * B].reshape(n, B).max(1)


def sim_iid(X, T, r):
    mu, C = X.mean(0), np.cov(X, rowvar=False).reshape(X.shape[1], X.shape[1])
    Lc = np.linalg.cholesky(C + 1e-10 * np.eye(len(C)))
    return mu + r.normal(size=(T, len(mu))) @ Lc.T


def sim_ar1(X, T, r, burn=200):
    mu = X.mean(0); Y = X - mu
    phi = (Y[1:] * Y[:-1]).sum(0) / (Y[:-1] ** 2).sum(0)
    E = Y[1:] - phi * Y[:-1]
    Lc = np.linalg.cholesky(np.cov(E, rowvar=False).reshape(len(mu), len(mu)) + 1e-10 * np.eye(len(mu)))
    e = r.normal(size=(T + burn, len(mu))) @ Lc.T
    x = np.zeros_like(e)
    for t in range(1, T + burn):
        x[t] = phi * x[t - 1] + e[t]
    return mu + x[burn:]


def job(args):
    d, kind, seed = args
    r = np.random.default_rng([SEED_ID[kind], d, seed])          # identical draws to stage 7
    m = LPCPD2(w=W, L=500, block=B, channels=("sw",), seed=seed).prepare(d)
    Xc = gen.noise(kind, TCAL, d, r)
    sc = m.raw(Xc)[:, 0]
    st = m.raw(gen.noise(kind, TTEST, d, r))[:, 0]
    rs = np.random.default_rng([97, SEED_ID[kind], d, seed])      # separate stream for the simulations
    bc = {"conformal": bmax(sc),
          "sim-iid": bmax(m.raw(sim_iid(Xc, TCAL, rs))[:, 0]),
          "sim-ar1": bmax(m.raw(sim_ar1(Xc, TCAL, rs))[:, 0])}
    bt = bmax(st)
    out = {}
    for name, b in bc.items():
        k = int(np.ceil((len(b) + 1) * (1 - ALPHA))) - 1
        out[name] = float(np.mean(bt > np.sort(b)[k]))
    return d, kind, out


if __name__ == "__main__":
    S = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    t0 = time.time()
    with Pool(23) as p:
        res = p.map(job, list(itertools.product(DIMS, NOISE, range(S))), chunksize=4)
    out = {}
    for d, kind, fa in res:
        for n, v in fa.items():
            out.setdefault(f"{d}|{kind}|{n}", []).append(v)
    json.dump(out, open("results/stage7b_sim.json", "w"))
    print(f"{time.time() - t0:.0f}s, {S} seeds; block false-alarm rate (target {ALPHA}), mean [90th pct over seeds]")
    rules = ("conformal", "sim-iid", "sim-ar1")
    print(f"{'d':>4s} {'noise':6s} | " + " | ".join(f"{n:>15s}" for n in rules))
    for d, kind in itertools.product(DIMS, NOISE):
        cells = [out[f"{d}|{kind}|{n}"] for n in rules]
        print(f"{d:4d} {kind:6s} | " + " | ".join(f"{np.mean(c):6.3f} [{np.quantile(c, .9):5.3f}] " for c in cells))
