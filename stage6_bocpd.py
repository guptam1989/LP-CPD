"""Online baseline: Bayesian online change-point detection (Adams & MacKay 2007), diagonal Normal-Gamma
model (Student-t predictive per dimension), run length truncated at R. Data standardised (and, for HAR,
PCA-projected to 20 dims) with statistics of the OTHER subjects only, as for LP-CPD.

Online alarm rule: at time t, if P(r_t < m | x_1:t) > p_thr, raise an alarm located at t - MAP(r_t)
(the change estimated by the run-length posterior), then stay silent for `m` steps.
Grid: hazard 1/lambda x p_thr; selected by nested LOSO in nested.py.

usage: python stage6_bocpd.py {har|hasc}
"""
import os, sys, json, time
import numpy as np
from multiprocessing import Pool
from scipy.special import gammaln

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "SWCPD_Code"))
import data
from stage4_real import metrics, MARGIN

GRID = {"har": dict(lam=(10, 25, 50, 100, 250), pthr=(0.3, 0.5, 0.7, 0.9), m=5, R=400),
        "hasc": dict(lam=(500, 1000, 2500, 5000, 10000), pthr=(0.3, 0.5, 0.7, 0.9), m=100, R=2000)}


def bocpd_probs(X, lam, R, m):
    """Return per-step P(r_t < m) and MAP run length."""
    T, d = X.shape
    H = 1.0 / lam
    k0, a0, b0, mu0 = 1.0, 1.0, 1.0, 0.0
    logp = np.array([0.0])  # log run-length posterior, length = current number of run lengths
    mu = np.full((1, d), mu0); kap = np.array([k0]); al = np.array([a0]); be = np.full((1, d), b0)
    pshort = np.empty(T); rmap = np.empty(T, dtype=int)
    for t in range(T):
        x = X[t]
        # Student-t predictive per run length (sum over independent dims)
        scale2 = be * (kap[:, None] + 1) / (al[:, None] * kap[:, None])
        nu = 2 * al[:, None]
        z = (x - mu) ** 2 / scale2
        lpred = (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * nu * scale2)
                 - (nu + 1) / 2 * np.log1p(z / nu)).sum(1)
        grow = logp + lpred + np.log1p(-H)
        cp = np.logaddexp.reduce(logp + lpred + np.log(H))
        logp = np.concatenate([[cp], grow])
        logp -= np.logaddexp.reduce(logp)
        # posterior update of sufficient statistics (prepend the prior for r = 0)
        mu_n = (kap[:, None] * mu + x) / (kap[:, None] + 1)
        be_n = be + kap[:, None] * (x - mu) ** 2 / (2 * (kap[:, None] + 1))
        mu = np.vstack([np.full((1, d), mu0), mu_n]); be = np.vstack([np.full((1, d), b0), be_n])
        kap = np.concatenate([[k0], kap + 1]); al = np.concatenate([[a0], al + 0.5])
        if len(logp) > R:  # truncate, renormalise
            logp, mu, be, kap, al = logp[:R], mu[:R], be[:R], kap[:R], al[:R]
            logp -= np.logaddexp.reduce(logp)
        p = np.exp(logp)
        pshort[t] = p[:m].sum(); rmap[t] = int(np.argmax(p))
    return pshort, rmap


def job(args):
    ds, i = args
    g = GRID[ds]
    seqs = data.load_har() if ds == "har" else data.load_hasc()
    s = seqs[i]
    other = np.vstack([q["X"] for q in seqs if q["subject"] != s["subject"]])
    mu, sd = other.mean(0), other.std(0) + 1e-9
    X = (s["X"] - mu) / sd
    if ds == "har":  # PCA on other subjects only, then re-standardise the components
        Zo = (other - mu) / sd
        U = np.linalg.svd(Zo[::5], full_matrices=False)[2][:20].T
        pz = Zo @ U
        X = (X @ U - pz.mean(0)) / (pz.std(0) + 1e-9)
    out = []
    for lam in g["lam"]:
        t0 = time.time()
        ps, rmap = bocpd_probs(X, lam, g["R"], g["m"])
        for pt in g["pthr"]:
            al, last = [], -10 ** 9
            for t in range(len(X)):
                if ps[t] > pt and t - last >= g["m"]:
                    al.append(max(0, t - int(rmap[t]))); last = t
            al = sorted(set(al))
            rec = metrics(s["cps"], al, len(X), MARGIN[ds])
            rec.update(name=s["name"], subject=str(s["subject"]), method="bocpd", c=f"{lam}/{pt}", alarms=al,
                       sec=time.time() - t0)
            out.append(rec)
    return out


if __name__ == "__main__":
    ds = sys.argv[1]
    n = len(data.load_har() if ds == "har" else data.load_hasc())
    t0 = time.time()
    with Pool(min(23, n)) as p:
        res = p.map(job, [(ds, i) for i in range(n)], chunksize=1)
    rows = [r for o in res for r in o]
    json.dump(rows, open(f"results/bocpd_{ds}.json", "w"), default=float)
    print(f"{ds}: {n} series, {time.time() - t0:.0f}s")
    for c in sorted(set(r["c"] for r in rows), key=lambda c: tuple(map(float, c.split("/")))):
        R = [r for r in rows if r["c"] == c]
        print(f"bocpd {c:>10s} | F1 {np.mean([r['f1'] for r in R]):5.3f} COV {np.mean([r['cov'] for r in R]):5.3f} "
              f"FP {np.mean([r['fp'] for r in R]):5.2f}")
