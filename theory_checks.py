"""Numerical checks of the theory in THEORY.md.

V1 (Theorem 2, calibration-conditional law). With m calibration blocks and k = ceil((m+1)(1-a)), the false-alarm
probability of a test block GIVEN the calibration data is distributed as Beta(m+1-k, k) when blocks are i.i.d.
In stage7 (A3) each seed measured the empirical rate on n_test = 200 test blocks, so the predicted law of the
observed rate is the Beta-Binomial(n_test, m+1-k, k) / n_test. Compared with the 200 per-seed rates of each cell.

usage: python theory_checks.py v1
"""
import sys, json
import numpy as np
from scipy import stats


def v1():
    m, a, n_test = 50, 0.05, 200
    k = int(np.ceil((m + 1) * (1 - a)))
    pa, pb = m + 1 - k, k
    bb = stats.betabinom(n_test, pa, pb)
    grid = np.arange(n_test + 1)
    pmf = bb.pmf(grid)
    mean_p = pa / (pa + pb)
    q90 = grid[np.searchsorted(np.cumsum(pmf), 0.9)] / n_test
    q99 = grid[np.searchsorted(np.cumsum(pmf), 0.99)] / n_test
    print(f"m={m}, k={k}: conditional FA ~ Beta({pa},{pb}); mean {mean_p:.4f}, "
          f"observed-rate 90th pct {q90:.3f}, 99th pct {q99:.3f} (Beta-Binomial with {n_test} test blocks)")
    out = json.load(open("results/stage7_calib.json"))
    print(f"{'cell':18s} {'mean':>6s} {'q90':>6s} {'q99':>6s} {'P(>a)':>6s} | chi2 GOF p (binned)")
    rows = []
    for key in sorted(k_ for k_ in out if k_.endswith("|conformal")):
        x = np.round(np.array(out[key]) * n_test).astype(int)
        # chi-square goodness of fit of observed counts to the Beta-Binomial, bins with expected >= 5
        edges = [0, 3, 5, 7, 9, 11, 14, 18, n_test + 1]
        obs = np.histogram(x, bins=edges)[0]
        exp = np.array([pmf[lo:hi].sum() for lo, hi in zip(edges[:-1], edges[1:])]) * len(x)
        chi = ((obs - exp) ** 2 / exp).sum()
        p = stats.chi2.sf(chi, len(obs) - 1)
        rows.append(p)
        print(f"{key.replace('|conformal', ''):18s} {x.mean() / n_test:6.3f} {np.quantile(x, .9) / n_test:6.3f} "
              f"{np.quantile(x, .99) / n_test:6.3f} {np.mean(x / n_test > a):6.3f} | {p:.3f}")
    print(f"predicted          {mean_p:6.3f} {q90:6.3f} {q99:6.3f} {1 - bb.cdf(int(a * n_test)):6.3f}")
    print(f"cells rejecting the Beta-Binomial at 0.05: {sum(p < 0.05 for p in rows)}/{len(rows)}"
          f" (Holm: {sum(p < 0.05 / (len(rows) - i) for i, p in enumerate(sorted(rows)))})")


if __name__ == "__main__":
    {"v1": v1}[sys.argv[1]]()
