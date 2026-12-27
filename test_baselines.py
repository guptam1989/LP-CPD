"""Checks for baselines.py: exact MMD scan vs brute force; NEWMA/MEWMA/PCA shapes; conformal threshold rank."""
import numpy as np
from baselines import MMDScan, NEWMA, PCAMon, MEWMA, conformal_threshold, alarms


def brute_mmd(Z, t, B0, N, g):
    Y = Z[t - B0 + 1: t + 1]; R = Z[t - B0 - N * B0 + 1: t - B0 + 1]
    k = lambda A, B: np.exp(-g * ((A[:, None] - B[None]) ** 2).sum(-1))
    kyy, krr, kry = k(Y, Y), k(R, R), k(R, Y)
    n, m = len(Y), len(R)
    return ((kyy.sum() - np.trace(kyy)) / (n * (n - 1)) + (krr.sum() - np.trace(krr)) / (m * (m - 1))
            - 2 * kry.mean())


r = np.random.default_rng(0)
X = r.normal(size=(300, 4)); X[150:, 0] += 2
for B0, N in ((10, 1), (10, 3), (7, 2)):
    m = MMDScan(B0, N).fit(X[:100])
    s = m.score(X)
    Z = (X - m.mu) / m.sd
    ts = [ (N + 1) * B0 - 1, 120, 155, 299]
    err = max(abs(s[t] - brute_mmd(Z, t, B0, N, m.g)) for t in ts)
    assert np.isnan(s[(N + 1) * B0 - 2]) and err < 1e-9, (B0, N, err)
    print(f"MMDScan B0={B0} N={N}: max abs error vs brute force {err:.2e}; mean score pre {np.nanmean(s[:150]):.3f} post {np.mean(s[170:]):.3f}")
for det in (NEWMA(0.2).fit(X[:100]), PCAMon("T2").fit(X[:100]), PCAMon("SPE").fit(X[:100]), MEWMA(0.2).fit(X[:100])):
    s = det.score(X)
    assert s.shape == (300,)
    print(f"{type(det).__name__:7s} pre {np.nanmean(s[:150]):.3f} post {np.nanmean(s[170:]):.3f}")
# conformal threshold: k-th smallest of block maxima
cal = [np.arange(100.0)]  # blocks of 10 -> maxima 9, 19, ..., 99 (m = 10); alpha 0.2 -> k = ceil(11*0.8) = 9 -> 89
assert conformal_threshold(cal, 0.2, 10) == 89.0 and conformal_threshold(cal, 0.05, 10) is None
assert alarms(np.array([0, 2, 2, 0, 2, np.nan, 2]), 1, 2) == [1, 4]
print("all baseline checks passed")
