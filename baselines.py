"""Online baseline detectors as causal per-step SCORE functions (alarm when score > threshold).

Each class: fit(X_fit) on change-free data, then score(X) -> array aligned with the rows of X (NaN while warming up).
Thresholds are set outside (classic analytic limits, calibration quantiles, or block-max conformal), so every
detector can be run with exactly the same calibration as LP-CPD.

  NEWMA  Keriven, Garreau & Poli (IEEE TSP 2020): difference of a fast and a slow EWMA of random Fourier features.
  MMDScan  sliding two-sample kernel MMD^2 (unbiased) between the current block of B0 samples and the preceding
           N*B0 samples, in the spirit of the Scan-B statistic (Li, Xie, Dai & Song, Sequential Analysis 2019);
           exact O(T (N+1) B0).
  PCAMon  PCA process monitoring: Hotelling T^2 and SPE (Q) statistics, with the classic 99% limits
          (F-distribution for T^2, Jackson-Mudholkar for SPE).
  MEWMA  multivariate EWMA chart (Lowry et al. 1992) on PCA-whitened data, asymptotic covariance.
"""
import numpy as np
from scipy import stats
from scipy.signal import lfilter


def _standardiser(X):
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)  # constant columns stay centred, unscaled
    return mu, sd


def median_bandwidth(Z, seed=0, n=1000):
    r = np.random.default_rng(seed)
    S = Z[r.choice(len(Z), min(n, len(Z)), replace=False)]
    d2 = ((S[:, None, :] - S[None, :, :]) ** 2).sum(-1)
    return float(np.sqrt(np.median(d2[d2 > 0])))


class NEWMA:
    def __init__(self, lam_fast, ratio=4.0, D=256, seed=0):
        self.lf, self.ls, self.D, self.seed = lam_fast, lam_fast / ratio, D, seed

    def fit(self, X):
        self.mu, self.sd = _standardiser(X)
        Z = (X - self.mu) / self.sd
        r = np.random.default_rng(self.seed)
        self.W = r.normal(size=(Z.shape[1], self.D)) / median_bandwidth(Z, self.seed)
        self.b = r.uniform(0, 2 * np.pi, self.D)
        return self

    def score(self, X):
        F = np.sqrt(2.0 / self.D) * np.cos(((X - self.mu) / self.sd) @ self.W + self.b)
        zi = lambda lam: lfilter([lam], [1, -(1 - lam)], F, axis=0, zi=(1 - lam) * F[:1])[0]
        s = np.linalg.norm(zi(self.lf) - zi(self.ls), axis=1)
        s[: int(np.ceil(1 / self.ls))] = np.nan
        return s


class MMDScan:
    def __init__(self, B0, N=1, seed=0):
        self.B0, self.N, self.seed = B0, N, seed

    def fit(self, X):
        self.mu, self.sd = _standardiser(X)
        self.g = 1.0 / (2 * median_bandwidth((X - self.mu) / self.sd, self.seed) ** 2)
        return self

    def score(self, X):
        Z = ((X - self.mu) / self.sd).astype(np.float64)
        T, B0, N = len(Z), self.B0, self.N
        nR = N * B0
        Lmax = (N + 1) * B0 - 1
        s = np.full(T, np.nan)
        if T <= Lmax:
            return s
        t = np.arange(Lmax, T)  # times with a full reference + current block
        syy = np.zeros(len(t)); srr = np.zeros(len(t)); sry = np.zeros(len(t))
        for l in range(1, Lmax + 1):
            k = np.zeros(T)
            k[l:] = np.exp(-self.g * ((Z[l:] - Z[:-l]) ** 2).sum(1))  # k(z_s, z_{s-l}) at index s
            C = np.concatenate([[0.0], np.cumsum(k)])            # C[i] = sum k[:i]
            seg = lambda lo, hi: np.where(hi >= lo, C[np.maximum(hi, lo - 1) + 1] - C[lo], 0.0)
            if l <= B0 - 1:   # both ends in the current block [t-B0+1, t]
                syy += seg(t - B0 + 1 + l, t)
            if l <= nR - 1:   # both ends in the reference [t-B0-nR+1, t-B0]
                srr += seg(t - B0 - nR + 1 + l, t - B0)
            # s in current block, s-l in reference
            sry += seg(np.maximum(t - B0 + 1, t - B0 - nR + 1 + l), np.minimum(t, t - B0 + l))
        s[t] = 2 * syy / (B0 * (B0 - 1)) + 2 * srr / (nR * (nR - 1)) - 2 * sry / (nR * B0)
        return s


class PCAMon:
    def __init__(self, stat="T2SPE", var=0.9):
        self.stat, self.var = stat, var

    def fit(self, X):
        self.mu, self.sd = _standardiser(X)
        Z = (X - self.mu) / self.sd
        n = len(Z)
        _, S, Vt = np.linalg.svd(Z, full_matrices=False)
        lam = S ** 2 / (n - 1)
        k = int(np.searchsorted(np.cumsum(lam) / lam.sum(), self.var) + 1)
        k = min(k, len(lam) - 1)
        self.P, self.lam = Vt[:k].T, lam[:k]
        a = 0.01  # classic 99% limits
        self.t2_lim = k * (n - 1) * (n + 1) / (n * (n - k)) * stats.f.ppf(1 - a, k, n - k)
        th = [np.sum(lam[k:] ** i) for i in (1, 2, 3)]
        h0 = 1 - 2 * th[0] * th[2] / (3 * th[1] ** 2)
        ca = stats.norm.ppf(1 - a)
        self.spe_lim = th[0] * (ca * np.sqrt(2 * th[1] * h0 ** 2) / th[0] + 1
                                + th[1] * h0 * (h0 - 1) / th[0] ** 2) ** (1 / h0)
        return self

    def parts(self, X):
        Z = (X - self.mu) / self.sd
        Tm = Z @ self.P
        return (Tm ** 2 / self.lam).sum(1), ((Z - Tm @ self.P.T) ** 2).sum(1)

    def score(self, X):
        """Statistic normalised by its classic 99% limit, so the classic rule is 'score > 1'."""
        t2, spe = self.parts(X)
        t2, spe = t2 / self.t2_lim, spe / self.spe_lim
        return {"T2": t2, "SPE": spe, "T2SPE": np.maximum(t2, spe)}[self.stat]


class MEWMA:
    def __init__(self, lam=0.2, var=0.99, kmax=50):
        self.lam, self.var, self.kmax = lam, var, kmax

    def fit(self, X):
        self.mu, self.sd = _standardiser(X)
        Z = (X - self.mu) / self.sd
        _, S, Vt = np.linalg.svd(Z, full_matrices=False)
        lam = S ** 2 / (len(Z) - 1)
        k = min(self.kmax, int(np.searchsorted(np.cumsum(lam) / lam.sum(), self.var) + 1), len(lam))
        self.Wh = Vt[:k].T / np.sqrt(lam[:k])
        return self

    def score(self, X):
        Y = ((X - self.mu) / self.sd) @ self.Wh
        Zt = lfilter([self.lam], [1, -(1 - self.lam)], Y, axis=0)
        s = (2 - self.lam) / self.lam * (Zt ** 2).sum(1)
        s[: int(np.ceil(2 / self.lam))] = np.nan
        return s


# ---------------------------------------------------------------- thresholds and alarms
def blockmax(s, B):
    s = s[~np.isnan(s)]
    m = len(s) // B
    return s[: m * B].reshape(m, B).max(1)


def conformal_threshold(cal_scores, alpha, B):
    """k-th smallest calibration block maximum, k = ceil((m+1)(1-alpha)); None if too few blocks."""
    bm = np.concatenate([blockmax(s, B) for s in cal_scores])
    m = len(bm)
    k = int(np.ceil((m + 1) * (1 - alpha)))
    return None if k > m else float(np.sort(bm)[k - 1])


def alarms(s, thr, refractory):
    out, quiet = [], -1
    for t in np.flatnonzero(np.nan_to_num(s, nan=-np.inf) > thr):
        if t > quiet:
            out.append(int(t)); quiet = t + refractory
    return out
