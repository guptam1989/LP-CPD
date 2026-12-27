"""Inductive conformal martingale (ICM) change detector of Volkhonskiy, Burnaev, Nouretdinov, Gammerman & Vovk,
"Inductive conformal martingales for change-point detection", COPA 2017, PMLR 60:1-22 (arXiv 1706.03415), as an
online baseline (presubmission audit round 2, experiment E4).

As in the paper (Sec. 3.3-3.6, 5.1):
  * non-conformity score alpha_n: mean Euclidean distance of the (standardised) observation to its k = 7 nearest
    neighbours in a fixed training set of m = 200 change-free observations (kNN NCM, k = 7, m = 200);
  * p-value p_n = (#{i <= n: alpha_i > alpha_n} + U_n #{i <= n: alpha_i = alpha_n}) / n over the scores observed since
    the detector (re)started, U_n ~ U[0, 1] (eq. 1 / Algorithm 1);
  * betting function g: "mix" = int_0^1 eps p^(eps-1) d eps, "const" = 1.5 on [0, 0.5) and 0.5 on [0.5, 1], or "kde" =
    Gaussian kernel density of the last L = 100 p-values, reflected at 0 and 1, cropped to [0, 1] and normalised;
    the paper's "precomputed kernel" betting needs an example change and is not used (calibration data are change-free);
  * statistic C_n = max(0, C_{n-1} + log g(p_n)) (eq. 9), alarm when C_n exceeds h (paper: C_n >= h; strict here,
    as for every baseline, so that a conformal threshold at a tied value 0 does not alarm on every step).
Choices made here (not specified by the paper):
  * after an alarm the detector restarts: score history, p-value history and C are reset, so each segment between
    alarms is monitored afresh; the same restart applies at the start of every calibration segment and test series;
  * the KDE bandwidth is Silverman's rule on the window (floored at 0.02), and g = 1 (no bet) until 10 p-values exist;
  * own threshold rule "arl{a}": h = log(B / a). For i.i.d. data the p-values are i.i.d. uniform (paper, Theorem 1),
    so S_n = prod g(p_i) is a test martingale; the CUSUM-type rule e^{C_n} >= A alarms no earlier than the
    Shiryaev-Roberts rule with the same A, whose mean time to false alarm is >= A. A = B / a therefore matches a
    nominal a false alarms per block of B steps; the bound holds only for i.i.d. data, which the real streams are not.
"""
import bisect
import math
import zlib

import numpy as np
from scipy.special import ndtr

K_NN, M_TRAIN, L_KDE, MIN_KDE = 7, 200, 100, 10
BETS = ("mix", "const", "kde")


def _log_mix(p):
    """log of int_0^1 eps p^(eps-1) d eps = (1 - p + p ln p) / (p ln^2 p)."""
    L = math.log(p)
    if L > -1e-6:  # p -> 1: the integral tends to 1/2
        return math.log(0.5)
    return math.log((1.0 - p + p * L) / (p * L * L))


def _log_kde(p, prev):
    """log of the reflected Gaussian KDE of the previous p-values, cropped to [0, 1] and normalised."""
    x = np.asarray(prev)
    n = len(x)
    sd = x.std()
    h = max(0.02, 1.06 * (sd if sd > 0 else 0.289) * n ** -0.2)
    c = np.concatenate([x, -x, 2.0 - x])  # reflections at 0 and 1
    dens = np.exp(-0.5 * ((p - c) / h) ** 2).sum() / (n * h * math.sqrt(2 * math.pi))
    # mass of the reflected mixture on [0, 1]: each kernel's mass inside [0, 1]
    mass = (ndtr((1.0 - c) / h) - ndtr((0.0 - c) / h)).sum() / n
    return math.log(max(dens / mass, 1e-300))


def seed_of(name):
    return zlib.crc32(str(name).encode())


class ICM:
    def __init__(self, bet="mix", k=K_NN, m=M_TRAIN, seed=0):
        assert bet in BETS
        self.bet, self.k, self.m, self.seed = bet, k, m, seed

    def fit(self, X):
        mu, sd = X.mean(0), X.std(0)
        self.mu, self.sd = mu, np.where(sd < 1e-8, 1.0, sd)
        r = np.random.default_rng(self.seed)
        idx = r.permutation(len(X))[: self.m]  # "randomly shuffle the training set" (Algorithm 1)
        self.T = (X[idx] - self.mu) / self.sd
        return self

    def ncm(self, X):
        """kNN non-conformity score of every row of X against the fixed training set."""
        Z = (X - self.mu) / self.sd
        out = np.empty(len(Z))
        k = min(self.k, len(self.T))
        t2 = (self.T ** 2).sum(1)
        for i in range(0, len(Z), 4096):
            z = Z[i:i + 4096]
            D2 = (z ** 2).sum(1)[:, None] + t2[None] - 2.0 * z @ self.T.T
            D = np.sqrt(np.maximum(D2, 0.0))
            out[i:i + 4096] = np.partition(D, k - 1, axis=1)[:, :k].mean(1)
        return out

    def run(self, a, h=np.inf, refractory=0, useed=0):
        """Sequential ICM on scores a. Returns (C, alarms): C_n before any restart effect of later alarms is the
        statistic since the last restart; alarms restart the detector. With h = inf: plain statistic, no alarms."""
        U = np.random.default_rng(useed).random(len(a))
        C = np.empty(len(a))
        hist, pv = [], []
        c, quiet, out = 0.0, -1, []
        for t in range(len(a)):
            x = a[t]
            lo = bisect.bisect_left(hist, x)
            hi = bisect.bisect_right(hist, x)
            n = len(hist) + 1
            p = ((n - 1 - hi) + U[t] * (hi - lo + 1)) / n
            p = min(max(p, 1e-300), 1.0)
            bisect.insort(hist, x)
            if self.bet == "mix":
                lg = _log_mix(p)
            elif self.bet == "const":
                lg = math.log(1.5) if p < 0.5 else math.log(0.5)
            else:
                lg = _log_kde(p, pv[-L_KDE:]) if len(pv) >= MIN_KDE else 0.0
                pv.append(p)
            c = max(0.0, c + lg)
            C[t] = c
            if c > h and t > quiet:  # strict, as baselines.alarms (the conformal rule's event is "exceeds")
                out.append(t)
                quiet = t + refractory
                hist, pv, c = [], [], 0.0  # restart
        return C, out
