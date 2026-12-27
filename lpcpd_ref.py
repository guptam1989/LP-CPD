"""Appendix A of the experiment plan, verbatim (reference for equivalence tests)."""
import numpy as np


def _scale(A, B):
    iqr = lambda Z: np.subtract(*np.percentile(Z, [75, 25], axis=0))
    return 0.5 * (iqr(A) + iqr(B)) / 1.349 + 1e-9


def sw_score(A, B, theta, trim=0.1):
    a, b = np.sort(A @ theta, axis=0), np.sort(B @ theta, axis=0)
    g = int(trim * len(a))
    return float(((a[g:len(a) - g] - b[g:len(b) - g]) ** 2).mean())


def learned_score(A, B, keep=0.1):
    out = 0.0
    for h in (0, 1):
        A1, B1, A2, B2 = A[h::2], B[h::2], A[1 - h::2], B[1 - h::2]
        u = B1.mean(0) - A1.mean(0)
        k = max(1, int(np.ceil(keep * len(u))))
        u = np.where(np.abs(u) >= np.sort(np.abs(u))[-k], u, 0.0)
        u /= np.linalg.norm(u) + 1e-12
        pa, pb = A2 @ u, B2 @ u
        out += (pb.mean() - pa.mean()) / np.sqrt(pa.var() / len(pa) + pb.var() / len(pb) + 1e-9)
    return out / 2


class LPCPD:
    def __init__(self, w=50, L=200, alpha=0.05, block=100, mode="hybrid", seed=0):
        assert mode in ("sw", "learned", "hybrid") and w % 2 == 0
        self.w, self.L, self.alpha, self.block, self.mode, self.seed = w, L, alpha, block, mode, seed

    def raw(self, X):
        h, S = self.w // 2, np.full((len(X), 2), np.nan)
        for t in range(self.w - 1, len(X)):
            A, B = X[t - self.w + 1:t - h + 1], X[t - h + 1:t + 1]
            s = _scale(A, B)
            S[t] = sw_score(A / s, B / s, self.theta), learned_score(A / s, B / s)
        return S

    def combine(self, S):
        Z = (S - self.med) / self.tail
        return {"sw": Z[:, 0], "learned": Z[:, 1], "hybrid": Z.max(1)}[self.mode]

    def fit(self, X_cal):
        r = np.random.default_rng(self.seed)
        th = r.normal(size=(X_cal.shape[1], self.L))
        self.theta = th / np.linalg.norm(th, axis=0)
        S = self.raw(X_cal)[self.w - 1:]
        n0 = len(S) // 5
        self.med = np.median(S[:n0], 0)
        self.tail = np.percentile(S[:n0], 99, axis=0) - self.med + 1e-9
        z = self.combine(S[n0 + self.w:])
        m = len(z) // self.block
        need = int(np.ceil(1 / self.alpha)) - 1
        if m < need:
            raise ValueError(f"need {need} calibration blocks, have {m}")
        maxima = np.sort(z[:m * self.block].reshape(m, self.block).max(1))
        self.h = maxima[min(m, int(np.ceil((m + 1) * (1 - self.alpha)))) - 1]
        return self

    def detect(self, X):
        z, alarms, quiet = self.combine(self.raw(X)), [], -1
        for t in range(self.w - 1, len(X)):
            if t > quiet and z[t] > self.h:
                alarms.append(t)
                quiet = t + self.w
        return alarms, z
