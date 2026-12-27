"""Hybrid learned-projection change-point detector with block-max calibration.

Vectorised re-implementation of Appendix A of the experiment plan (same scores, same
calibration), extended with:
  * combination rules for the two channels (problem P1):
      'max'    : max of the tail-normalised channel scores (starter code)
      'either' : separate block-max threshold per channel at alpha/2, alarm if either fires
      'minp'   : per-channel block-level conformal p-values, alarm on min p (same alpha budget,
                 threshold on the min-p statistic calibrated by block maxima itself)
  * optional AR pre-whitening fitted on calibration data only (problem P2).

Step t uses only X[t-w+1 .. t]; the score of step t is NaN for t < w-1.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

MODES = ("sw", "learned", "hybrid")
COMBINES = ("max", "either", "minp")


# ----------------------------------------------------------------------------- scores
def _windows(X, w):
    """(T-w+1, w, d) view of all windows ending at t = w-1 .. T-1."""
    return sliding_window_view(X, w, axis=0).transpose(0, 2, 1)


def _iqr(Z):
    q75, q25 = np.percentile(Z, [75, 25], axis=1)
    return q75 - q25


def raw_scores(X, w, theta, trim=0.1, keep=0.1, chunk=512):
    """Two raw scores per step: (trimmed SW, split-sample learned sparse direction)."""
    T, d = X.shape
    h = w // 2
    out = np.full((T, 2), np.nan)
    W = _windows(X, w)
    n = W.shape[0]
    g = int(trim * h)
    k = max(1, int(np.ceil(keep * d)))
    for s0 in range(0, n, chunk):
        Wc = W[s0:s0 + chunk]
        A, B = Wc[:, :h], Wc[:, h:]
        sc = 0.5 * (_iqr(A) + _iqr(B)) / 1.349 + 1e-9          # (m, d)
        A = A / sc[:, None, :]
        B = B / sc[:, None, :]
        # dense channel: trimmed sliced Wasserstein
        a = np.sort(A @ theta, axis=1)[:, g:h - g]
        b = np.sort(B @ theta, axis=1)[:, g:h - g]
        sw = ((a - b) ** 2).mean(axis=(1, 2))
        # sparse channel: learn on one half (interleaved), score on the other, swap
        lr = np.zeros(len(Wc))
        for par in (0, 1):
            A1, B1, A2, B2 = A[:, par::2], B[:, par::2], A[:, 1 - par::2], B[:, 1 - par::2]
            u = B1.mean(1) - A1.mean(1)                          # (m, d)
            thr = np.sort(np.abs(u), axis=1)[:, -k][:, None]
            u = np.where(np.abs(u) >= thr, u, 0.0)
            u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-12
            pa = np.einsum("mtd,md->mt", A2, u)
            pb = np.einsum("mtd,md->mt", B2, u)
            lr += (pb.mean(1) - pa.mean(1)) / np.sqrt(pa.var(1) / pa.shape[1] + pb.var(1) / pb.shape[1] + 1e-9)
        out[w - 1 + s0: w - 1 + s0 + len(Wc)] = np.c_[sw, lr / 2]
    return out


# ----------------------------------------------------------------------------- AR whitening
class ARWhitener:
    """Per-feature AR(p) fitted by least squares on calibration data; returns residuals
    standardised to unit variance. The first p rows of any series are dropped (NaN-free)."""

    def __init__(self, p=1):
        self.p = p

    def fit(self, X):
        p = self.p
        self.mu = X.mean(0)
        Z = X - self.mu
        d = X.shape[1]
        self.coef = np.zeros((d, p))
        self.sd = np.ones(d)
        for j in range(d):
            Y = Z[p:, j]
            L = np.column_stack([Z[p - i - 1:len(Z) - i - 1, j] for i in range(p)])
            c, *_ = np.linalg.lstsq(L, Y, rcond=None)
            self.coef[j] = c
            self.sd[j] = (Y - L @ c).std() + 1e-12
        return self

    def transform(self, X):
        p = self.p
        Z = X - self.mu
        R = Z[p:].copy()
        for i in range(p):
            R -= Z[p - i - 1:len(Z) - i - 1] * self.coef[:, i]
        return R / self.sd


# ----------------------------------------------------------------------------- detector
def _conformal_threshold(maxima, alpha):
    m = len(maxima)
    srt = np.sort(maxima)
    return srt[min(m, int(np.ceil((m + 1) * (1 - alpha)))) - 1]


class LPCPD:
    def __init__(self, w=50, L=200, alpha=0.05, block=100, mode="hybrid", combine="max",
                 whiten=0, trim=0.1, keep=0.1, seed=0):
        assert mode in MODES and combine in COMBINES and w % 2 == 0
        self.w, self.L, self.alpha, self.block = w, L, alpha, block
        self.mode, self.combine_rule, self.whiten = mode, combine, whiten
        self.trim, self.keep, self.seed = trim, keep, seed

    # -- preprocessing
    def _prep(self, X):
        return self.wh.transform(X) if self.whiten else X

    def raw(self, X):
        return raw_scores(self._prep(X), self.w, self.theta, self.trim, self.keep)

    def _z(self, S):
        return (S - self.med) / self.tail

    def _blockmax(self, z):
        m = len(z) // self.block
        return z[:m * self.block].reshape(m, self.block, *z.shape[1:]).max(1), m

    def stat(self, S):
        """Monitoring statistic per step, on the scale that is compared with self.h."""
        Z = self._z(S)
        if self.mode == "sw":
            return Z[:, 0]
        if self.mode == "learned":
            return Z[:, 1]
        if self.combine_rule == "max":
            return Z.max(1)
        if self.combine_rule == "either":
            return np.max(Z / self.hc, axis=1)            # >1 iff some channel exceeds its own threshold
        # minp: block-level conformal p-value of each channel's score, take the min -> -log(min p)
        pv = np.stack([1.0 - np.searchsorted(self.ref[c], Z[:, c], side="left") / (len(self.ref[c]) + 1)
                       for c in (0, 1)], 1)
        return -np.log(np.clip(pv.min(1), 1e-12, 1))

    def prepare(self, X_cal):
        """Whitener (on the first 20% of X_cal) and projection directions."""
        r = np.random.default_rng(self.seed)
        if self.whiten:
            self.wh = ARWhitener(self.whiten).fit(X_cal[:len(X_cal) // 5])
        th = r.normal(size=(X_cal.shape[1], self.L))
        self.theta = th / np.linalg.norm(th, axis=0)
        return self

    def fit(self, X_cal, S=None):
        """X_cal: change-free data. First 20% sets scales (+whitener), the rest the threshold.
        S: optional precomputed self.raw(X_cal) from a detector with identical prepare()."""
        self.prepare(X_cal)
        if S is None:
            S = self.raw(X_cal)
        S = S[~np.isnan(S[:, 0])]
        n0 = len(S) // 5
        self.med = np.median(S[:n0], 0)
        self.tail = np.percentile(S[:n0], 99, axis=0) - self.med + 1e-9
        Zc = self._z(S[n0 + self.w:])
        need = int(np.ceil(1 / (self.alpha / (2 if (self.mode == "hybrid" and self.combine_rule == "either") else 1)))) - 1
        bm, m = self._blockmax(Zc)
        if m < need:
            raise ValueError(f"need {need} calibration blocks, have {m}: lengthen X_cal or raise alpha")
        if self.mode == "hybrid" and self.combine_rule == "either":
            self.hc = np.array([_conformal_threshold(bm[:, c], self.alpha / 2) for c in (0, 1)])
            self.h = 1.0
        elif self.mode == "hybrid" and self.combine_rule == "minp":
            # reference: per-channel step-level scores of the first half of the calibration blocks;
            # threshold: block maxima of -log(min p) on the second half (no reuse).
            half = (m // 2) * self.block
            self.ref = [np.sort(Zc[:half, c]) for c in (0, 1)]
            bm2, m2 = self._blockmax(self.stat_from_z(Zc[half:]))
            if m2 < int(np.ceil(1 / self.alpha)) - 1:
                raise ValueError("minp needs twice the calibration blocks")
            self.h = _conformal_threshold(bm2, self.alpha)
        else:
            self.h = _conformal_threshold(self._blockmax(self.stat_from_z(Zc))[0], self.alpha)
        return self

    def fit_segments(self, segs, n_scale=None):
        """Calibrate from a list of change-free segments (e.g. other subjects' stable activity bouts).

        Scores are computed inside each segment only (no window straddles two segments). The first
        ~20% of segments (in the given order) set the whitener and score scales; block maxima are taken
        inside each remaining segment and pooled for the conformal threshold.
        """
        segs = [s for s in segs if len(s) >= self.w + (self.whiten or 0) + self.block]
        if not segs:
            raise ValueError("no calibration segment is long enough")
        n_scale = n_scale or max(1, len(segs) // 5)
        sc, cal = segs[:n_scale], segs[n_scale:]
        if not cal:
            sc, cal = segs, segs  # degenerate case: report it; only used when data is very scarce
            self.reused = True
        r = np.random.default_rng(self.seed)
        if self.whiten:
            self.wh = ARWhitener(self.whiten).fit(np.vstack(sc))
        th = r.normal(size=(segs[0].shape[1], self.L))
        self.theta = th / np.linalg.norm(th, axis=0)
        Ssc = np.vstack([S[~np.isnan(S[:, 0])] for S in (self.raw(x) for x in sc)])
        self.med = np.median(Ssc, 0)
        self.tail = np.percentile(Ssc, 99, axis=0) - self.med + 1e-9
        Zs = [self._z(S[~np.isnan(S[:, 0])]) for S in (self.raw(x) for x in cal)]
        bms = [self._blockmax(Z)[0] for Z in Zs if len(Z) >= self.block]
        bm = np.concatenate(bms, 0)
        a_eff = self.alpha / 2 if (self.mode == "hybrid" and self.combine_rule == "either") else self.alpha
        self.n_blocks = len(bm)
        if len(bm) < int(np.ceil(1 / a_eff)) - 1:
            raise ValueError(f"only {len(bm)} calibration blocks")
        if self.mode == "hybrid" and self.combine_rule == "either":
            self.hc = np.array([_conformal_threshold(bm[:, c], a_eff) for c in (0, 1)])
            self.h = 1.0
        else:
            stat_bm = np.concatenate([self._blockmax(self.stat_from_z(Z))[0] for Z in Zs if len(Z) >= self.block])
            self.h = _conformal_threshold(stat_bm, self.alpha)
        return self

    def stat_from_z(self, Z):
        return self.stat(Z * self.tail + self.med)

    def score(self, X, S=None):
        """Monitoring statistic aligned with the rows of X (whitening drops `whiten` rows at the front)."""
        s = self.stat(self.raw(X) if S is None else S)
        if self.whiten:
            s = np.r_[np.full(self.whiten, np.nan), s]
        return s

    def detect(self, X, refractory=None, S=None):
        z = self.score(X, S)
        q = self.w if refractory is None else refractory
        alarms, quiet = [], -1
        for t in np.where(z > self.h)[0]:
            if t > quiet:
                alarms.append(int(t))
                quiet = t + q
        return alarms, z


def localise(X, alarms, w, min_seg=2):
    """Online change localisation: at each alarm time t, use only the current window X[t-w+1..t]
    and return the split maximising the robust-scaled multivariate CUSUM ||mean_R - mean_L||^2 s(w-s)/w."""
    out = []
    for t in alarms:
        Wn = X[max(0, t - w + 1):t + 1]
        n = len(Wn)
        q75, q25 = np.percentile(Wn, [75, 25], axis=0)
        Z = (Wn - np.median(Wn, 0)) / ((q75 - q25) / 1.349 + 1e-9)
        cs = np.cumsum(Z, 0)
        s = np.arange(min_seg, n - min_seg + 1)
        if len(s) == 0:  # alarm within the first few samples of a stream: no split to search, keep t
            out.append(int(t)); continue
        mL = cs[s - 1] / s[:, None]
        mR = (cs[-1] - cs[s - 1]) / (n - s)[:, None]
        stat = ((mR - mL) ** 2).sum(1) * s * (n - s) / n
        out.append(int(t - n + 1 + s[np.argmax(stat)]))
    return out
