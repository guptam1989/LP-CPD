"""LP-CPD v2: K-channel detector with per-channel block-max conformal thresholds.

Channels (all computed on IQR-scaled window halves A | B, step t uses X[t-w+1..t] only):
  'sw'    dense : trimmed sliced-Wasserstein over L random directions            (plan, Appendix A)
  'mean'  sparse: split-sample learned sparse direction on the raw values        (plan, Appendix A)
  'scale' sparse: the same split-sample test on log|x - window median| ; a change of scale becomes a
                  location shift there, and the log makes it robust to heavy tails.  (new)

Combination: each selected channel c gets its own conformal block-max threshold at alpha/K;
alarm when any channel exceeds its threshold (union bound => P(false alarm in a block) <= alpha
under block exchangeability). With channels=('sw','mean') this is exactly lpcpd.LPCPD(mode='hybrid',
combine='either'); with a single channel it is the corresponding single-channel mode.

Optional accumulation (accum=True): one-sided CUSUM C_t = max(0, C_{t-1} + z_t - k) on each
tail-normalised channel before thresholding; calibration is unchanged (block maxima of C).
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from lpcpd import ARWhitener, _conformal_threshold, localise  # noqa: F401  (re-exported)

CH = ("sw", "mean", "scale", "dep")
# 'dep' (dependence) channel: the scale test applied to pairwise combinations (z_i +- z_j)/sqrt(2) of the
# IQR-scaled features; a change in corr(i, j) changes the spread of exactly these combinations.
# Pairs: all of them when d(d-1) <= MAX_PAIRS, else a seeded random subset. Computed only if requested.
MAX_PAIRS = 2000


def pair_index(d, seed=0):
    P = np.array([(i, j) for i in range(d) for j in range(i + 1, d)])
    if 2 * len(P) > MAX_PAIRS:
        P = P[np.random.default_rng([seed, d]).choice(len(P), MAX_PAIRS // 2, replace=False)]
    return P


def _learned(A, B, k):
    """Split-sample sparse-direction statistic for batches of window halves A, B: (m, h, d)."""
    out = np.zeros(A.shape[0])
    for par in (0, 1):
        A1, B1, A2, B2 = A[:, par::2], B[:, par::2], A[:, 1 - par::2], B[:, 1 - par::2]
        u = B1.mean(1) - A1.mean(1)
        thr = np.sort(np.abs(u), axis=1)[:, -k][:, None]
        u = np.where(np.abs(u) >= thr, u, 0.0)
        u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-12
        pa = np.einsum("mtd,md->mt", A2, u)
        pb = np.einsum("mtd,md->mt", B2, u)
        out += (pb.mean(1) - pa.mean(1)) / np.sqrt(pa.var(1) / pa.shape[1] + pb.var(1) / pb.shape[1] + 1e-9)
    return out / 2


def resolution_floor(X):
    """Per-feature measurement resolution: median positive gap between distinct observed values (1.0 if constant).

    For a quantised sensor this is the quantisation step; for continuous data it is about range / n and never
    binds. Used as a lower bound on the per-window IQR scale, so that a window in which a quantised feature
    happens to be constant (IQR = 0) does not blow a one-step change up to 1e9."""
    f = np.ones(X.shape[1])
    for j in range(X.shape[1]):
        g = np.diff(np.unique(X[:, j]))
        if len(g):
            f[j] = np.median(g)
    return f


def raw_scores(X, w, theta, trim=0.1, keep=0.1, eps=0.1, chunk=512, pairs=None, floor=None):
    T, d = X.shape
    h = w // 2
    out = np.full((T, 4), np.nan)
    if pairs is not None and d * len(pairs) > 20_000:
        chunk = max(16, chunk // 8)  # keep the lifted array (chunk, w, 2P) in memory
    if T < w:  # series shorter than one window: no score, hence no alarm
        return out
    W = sliding_window_view(X, w, axis=0).transpose(0, 2, 1)
    g = int(trim * h)
    k = max(1, int(np.ceil(keep * d)))
    for s0 in range(0, W.shape[0], chunk):
        Wc = W[s0:s0 + chunk]
        A, B = Wc[:, :h], Wc[:, h:]
        qa = np.percentile(A, [75, 25], axis=1); qb = np.percentile(B, [75, 25], axis=1)
        sc = 0.5 * ((qa[0] - qa[1]) + (qb[0] - qb[1])) / 1.349 + 1e-9
        if floor is not None:
            sc = np.maximum(sc, floor)
        A = A / sc[:, None, :]
        B = B / sc[:, None, :]
        a = np.sort(A @ theta, axis=1)[:, g:h - g]
        b = np.sort(B @ theta, axis=1)[:, g:h - g]
        sw = ((a - b) ** 2).mean(axis=(1, 2))
        mn = _learned(A, B, k)
        # scale channel: centre each feature at its median over the whole window
        med = np.median(np.concatenate([A, B], 1), axis=1)[:, None, :]
        la, lb = np.log(np.abs(A - med) + eps), np.log(np.abs(B - med) + eps)
        scl = _learned(la, lb, k)  # direction (incl. sign) is learned on one half, so no abs is needed
        dep = np.full(len(Wc), np.nan)
        if pairs is not None and len(pairs):
            Za = np.concatenate([A, B], 1) - med                              # centred, scaled window
            i, j = pairs[:, 0], pairs[:, 1]
            Pz = np.concatenate([Za[..., i] + Za[..., j], Za[..., i] - Za[..., j]], -1) / np.sqrt(2)
            Pz = Pz - np.median(Pz, axis=1, keepdims=True)
            Lz = np.log(np.abs(Pz) + eps)
            dep = _learned(Lz[:, :h], Lz[:, h:], k)
        out[w - 1 + s0: w - 1 + s0 + len(Wc)] = np.c_[sw, mn, scl, dep]
    return out


def _cusum(Z, k):
    C = np.zeros_like(Z)
    c = np.zeros(Z.shape[1])
    for t in range(len(Z)):
        c = np.maximum(0.0, c + Z[t] - k)
        C[t] = c
    return C


class LPCPD2:
    def __init__(self, w=50, L=200, alpha=0.05, block=100, channels=("sw", "mean", "scale"), whiten=0,
                 trim=0.1, keep=0.1, accum=False, k_cusum=0.5, seed=0, res_floor=False):
        """res_floor: lower-bound the per-window scale by the measurement resolution (resolution_floor), estimated
        on the scaling data only (so the calibration blocks stay exchangeable with test blocks)."""
        assert w % 2 == 0 and all(c in CH for c in channels)
        self.w, self.L, self.alpha, self.block, self.whiten = w, L, alpha, block, whiten
        self.idx = [CH.index(c) for c in channels]
        self.trim, self.keep, self.accum, self.k, self.seed = trim, keep, accum, k_cusum, seed
        self.res_floor, self.floor = res_floor, None

    def _prep(self, X):
        return self.wh.transform(X) if self.whiten else X

    def raw(self, X):
        return raw_scores(self._prep(X), self.w, self.theta, self.trim, self.keep, pairs=self.pairs, floor=self.floor)

    def prepare(self, d, X_wh=None, with_dep=None, X_floor=None):
        """with_dep: compute the dependence channel (default: only if 'dep' is a selected channel).
        X_floor: scaling data for the resolution floor (used only if res_floor)."""
        r = np.random.default_rng(self.seed)
        if self.whiten:
            self.wh = ARWhitener(self.whiten).fit(X_wh)
        th = r.normal(size=(d, self.L))
        self.theta = th / np.linalg.norm(th, axis=0)
        use = (CH.index("dep") in self.idx) if with_dep is None else with_dep
        self.pairs = pair_index(d, self.seed) if (use and d > 1) else None
        self.floor = resolution_floor(self._prep(X_floor)) if (self.res_floor and X_floor is not None) else None
        return self

    def _norm(self, S):
        """Tail-normalised selected channels, NaN rows kept; optionally CUSUM-accumulated."""
        Z = (S[:, self.idx] - self.med) / self.tail
        if self.accum:
            ok = ~np.isnan(Z[:, 0])
            Zc = np.full_like(Z, np.nan)
            Zc[ok] = _cusum(Z[ok], self.k)
            Z = Zc
        return Z

    def _blockmax(self, Z):
        m = len(Z) // self.block
        return Z[:m * self.block].reshape(m, self.block, Z.shape[1]).max(1)

    def _set_scale(self, S):
        S = S[~np.isnan(S[:, 0])][:, self.idx]
        self.med = np.median(S, 0)
        self.tail = np.percentile(S, 99, axis=0) - self.med + 1e-9

    def _set_threshold(self, bm):
        K = len(self.idx)
        self.n_blocks = len(bm)
        if len(bm) < int(np.ceil(K / self.alpha)) - 1:
            raise ValueError(f"only {len(bm)} calibration blocks, need {int(np.ceil(K / self.alpha)) - 1}")
        self.hc = np.array([_conformal_threshold(bm[:, c], self.alpha / K) for c in range(K)])
        if np.any(self.hc <= 0):  # the alarm score max_c z_c / h_c equals "z_c > h_c for some c" only if h_c > 0
            import warnings
            warnings.warn(f"non-positive channel threshold {self.hc}: the z/h > 1 alarm rule is invalid",
                          RuntimeWarning)

    def fit(self, X_cal, S=None):
        """Single change-free stream: first 20% of scores set the scales, the rest the threshold."""
        self.prepare(X_cal.shape[1], X_cal[:len(X_cal) // 5] if self.whiten else None,
                     X_floor=X_cal[:len(X_cal) // 5])
        if S is None:
            S = self.raw(X_cal)
        S = S[~np.isnan(S[:, 0])]
        n0 = len(S) // 5
        self._set_scale(S[:n0])
        Z = self._norm(S[n0 + self.w:])
        self._set_threshold(self._blockmax(Z))
        return self

    def fit_segments(self, segs, n_scale=None, raws=None):
        """raws: optional list of precomputed self.raw(seg) (same seed / d / whitening => same theta)."""
        keep = [i for i, s in enumerate(segs) if len(s) >= self.w + (self.whiten or 0) + self.block]
        segs = [segs[i] for i in keep]
        if raws is not None:
            raws = [raws[i] for i in keep]
        if len(segs) < 2:
            raise ValueError("need at least two long-enough calibration segments")
        n_scale = n_scale or max(1, len(segs) // 5)
        sc, cal = segs[:n_scale], segs[n_scale:]
        self.prepare(segs[0].shape[1], np.vstack(sc) if self.whiten else None, X_floor=np.vstack(sc))
        if raws is None:
            raws = [self.raw(x) for x in segs]
        self._set_scale(np.vstack(raws[:n_scale]))
        bms = []
        for R in raws[n_scale:]:
            Z = self._norm(R)
            Z = Z[~np.isnan(Z[:, 0])]
            if len(Z) >= self.block:
                bms.append(self._blockmax(Z))
        self._set_threshold(np.concatenate(bms, 0))
        return self

    def score(self, X, S=None):
        """Per-step max over channels of z_c / h_c (alarm iff > 1), aligned with the rows of X."""
        Z = self._norm(self.raw(X) if S is None else S)
        s = np.max(Z / self.hc, axis=1)
        if self.whiten:
            s = np.r_[np.full(self.whiten, np.nan), s]
        return s

    def detect(self, X, refractory=None, S=None, reset=True):
        """Alarms; after an alarm the detector is silent for `refractory` (default w) steps.
        With accumulation, the CUSUM restarts after each alarm (reset=True)."""
        q = self.w if refractory is None else refractory
        if not self.accum or not reset:
            z = self.score(X, S)
            alarms, quiet = [], -1
            for t in np.where(z > 1.0)[0]:
                if t > quiet:
                    alarms.append(int(t)); quiet = t + q
            return alarms, z
        S = self.raw(X) if S is None else S
        Z0 = (S[:, self.idx] - self.med) / self.tail
        off = self.whiten or 0
        alarms, c, quiet = [], np.zeros(len(self.idx)), -1
        z = np.full(len(Z0) + off, np.nan)
        for t in range(len(Z0)):
            if np.isnan(Z0[t, 0]):
                continue
            c = np.maximum(0.0, c + Z0[t] - self.k)
            z[t + off] = np.max(c / self.hc)
            if t + off > quiet and z[t + off] > 1.0:
                alarms.append(t + off); quiet = t + off + q; c[:] = 0.0
        return alarms, z
