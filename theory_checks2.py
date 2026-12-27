"""Numerical checks of THEORY.md, part 2. CPU pool at below-normal priority (uses idle cycles only).

V2 (Theorem 4, adaptivity of the union). Synthetic changes of four types (dense mean, sparse mean, variance,
    correlation) at four sizes. Each single channel (calibrated at alpha) is compared with the unions
    (alpha/K per channel). Reports detection within one window (delay <= w), median delay, pre-change FA.
V3 (Proposition 6, local false-alarm control). Hazard of the first false alarm per test block, for one channel
    (exact law r/(m+t)) and for the 3-channel union (bound alpha). Test blocks are either conditionally i.i.d.
    (every other block of an i.i.d. stream, so input stretches never overlap) or contiguous.
V4 (Theorem 3 case 2, dependence stress test). AR(phi) streams, phi in {0.7, 0.95, 0.99}. Calibration blocks
    are contiguous, gapped by one block, or gapped by four blocks. Reports the block false-alarm rate on an
    independent stream and on the continuation of the calibration stream.

Scores are LP-CPD's raw channel scores (lpcpd2.raw_scores, w = 100, L = 200, d = 20), tail-normalised on a
separate scale segment, with conformal block-max thresholds (B = 100) as in lpcpd2.LPCPD2.

usage: python theory_checks2.py v2|v3|v4 [seeds]     (run)
       python theory_checks2.py report v2|v3|v4      (summarise results/theory_v*.json)
"""
import sys, json, time, ctypes, itertools
import numpy as np
from multiprocessing import Pool
from scipy.special import betaln
import gen
from lpcpd2 import LPCPD2
from lpcpd import _conformal_threshold

W, B, L, D, ALPHA = 100, 100, 200, 20, 0.05
SUBSETS = {"sw": [0], "mean": [1], "scale": [2], "dep": [3], "union3": [0, 1, 2], "union4": [0, 1, 2, 3]}


def below_normal():
    try:
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL_PRIORITY_CLASS
    except Exception:
        pass


def scores(X, seed, dep):
    """Raw (T - w + 1, 4) channel scores; row i is the window ending at time i + w - 1."""
    m = LPCPD2(w=W, L=L, block=B, channels=("sw",), seed=seed).prepare(X.shape[1], with_dep=dep)
    return m.raw(X)[W - 1:]


def norm_params(S, idx):
    s = S[:, idx]
    med = np.median(s, 0)
    return med, np.percentile(s, 99, axis=0) - med + 1e-9


def bmax(Z):
    n = len(Z) // B
    return Z[:n * B].reshape(n, B, Z.shape[1]).max(1)


def thresholds(bm, alpha):
    K = bm.shape[1]
    return np.array([_conformal_threshold(bm[:, c], alpha / K) for c in range(K)])


# ---------------------------------------------------------------- V3: hazard of the first false alarm
N_CAL3, N_TE3 = 200, 300


def job_v3(seed):
    r = np.random.default_rng([31, seed])
    Ssc = scores(gen.noise("gauss", 2000 + W - 1, D, r), seed, False)
    Sca = scores(gen.noise("gauss", 2 * N_CAL3 * B + W - 1, D, r), seed, False)
    Ste = scores(gen.noise("gauss", N_TE3 * B + W - 1, D, r), seed, False)
    out = {}
    for name in ("sw", "union3"):
        idx = SUBSETS[name]
        med, tail = norm_params(Ssc, idx)
        h = thresholds(bmax((Sca[:, idx] - med) / tail)[::2], ALPHA)  # every other block: no overlap
        e = (bmax((Ste[:, idx] - med) / tail) > h).any(1)
        out[name] = np.flatnonzero(e).tolist()
    return seed, out


# ---------------------------------------------------------------- V4: dependence stress test
PHIS = (0.7, 0.95, 0.99)
N_SC4, N_CAL4, N_TE4 = 2000, 100, 200
SPAN = {"contig": 1, "gap1": 2, "gap4": 5}


def job_v4(args):
    phi, seed = args
    kind = f"ar{phi}"
    r = np.random.default_rng([41, int(round(phi * 100)), seed])
    n_valid = N_SC4 + B + max(SPAN.values()) * N_CAL4 * B + N_TE4 * B
    S = scores(gen.noise(kind, n_valid + W - 1, D, r), seed, False)
    Sind = scores(gen.noise(kind, N_TE4 * B + W - 1, D, r), seed, False)
    Ssc, Sreg = S[:N_SC4], S[N_SC4 + B:]
    out = {}
    for name in ("sw", "union3"):
        idx = SUBSETS[name]
        med, tail = norm_params(Ssc, idx)
        bm = bmax((Sreg[:, idx] - med) / tail)
        bind = bmax((Sind[:, idx] - med) / tail)
        for v, sp in SPAN.items():
            h = thresholds(bm[:sp * N_CAL4:sp], ALPHA)
            cont = bm[sp * N_CAL4: sp * N_CAL4 + N_TE4]
            out[f"{name}|{v}"] = [float((cont > h).any(1).mean()), float((bind > h).any(1).mean())]
    return phi, seed, out


# ---------------------------------------------------------------- V2: adaptivity of the union
TYPES = {"mean-dense": ("mean", 20, (0.1, 0.2, 0.3, 0.4)),
         "mean-sparse": ("mean", 2, (0.3, 0.6, 0.9, 1.2)),
         "var": ("var", 4, (0.25, 0.5, 0.75, 1.0)),
         "corr": ("corr", 10, (0.3, 0.5, 0.7, 0.9))}
TAU, POST, N_TEST2 = 1000, 300, 10


def job_v2(cs):
    """One detector draw (directions, pairs) and its calibration; N_TEST2 test streams per type and size."""
    r = np.random.default_rng([21, cs])
    Ssc = scores(gen.noise("gauss", 2000 + W - 1, D, r), cs, True)
    Sca = scores(gen.noise("gauss", 100 * B + W - 1, D, r), cs, True)
    cal = {}
    for name, idx in SUBSETS.items():
        med, tail = norm_params(Ssc, idx)
        cal[name] = (idx, med, tail, thresholds(bmax((Sca[:, idx] - med) / tail), ALPHA))
    res = []
    for typ, (kind, k, sizes) in TYPES.items():
        for size in sizes:
            for _ in range(N_TEST2):
                X = gen.inject(gen.noise("gauss", TAU + POST, D, r), TAU, kind, k, size)
                S = scores(X, cs, True)
                t = np.arange(len(S)) + W - 1
                for name, (idx, med, tail, h) in cal.items():
                    z = np.max((S[:, idx] - med) / tail / h, axis=1)
                    pre = bool((z[t < TAU] > 1).any())
                    post = np.flatnonzero((z > 1) & (t >= TAU))
                    res.append((typ, size, name, pre, int(t[post[0]] - TAU) if len(post) else -1))
    return res


# ---------------------------------------------------------------- reports
def beta_hazard(r, k, ts):
    """Exact single-channel hazard pieces: E[theta (1-theta)^(t-1)] and E[(1-theta)^(t-1)], theta ~ Beta(r, k)."""
    n = np.asarray(ts) - 1
    return np.exp(betaln(r + 1, k + n) - betaln(r, k)), np.exp(betaln(r, k + n) - betaln(r, k))


def report_v3():
    res = json.load(open("results/theory_v3.json"))
    S = len(res)
    m = N_CAL3
    print(f"V3: {S} seeds, m = {m} gapped calibration blocks, alpha = {ALPHA}")
    bins = [(1, 1), (2, 5), (6, 10), (11, 20), (21, 40), (41, 80), (81, 150)]
    for name, K in (("sw", 1), ("union3", 3)):
        k = int(np.ceil((m + 1) * (1 - ALPHA / K)))
        r = m + 1 - k
        for mode in ("gapped", "contig"):
            n = N_TE3 // 2 if mode == "gapped" else N_TE3
            T = []
            for sd in res.values():
                ix = [i // 2 for i in sd[name] if i % 2 == 0] if mode == "gapped" else sd[name]
                T.append(ix[0] + 1 if ix else np.inf)
            T = np.array(T, float)
            line = []
            for lo, hi in bins:
                ts = np.arange(lo, hi + 1)
                ev = sum(np.sum(T == t) for t in ts)
                risk = sum(np.sum(T >= t) for t in ts)
                emp = ev / risk if risk else np.nan
                if K == 1:
                    a, b = beta_hazard(r, k, ts)
                    line.append(f"{emp:.4f}/{a.sum() / b.sum():.4f}")
                else:
                    line.append(f"{emp:.4f}")
            fhi = [np.mean(T <= q) for q in (1, 5, 10, 20)]
            print(f"  {name:6s} K={K} r={r:2d} {mode:6s} hazard per bin " + " ".join(
                f"[{lo}-{hi}] {s}" for (lo, hi), s in zip(bins, line)))
            print(f"         P(T<=n) for n=1,5,10,20: " + ", ".join(f"{p:.3f}" for p in fhi)
                  + f"   (FHI bound n*alpha: {ALPHA:.2f}, {5 * ALPHA:.2f}, {10 * ALPHA:.2f}, {min(1, 20 * ALPHA):.2f})")
    print("  (sw cells: empirical/exact hazard r/(m+t) pooled over the bin; union3: bound alpha)")


def report_v4():
    res = json.load(open("results/theory_v4.json"))
    print(f"V4: block false-alarm rate (target {ALPHA}); mean over seeds [90th pct]; m = {N_CAL4} calibration blocks")
    print(f"  {'phi':5s} {'detector':7s} {'calibration':11s} | {'continuation':>18s} | {'independent':>18s}")
    for phi in PHIS:
        cells = [v for v in res if v["phi"] == phi]
        for name in ("sw", "union3"):
            for v in SPAN:
                a = np.array([c["out"][f"{name}|{v}"] for c in cells])
                print(f"  {phi:<5} {name:7s} {v:11s} | {a[:, 0].mean():.4f} [{np.quantile(a[:, 0], .9):.3f}]  "
                      f"| {a[:, 1].mean():.4f} [{np.quantile(a[:, 1], .9):.3f}]   (n={len(a)})")


def report_v2():
    res = json.load(open("results/theory_v2.json"))
    names = list(SUBSETS)
    print(f"V2: detection within w = {W} steps after the change [median delay of detections]; alpha = {ALPHA}")
    print(f"  {'type':12s} {'size':>5s} | " + " | ".join(f"{n:>13s}" for n in names))
    fa = {n: [] for n in names}
    for typ, (_, _, sizes) in TYPES.items():
        for size in sizes:
            cells = []
            for n in names:
                rows = [x for x in res if x[0] == typ and x[1] == size and x[2] == n]
                dl = np.array([x[4] for x in rows])
                fa[n] += [x[3] for x in rows]
                det = (dl >= 0) & (dl <= W)
                med = np.median(dl[dl >= 0]) if (dl >= 0).any() else np.nan
                cells.append(f"{det.mean():.2f} [{med:5.0f}]")
            print(f"  {typ:12s} {size:5.2f} | " + " | ".join(f"{c:>13s}" for c in cells))
    print(f"  pre-change false alarm (any alarm in the {TAU - W + 1} pre-change steps): "
          + ", ".join(f"{n} {np.mean(v):.3f}" for n, v in fa.items()))


if __name__ == "__main__":
    below_normal()
    if sys.argv[1] == "report":
        {"v2": report_v2, "v3": report_v3, "v4": report_v4}[sys.argv[2]]()
        sys.exit()
    what = sys.argv[1]
    t0 = time.time()
    with Pool(23, initializer=below_normal) as p:
        if what == "v3":
            S = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
            out = dict((str(s), o) for s, o in p.imap_unordered(job_v3, range(S), chunksize=2))
        elif what == "v4":
            S = int(sys.argv[2]) if len(sys.argv) > 2 else 300
            out = [dict(phi=phi, seed=s, out=o) for phi, s, o in
                   p.imap_unordered(job_v4, list(itertools.product(PHIS, range(S))), chunksize=2)]
        elif what == "v2":
            S = int(sys.argv[2]) if len(sys.argv) > 2 else 20
            out = [row for rows in p.imap_unordered(job_v2, range(S)) for row in rows]
        else:
            raise SystemExit(__doc__)
    json.dump(out, open(f"results/theory_{what}.json", "w"))
    print(f"{what}: {time.time() - t0:.0f}s")
    {"v2": report_v2, "v3": report_v3, "v4": report_v4}[what]()
