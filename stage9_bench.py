"""Stage 9: unified benchmark of LP-CPD and online baselines on HAR, HASC, TEP and SKAB.

Every method sees exactly the same calibration data per fold and the same alarm rule (re-arm after w steps), with an
optional in-window localisation (lpcpd.localise) as a variant. Score-based baselines get three threshold families,
all computed from calibration data only:
    conformal block-max at alpha in {0.01, 0.05, 0.1, 0.2}   (identical rule to LP-CPD, one channel)
    per-step calibration quantile q in {0.99, 0.999}
    classic rule (PCA monitoring: 99% T^2 / SPE limits; BOCPD: P(r_t < m) > 0.5)
Hyperparameters are chosen later by nested leave-one-subject-out selection (nested_bench.py).

Folds:
    har, hasc : leave-one-subject-out; calibration = change-free segments of the other subjects (as stage4b)
    tep       : one fold; calibration = d00.dat (500 normal samples); tests = d00_te + 21 fault runs
    skab      : one fold per experiment; calibration = its first 400 samples (SKAB convention)
For baselines with fitted parts (standardisation, PCA, kernel bandwidth) the calibration data are split:
the first part fits the detector, the remaining part provides the threshold scores (no in-sample thresholds).
LP-CPD itself is run here only for tep / skab (har / hasc LP-CPD results come from stage4b).

usage: python stage9_bench.py {har|hasc|tep|skab} [methods, comma-separated]
"""
import os, sys, json, time, itertools
os.environ.setdefault("TQDM_DISABLE", "1")
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "SWCPD_Code"))
import data
from stage4_real import metrics, pca_proj
from lpcpd2 import LPCPD2, localise
from baselines import NEWMA, MMDScan, PCAMon, MEWMA, conformal_threshold, alarms

CFG = {
    "har": dict(ws=(20,), block=5, margin=5, pca=20, max_segs=10_000),
    "hasc": dict(ws=(500,), block=250, margin=100, pca=None, max_segs=300),
    "tep": dict(ws=(20, 40), block=5, margin=50, pca=None),
    "skab": dict(ws=(20, 40), block=5, margin=30, pca=None),
    # real change-free stream (SKAB anomaly-free.csv), same protocol as skab: every alarm is a false alarm
    "skabfree": dict(ws=(20, 40), block=5, margin=30, pca=None),
}
ALPHAS = (0.01, 0.05, 0.1, 0.2)
QUANTS = (0.99, 0.999)
LP_CH = [("sw",), ("sw", "mean"), ("sw", "mean", "scale"), ("sw", "dep"), ("sw", "mean", "scale", "dep")]
LP_ALPHAS = (0.05, 0.1, 0.2)
METHODS = ("lp", "newma", "mmd", "pca", "mewma", "bocpd", "swcpd", "kcp")
# "lprf" (run on request): LP-CPD with the resolution floor on the per-window scale (lpcpd2.resolution_floor),
# recorded as method "lp-rf"


def detectors(method, w):
    """(config name, unfitted detector) pairs for a score-based baseline at window scale w."""
    # every config name carries w: it also sets the re-arm period and the localisation window
    if method == "newma":
        return [(f"w{w}-lf{lf:g}", NEWMA(lf, ratio=4.0)) for lf in (2.0 / w, 4.0 / w)]
    if method == "mmd":
        return [(f"w{w}-N{N}", MMDScan(w // 2, N)) for N in (1, 3)]
    if method == "pca":
        return [(f"w{w}-{st}", PCAMon(st)) for st in ("T2", "SPE", "T2SPE")]
    if method == "mewma":
        return [(f"w{w}-lam{l:g}", MEWMA(l)) for l in (0.1, 0.3)]
    raise KeyError(method)


def fold_list(ds):
    if ds in ("har", "hasc"):
        seqs = data.load_har() if ds == "har" else data.load_hasc()
        return sorted(set(str(s["subject"]) for s in seqs))
    if ds == "tep":
        return ["all"]
    if ds == "skabfree":
        return ["free"]
    return [s["name"] for s in data.load_skab()]


def make_fold(ds, fid, w):
    """-> fit data (array), threshold segments (list), lp calibration (list of segments), tests (list of dicts)."""
    c = CFG[ds]
    if ds in ("har", "hasc"):
        seqs = data.load_har() if ds == "har" else data.load_hasc()
        test = [dict(s) for s in seqs if str(s["subject"]) == fid]
        pool = [g for q in seqs if str(q["subject"]) != fid for g in data.segments(q, w + c["block"] + 2)]
        r = np.random.default_rng([7, *fid.encode()])
        segs = [pool[k] for k in r.permutation(len(pool))[: c["max_segs"]]]
        if c["pca"]:
            Xs = np.vstack([s["X"] for s in test])
            segs, Z = pca_proj(c["pca"])(segs, Xs)
            i = 0
            for s in test:
                s["X"] = Z[i:i + len(s["X"])]; i += len(s["X"])
        n_fit = max(1, int(0.4 * len(segs)))
        return np.vstack(segs[:n_fit]), segs[n_fit:], segs, test
    if ds == "tep":
        cal, test = data.load_tep()
        return cal[:250], [cal[250:]], [cal], test
    if ds == "skabfree":
        X = data.load_skab_free()
        s = dict(name="skab_free", subject="free", cal=X[:data.SKAB_CAL], X=X[data.SKAB_CAL:], cps=[])
        return s["cal"][:200], [s["cal"][200:]], [s["cal"]], [s]
    s = next(q for q in data.load_skab() if q["name"] == fid)
    return s["cal"][:200], [s["cal"][200:]], [s["cal"]], [s]


def record(s, al, cfg, method, margin, w, out, X=None):
    for loc in (False, True):
        a = sorted(set(localise(X if X is not None else s["X"], al, w))) if loc else al
        rec = metrics(s["cps"], a, len(s["X"]), margin)
        rec.update(name=s["name"], subject=str(s["subject"]), method=method,
                   config=cfg + ("|loc" if loc else ""), alarms=a)
        out.append(rec)


def run_scores(method, ds, fid):
    c = CFG[ds]
    out = []
    for w in c["ws"]:
        fit, thr_segs, _, tests = make_fold(ds, fid, w)
        for name, det in detectors(method, w):
            det.fit(fit)
            cal_s = [det.score(x) for x in thr_segs]
            cal_all = np.concatenate([s[~np.isnan(s)] for s in cal_s])
            thrs = {f"conf{a:g}": conformal_threshold(cal_s, a, c["block"]) for a in ALPHAS}
            thrs.update({f"q{q:g}": float(np.quantile(cal_all, q)) for q in QUANTS})
            if method == "pca":
                thrs["classic"] = 1.0
            for s in tests:
                sc = det.score(s["X"])
                for tn, th in thrs.items():
                    if th is None:
                        continue
                    record(s, alarms(sc, th, w), f"{name}|{tn}", method, c["margin"], w, out)
    return out


def run_lp(ds, fid, rf=False):
    c = CFG[ds]
    out = []
    for w in c["ws"]:
        _, _, cal, tests = make_fold(ds, fid, w)
        X0 = cal[0]
        # the floor comes from the scaling part of the calibration stream, exactly as LPCPD2.fit computes it
        base = LPCPD2(w=w, L=500, block=c["block"], seed=0, res_floor=rf).prepare(
            X0.shape[1], with_dep=True, X_floor=X0[:len(X0) // 5])
        raw_cal = base.raw(X0)
        raw_test = [base.raw(s["X"]) for s in tests]
        for ch, a in itertools.product(LP_CH, LP_ALPHAS):
            m = LPCPD2(w=w, L=500, block=c["block"], alpha=a, channels=ch, seed=0, res_floor=rf)
            try:
                m.fit(X0, S=raw_cal)
            except ValueError:
                continue
            for s, R in zip(tests, raw_test):
                al, _ = m.detect(s["X"], refractory=w, S=R)
                record(s, al, f"w{w}-{'+'.join(ch)}-a{a:g}", "lp-rf" if rf else "lp", c["margin"], w, out)
    return out


def run_bocpd(ds, fid):
    from stage6_bocpd import bocpd_probs
    c = CFG[ds]
    out = []
    for w in c["ws"]:
        fit, thr_segs, _, tests = make_fold(ds, fid, w)
        mu, sd = fit.mean(0), fit.std(0) + 1e-9
        m, R = max(2, w // 4), 300
        for lam in (50, 100, 250, 1000):
            cal_ps = [bocpd_probs((x - mu) / sd, lam, R, m)[0] for x in thr_segs]
            thrs = {f"conf{a:g}": conformal_threshold(cal_ps, a, c["block"]) for a in ALPHAS}
            thrs["classic"] = 0.5
            for s in tests:
                ps, rmap = bocpd_probs((s["X"] - mu) / sd, lam, R, m)
                for tn, th in thrs.items():
                    if th is None:
                        continue
                    al = alarms(ps, th, w)
                    own = sorted(set(max(0, t - int(rmap[t])) for t in al))  # BOCPD's own change estimate
                    rec = metrics(s["cps"], own, len(s["X"]), c["margin"])
                    rec.update(name=s["name"], subject=str(s["subject"]), method="bocpd",
                               config=f"w{w}-lam{lam}|{tn}|own", alarms=own)
                    out.append(rec)
                    record(s, al, f"w{w}-lam{lam}|{tn}", "bocpd", c["margin"], w, out)
    return out


def run_swcpd(ds, fid):
    from src.swcpd import BaseDetector
    c = CFG[ds]
    out = []
    for w in c["ws"]:
        _, _, _, tests = make_fold(ds, fid, w)
        for q in (0.01, 0.05, 0.1, 0.2, 0.3):
            for s in tests:
                det = BaseDetector(data=s["X"].astype(np.float32), window_length=w, max_history=20,
                                   significance=q, use_cuda=True)
                det.run(n_theta=500, p=2, seed=2025)
                al = [int(a) for a in det.change_points["loc"]]
                rec = metrics(s["cps"], al, len(s["X"]), c["margin"])
                rec.update(name=s["name"], subject=str(s["subject"]), method="swcpd", config=f"w{w}-q{q:g}", alarms=al)
                out.append(rec)
                at = [a - 1 for a in al]
                a2 = sorted(set(localise(s["X"], at, w)))
                rec = metrics(s["cps"], a2, len(s["X"]), c["margin"])
                rec.update(name=s["name"], subject=str(s["subject"]), method="swcpd", config=f"w{w}-q{q:g}|loc", alarms=a2)
                out.append(rec)
    return out


def run_kcp(ds, fid):
    import ruptures as rpt
    c = CFG[ds]
    out = []
    _, _, _, tests = make_fold(ds, fid, c["ws"][0])
    for s in tests:
        X = (s["X"] - s["X"].mean(0)) / (s["X"].std(0) + 1e-9)
        T, d = X.shape
        sub = X[np.random.default_rng(0).choice(T, min(T, 1000), replace=False)]
        d2 = ((sub[:, None] - sub[None]) ** 2).sum(-1)
        for kern, params, scale in (("rbf", {"gamma": 1.0 / np.median(d2[d2 > 0])}, 1.0), ("linear", {}, float(d))):
            algo = rpt.KernelCPD(kernel=kern, params=params, min_size=5, jump=1).fit(X)
            for cpen in np.logspace(-2, 2, 13):
                al = [int(b) for b in algo.predict(pen=cpen * scale * np.log(T))[:-1]]
                rec = metrics(s["cps"], al, T, c["margin"])
                rec.update(name=s["name"], subject=str(s["subject"]), method=f"kcp-{kern}", config=f"c{cpen:.3g}",
                           alarms=al)
                out.append(rec)
    return out


def job(args):
    method, ds, fid = args
    t0 = time.time()
    try:
        if method in ("lp", "lprf"):
            out = run_lp(ds, fid, rf=(method == "lprf"))
        elif method == "bocpd":
            out = run_bocpd(ds, fid)
        elif method == "swcpd":
            out = run_swcpd(ds, fid)
        elif method == "kcp":
            out = run_kcp(ds, fid)
        else:
            out = run_scores(method, ds, fid)
    except Exception as e:  # keep the other jobs; report the failure
        import traceback
        return [], (method, fid, repr(e), traceback.format_exc()[-600:]), time.time() - t0
    return out, None, time.time() - t0


if __name__ == "__main__":
    ds = sys.argv[1]
    methods = sys.argv[2].split(",") if len(sys.argv) > 2 else [m for m in METHODS if not (ds in ("har", "hasc") and m in ("lp", "swcpd", "kcp"))]
    folds = fold_list(ds)
    jobs = [(m, ds, f) for m in methods for f in folds]
    # GPU jobs (swcpd) in a few processes, CPU jobs on all cores
    cpu = [j for j in jobs if j[0] != "swcpd"]; gpu = [j for j in jobs if j[0] == "swcpd"]
    t0 = time.time()
    res = []
    with Pool(23) as p:
        a = p.map_async(job, cpu, chunksize=1)
        if gpu:
            with Pool(6) as pg:
                res += pg.map(job, gpu, chunksize=1)
        res += a.get()
    rows = [r for o, _, _ in res for r in o]
    errs = [e for _, e, _ in res if e]
    tag = "_".join(methods) if len(sys.argv) > 2 else "all"
    out = f"results/bench_{ds}_{tag}.json"
    json.dump(rows, open(out, "w"), default=float)
    print(f"{ds}: {len(jobs)} jobs, {len(rows)} rows -> {out}, {time.time() - t0:.0f}s; "
          f"slowest job {max(t for _, _, t in res):.0f}s")
    for e in errs:
        print("ERROR", e[0], e[1], e[2]); print(e[3])
