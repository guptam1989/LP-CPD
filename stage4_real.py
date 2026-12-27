"""Stage 4: real data. SWCPD (authors' code, paper hyperparameters) vs LP-CPD (leave-one-subject-out
calibration: the threshold for a test series uses only change-free segments of *other* subjects).

Metrics use the authors' own functions (f_measure / covering from SWCPD_Code/src/utils.py), plus
false positives, and a one-sided delay (first alarm in [tau, tau+margin]); misses are counted separately.

usage: python stage4_real.py {hasc|har} [method ...]
"""
import os, sys, json, time
os.environ["TQDM_DISABLE"] = "1"
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "SWCPD_Code"))
import data  # noqa: E402

# paper Appendix B hyperparameters for SWCPD: (L, w, p, q, Kmax)
SWCPD_HP = {"hasc": (500, 500, 2, 0.05, 20), "har": (5000, 20, 2, 0.075, 20), "occupancy": (1000, 500, 2, 0.05, 500)}
MARGIN = {"hasc": 100, "har": 5, "occupancy": 30}
LOADERS = {"hasc": data.load_hasc, "har": data.load_har, "occupancy": data.load_occupancy}


def metrics(cps, alarms, n, margin):
    from src.utils import f_measure, covering, false_positives
    f1, auc, fp = f_measure({1: cps}, alarms, margin)
    cov = covering({0: cps}, alarms, n)
    delays, miss = [], 0
    for tau in cps:
        hit = [a for a in alarms if tau <= a <= tau + margin]
        (delays.append(min(hit) - tau) if hit else None)
        miss += not hit
    return dict(f1=f1, auc=auc, cov=cov, fp=fp, n_alarms=len(alarms), delay=float(np.mean(delays)) if delays else None,
                miss=miss, n_cps=len(cps))


def run_swcpd(ds, seq):
    import torch
    torch.set_num_threads(1)
    from src.swcpd import BaseDetector
    L, w, p, q, K = SWCPD_HP[ds]
    det = BaseDetector(data=seq["X"].astype(np.float32), window_length=w, max_history=K, significance=q, use_cuda=False)
    det.run(n_theta=L, p=p, seed=2025)
    return [int(a) for a in det.change_points["loc"]]


def lp_config(ds):
    # window lengths follow the paper's SWCPD choice per dataset. HAR bouts are short (median 26 steps),
    # so blocks of 5 steps are the largest that leave enough calibration blocks (443 vs 16 at block=20).
    w = {"hasc": 500, "har": 20, "occupancy": 500}[ds]
    return dict(w=w, block={"hasc": 500, "har": 5, "occupancy": 100}[ds], L=500)


def calib_segments(ds, seqs, i, cfg, max_segs=200, seed=0):
    subj = seqs[i]["subject"]
    pool = [s for j, q in enumerate(seqs) if q["subject"] != subj
            for s in data.segments(q, cfg["w"] + cfg["block"] + 2)]
    r = np.random.default_rng([seed, i])
    idx = r.permutation(len(pool))[:max_segs]
    return [pool[k] for k in idx]


def run_lpcpd(ds, seqs, i, mode="hybrid", combine="either", alpha=0.05, whiten=0, proj=None):
    from lpcpd import LPCPD
    cfg = lp_config(ds)
    segs = calib_segments(ds, seqs, i, cfg)
    X = seqs[i]["X"]
    if proj is not None:  # dimension reduction fitted on calibration data only
        segs, X = proj(segs, X)
    m = LPCPD(w=cfg["w"], L=cfg["L"], alpha=alpha, block=cfg["block"], mode=mode, combine=combine,
              whiten=whiten, seed=i).fit_segments(segs)
    al, _ = m.detect(X)
    return al


def pca_proj(k):
    def f(segs, X):
        Z = np.vstack(segs)
        mu, sd = Z.mean(0), Z.std(0) + 1e-9
        U = np.linalg.svd((Z - mu) / sd, full_matrices=False)[2][:k].T
        return [((s - mu) / sd) @ U for s in segs], ((X - mu) / sd) @ U
    return f


METHODS = {
    "swcpd": None,
    "lp-sw": dict(mode="sw", combine="max"),
    "lp-learned": dict(mode="learned", combine="max"),
    "lp-hybrid": dict(mode="hybrid", combine="either"),
}


_CACHE = {}


def get(ds):
    if ds not in _CACHE:
        pk = os.path.join(HERE, "results", f"_cache_{ds}.npz")
        if os.path.exists(pk):
            _CACHE[ds] = list(np.load(pk, allow_pickle=True)["seqs"])  # our own cache file, written below
        else:
            _CACHE[ds] = LOADERS[ds]()
    return _CACHE[ds]


def job(args):
    ds, i, meth = args
    seqs = get(ds)
    seq = seqs[i]
    t0 = time.time()
    if meth == "swcpd":
        al = run_swcpd(ds, seq)
    else:
        kw = dict(METHODS[meth.split("@")[0]])
        if ds == "har":
            kw["proj"] = pca_proj(20)
        al = run_lpcpd(ds, seqs, i, **kw)
    from lpcpd import localise
    w = SWCPD_HP[ds][1] if meth == "swcpd" else lp_config(ds)["w"]
    # SWCPD reports loc = window start + w, i.e. one past the last sample used; alarm time = loc - 1
    at = [a - 1 for a in al] if meth == "swcpd" else al
    loc = sorted(set(localise(seq["X"], at, w)))
    res = metrics(seq["cps"], al, len(seq["X"]), MARGIN[ds])              # as the method reports it
    resl = metrics(seq["cps"], loc, len(seq["X"]), MARGIN[ds])            # with in-window localisation
    res.update({k + "_loc": v for k, v in resl.items()})
    # delay is always measured from the alarm time, never from the localised estimate
    d, miss = [], 0
    for tau in seq["cps"]:
        hit = [t for t, l in zip(at, localise(seq["X"], at, w)) if t >= tau and abs(l - tau) <= MARGIN[ds]]
        (d.append(min(hit) - tau) if hit else None)
    res["delay_alarm"] = float(np.mean(d)) if d else None
    res.update(name=seq["name"], method=meth, alarms=al, loc=loc, sec=time.time() - t0)
    return res


if __name__ == "__main__":
    ds = sys.argv[1]
    meths = sys.argv[2:] or list(METHODS)
    seqs = LOADERS[ds]()
    np.savez(os.path.join(HERE, "results", f"_cache_{ds}.npz"), seqs=np.array(seqs, dtype=object))
    n = len(seqs)
    t0 = time.time()
    with Pool(22) as p:
        res = p.map(job, [(ds, i, m) for m in meths for i in range(n)], chunksize=1)
    out = f"results/stage4_{ds}.json"
    old = json.load(open(out)) if os.path.exists(out) else []
    old = [r for r in old if r["method"] not in meths] + res
    json.dump(old, open(out, "w"), default=float)
    print(f"{ds}: {n} series, {time.time() - t0:.0f}s, margin {MARGIN[ds]}")
    print(f"{'method':12s} {'variant':9s} {'F1':>6s} {'AUC':>6s} {'COV':>6s} {'FP':>6s} {'miss%':>6s} {'delay':>6s}")
    for m in sorted(set(r["method"] for r in old)):
        R = [r for r in old if r["method"] == m]
        for suf, lab in (("", "reported"), ("_loc", "localised")):
            d = [r["delay_alarm"] for r in R if r.get("delay_alarm") is not None] if suf else \
                [r["delay"] for r in R if r["delay"] is not None]
            print(f"{m:12s} {lab:9s} {np.mean([r['f1' + suf] for r in R]):6.3f} {np.mean([r['auc' + suf] for r in R]):6.3f} "
                  f"{np.mean([r['cov' + suf] for r in R]):6.3f} {np.mean([r['fp' + suf] for r in R]):6.2f} "
                  f"{100*sum(r['miss' + suf] for r in R)/max(1,sum(r['n_cps'] for r in R)):6.1f} "
                  f"{np.mean(d) if d else float('nan'):6.1f}")
