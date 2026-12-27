"""Stage 4b: leave-one-subject-out evaluation of LP-CPD v2 on real data, one fold per held-out subject.

Per fold: calibration segments come only from other subjects; raw 3-channel scores are computed once
for calibration segments and test series and shared by every configuration
(channel subset x alpha x re-arm policy). Reports alarms as-is and with in-window localisation.

usage: python stage4b.py {har|hasc} [dep]
"""
import os, sys, json, time, itertools
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "SWCPD_Code"))
import data
from stage4_real import metrics, MARGIN, pca_proj
from lpcpd2 import LPCPD2, localise

CFG = {  # w, block, L, max calibration segments, PCA dims
    "har": dict(w=20, block=5, L=500, max_segs=10_000, pca=20, alphas=(0.05, 0.2)),
    "hasc": dict(w=500, block=250, L=100, max_segs=300, pca=None, alphas=(0.05, 0.01)),
}
CHANNELS = [("sw",), ("sw", "mean"), ("sw", "mean", "scale"), ("mean", "scale")]
DEP = len(sys.argv) > 2 and sys.argv[2] == "dep"  # second run: configurations with the dependence channel
if DEP:
    CHANNELS = [("sw", "dep"), ("sw", "scale", "dep"), ("sw", "mean", "scale", "dep")]
# A5 sensitivity overrides: SENS_W, SENS_BLOCK, SENS_CH ("sw+mean+scale,sw"), SENS_ALPHA ("0.2")
SUFFIX = ""
if os.environ.get("SENS_W"):
    for _ds in CFG:
        CFG[_ds] = dict(CFG[_ds], w=int(os.environ["SENS_W"]), block=int(os.environ["SENS_BLOCK"]),
                        alphas=tuple(float(a) for a in os.environ["SENS_ALPHA"].split(",")))
    CHANNELS = [tuple(c.split("+")) for c in os.environ["SENS_CH"].split(",")]
    SUFFIX = f"_sens_w{os.environ['SENS_W']}_b{os.environ['SENS_BLOCK']}"
# RES_FLOOR=1: LP-CPD with the resolution floor on the per-window scale (lpcpd2.resolution_floor), output suffix _rf
RF = os.environ.get("RES_FLOOR") == "1"
if RF:
    SUFFIX += "_rf"


def fold(args):
    ds, subj = args
    c = CFG[ds]
    seqs = data.load_har() if ds == "har" else data.load_hasc()
    test = [s for s in seqs if s["subject"] == subj]
    pool = [seg for q in seqs if q["subject"] != subj for seg in data.segments(q, c["w"] + c["block"] + 2)]
    r = np.random.default_rng([7, *str(subj).encode()])  # deterministic per fold
    segs = [pool[k] for k in r.permutation(len(pool))[:c["max_segs"]]]
    Xs = [s["X"] for s in test]
    if c["pca"]:  # PCA fitted on calibration segments only
        segs, Z = pca_proj(c["pca"])(segs, np.vstack(Xs))
        Xs = _split(Z, test)
    t0 = time.time()
    # floor from the scaling segments only: the same segments fit_segments uses for the tail constants
    base = LPCPD2(w=c["w"], L=c["L"], block=c["block"], seed=0, res_floor=RF).prepare(
        segs[0].shape[1], with_dep=DEP, X_floor=np.vstack(segs[:max(1, len(segs) // 5)]))
    raw_cal = [base.raw(x) for x in segs]
    raw_test = [base.raw(x) for x in Xs]
    t_raw = time.time() - t0
    out = []
    for ch, a in itertools.product(CHANNELS, c["alphas"]):
        m = LPCPD2(w=c["w"], L=c["L"], block=c["block"], alpha=a, channels=ch, seed=0, res_floor=RF)
        try:
            m.fit_segments(segs, raws=raw_cal)
        except ValueError as e:
            out.append(dict(subject=str(subj), channels=ch, alpha=a, error=str(e)))
            continue
        for rearm in ("w", "h"):
            q = c["w"] if rearm == "w" else c["w"] // 2
            for s, X, R in zip(test, Xs, raw_test):
                al, _ = m.detect(X, refractory=q, S=R)
                loc = sorted(set(localise(X, al, c["w"])))
                rec = metrics(s["cps"], al, len(X), MARGIN[ds])
                recl = metrics(s["cps"], loc, len(X), MARGIN[ds])
                rec.update({k + "_loc": v for k, v in recl.items()})
                rec.update(name=s["name"], subject=str(subj), channels="+".join(ch), alpha=a, rearm=rearm,
                           n_blocks=int(m.n_blocks), alarms=al, loc=loc)
                out.append(rec)
    return out, t_raw


def _split(Z, test):
    out, i = [], 0
    for s in test:
        out.append(Z[i:i + len(s["X"])]); i += len(s["X"])
    return out


if __name__ == "__main__":
    ds = sys.argv[1]
    seqs = data.load_har() if ds == "har" else data.load_hasc()
    subs = sorted(set(s["subject"] for s in seqs), key=str)
    t0 = time.time()
    with Pool(min(22, len(subs))) as p:
        res = p.map(fold, [(ds, s) for s in subs], chunksize=1)
    rows = [r for o, _ in res for r in o]
    json.dump(rows, open(f"results/stage4b_{ds}" + ("_dep" if DEP else "") + SUFFIX + ".json", "w"), default=float)
    print(f"{ds}: {len(subs)} folds, {time.time() - t0:.0f}s (raw-score time per fold {np.mean([t for _, t in res]):.0f}s)")
    errs = [r for r in rows if "error" in r]
    if errs:
        print("calibration errors:", {(r['channels'], r['alpha']): r['error'] for r in errs})
    ok = [r for r in rows if "error" not in r]
    print(f"{'channels':16s} {'alpha':>5s} {'rearm':>5s} | {'F1':>5s} {'COV':>5s} {'FP':>5s} {'miss%':>5s} | localised: {'F1':>5s} {'COV':>5s} {'FP':>5s} {'miss%':>5s}")
    for key in sorted(set((r["channels"], r["alpha"], r["rearm"]) for r in ok)):
        R = [r for r in ok if (r["channels"], r["alpha"], r["rearm"]) == key]
        nc = sum(r["n_cps"] for r in R) or 1
        f = lambda k: np.mean([r[k] for r in R])
        print(f"{key[0]:16s} {key[1]:5.2f} {key[2]:>5s} | {f('f1'):5.3f} {f('cov'):5.3f} {f('fp'):5.2f} {100*sum(r['miss'] for r in R)/nc:5.1f} |"
              f"            {f('f1_loc'):5.3f} {f('cov_loc'):5.3f} {f('fp_loc'):5.2f} {100*sum(r['miss_loc'] for r in R)/nc:5.1f}")
