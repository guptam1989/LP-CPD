"""E4 (presubmission audit, round 2): the inductive conformal martingale (icm.py) under the stage-9 protocol.

The folds, calibration split, refractory period (w), localisation variant and threshold families are those of the
score-based baselines in stage9_bench.run_scores. The fit part of the calibration data supplies the m = 200 training
observations and the standardisation, and the threshold segments supply the calibration statistics. The rules are:
    conf{a}  block-max conformal at a in {0.01, 0.05, 0.1, 0.2}     (the rule LP-CPD uses)
    q{q}     per-step calibration quantile, q in {0.99, 0.999}
    arl{a}   ICM's own rule h = log(B / a) (mean time to false alarm >= B / a for i.i.d. data; see icm.py)
Alarms are C_n > h, the same strict comparison as baselines.alarms. After an alarm, ICM restarts and stays silent
for w steps.
The output goes to results/e4/bench_{ds}_icm.json. It is kept out of results/, so the published tables stay unchanged
until the results are integrated on purpose.

usage: python stage9_icm.py {har|hasc|tep|skab|skabfree} [--folds N]   (--folds N: first N folds only, smoke test)
"""
import os, sys, json, time, traceback
os.environ.setdefault("TQDM_DISABLE", "1")
import numpy as np
from multiprocessing import Pool

import stage9_bench as sb
from baselines import conformal_threshold
from icm import ICM, BETS, seed_of


def run_icm(args):
    ds, fid = args
    c = sb.CFG[ds]
    out, t0 = [], time.time()
    try:
        for w in c["ws"]:
            fit, thr_segs, _, tests = sb.make_fold(ds, fid, w)
            for bet in BETS:
                det = ICM(bet).fit(fit)
                cal_C = [det.run(det.ncm(x), useed=1000 + i)[0] for i, x in enumerate(thr_segs)]
                cal_all = np.concatenate(cal_C)
                thrs = {f"conf{a:g}": conformal_threshold(cal_C, a, c["block"]) for a in sb.ALPHAS}
                thrs.update({f"q{q:g}": float(np.quantile(cal_all, q)) for q in sb.QUANTS})
                thrs.update({f"arl{a:g}": float(np.log(c["block"] / a)) for a in sb.ALPHAS})
                for s in tests:
                    a_s = det.ncm(s["X"])
                    for tn, th in thrs.items():
                        if th is None:
                            continue
                        _, al = det.run(a_s, h=th, refractory=w, useed=seed_of(s["name"]))
                        sb.record(s, al, f"w{w}-{bet}|{tn}", "icm", c["margin"], w, out)
    except Exception as e:
        return [], (fid, repr(e), traceback.format_exc()[-800:]), time.time() - t0
    return out, None, time.time() - t0


if __name__ == "__main__":
    ds = sys.argv[1]
    folds = sb.fold_list(ds)
    smoke = "--folds" in sys.argv
    if smoke:
        folds = folds[: int(sys.argv[sys.argv.index("--folds") + 1])]
    t0 = time.time()
    with Pool(min(23, len(folds))) as p:
        res = p.map(run_icm, [(ds, f) for f in folds], chunksize=1)
    rows = [r for o, _, _ in res for r in o]
    errs = [e for _, e, _ in res if e]
    os.makedirs("results/e4", exist_ok=True)
    out = f"results/e4/{'smoke_' if smoke else ''}bench_{ds}_icm.json"
    if errs:
        for e in errs:
            print("ERROR", e[0], e[1]); print(e[2])
        sys.exit(f"{len(errs)} of {len(folds)} folds failed; nothing written")
    tmp = out + ".tmp"
    json.dump(rows, open(tmp, "w"), default=float)
    os.replace(tmp, out)
    print(f"{ds}: {len(folds)} folds, {len(rows)} rows -> {out}, {time.time() - t0:.0f}s; "
          f"slowest fold {max(t for _, _, t in res):.0f}s")
