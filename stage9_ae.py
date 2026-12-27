"""E2 (presubmission audit, round 2): the convolutional-autoencoder detector (ae.py) under the stage-9 protocol.

It uses the same folds, calibration split, refractory period (w), localisation variant and threshold families as the
score-based baselines in stage9_bench.run_scores. The autoencoder trains on the fit part of the calibration data (the
first 40% of the change-free segments on HAR/HASC, the first 200 or 250 calibration samples on SKAB/TEP). The threshold
segments supply the calibration scores. Rules: conf{a} (block-max conformal, a in {0.01, 0.05, 0.1, 0.2}) and q{q}
(per-step calibration quantile, the usual rule for reconstruction-error detectors). Each fold and window trains one
network, which gives both scores (rec, lat).
Output: results/e2/bench_{ds}_ae.json (kept out of results/ until the results are integrated on purpose).

usage: python stage9_ae.py {har|hasc|tep|skab|skabfree} [--folds N] [--procs P]
"""
import os, sys, json, time, traceback, zlib
os.environ.setdefault("TQDM_DISABLE", "1")
import numpy as np
from multiprocessing import Pool

import stage9_bench as sb
from baselines import conformal_threshold, alarms


def run_ae(args):
    ds, fid = args
    import torch
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    from ae import AEDetector, SCORES
    c = sb.CFG[ds]
    out, info, t0 = [], [], time.time()
    try:
        for w in c["ws"]:
            fit, thr_segs, cal, tests = sb.make_fold(ds, fid, w)
            fit_segs = cal[: len(cal) - len(thr_segs)] if ds in ("har", "hasc") else [fit]
            det = AEDetector(w, seed=zlib.crc32(f"{ds}|{fid}|{w}".encode())).fit(fit_segs)
            info.append(dict(fold=fid, w=w, steps=det.train_steps, val_loss=det.val_loss))
            cal_sc = [det.scores(x) for x in thr_segs]
            test_sc = [det.scores(s["X"]) for s in tests]
            for k in SCORES:
                cs = [d[k] for d in cal_sc]
                cal_all = np.concatenate([v[~np.isnan(v)] for v in cs])
                thrs = {f"conf{a:g}": conformal_threshold(cs, a, c["block"]) for a in sb.ALPHAS}
                thrs.update({f"q{q:g}": float(np.quantile(cal_all, q)) for q in sb.QUANTS} if len(cal_all) else {})
                for s, sc in zip(tests, test_sc):
                    for tn, th in thrs.items():
                        if th is None:
                            continue
                        sb.record(s, alarms(sc[k], th, w), f"w{w}-{k}|{tn}", "ae", c["margin"], w, out)
    except Exception as e:
        return [], [], (fid, repr(e), traceback.format_exc()[-800:]), time.time() - t0
    return out, info, None, time.time() - t0


if __name__ == "__main__":
    ds = sys.argv[1]
    folds = sb.fold_list(ds)
    smoke = "--folds" in sys.argv
    if smoke:
        folds = folds[: int(sys.argv[sys.argv.index("--folds") + 1])]
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 4  # GPU processes
    t0 = time.time()
    with Pool(min(procs, len(folds))) as p:
        res = p.map(run_ae, [(ds, f) for f in folds], chunksize=1)
    rows = [r for o, _, _, _ in res for r in o]
    info = [i for _, inf, _, _ in res for i in inf]
    errs = [e for _, _, e, _ in res if e]
    os.makedirs("results/e2", exist_ok=True)
    out = f"results/e2/{'smoke_' if smoke else ''}bench_{ds}_ae.json"
    if errs:
        for e in errs:
            print("ERROR", e[0], e[1]); print(e[2])
        sys.exit(f"{len(errs)} of {len(folds)} folds failed; nothing written")
    tmp = out + ".tmp"
    json.dump(rows, open(tmp, "w"), default=float)
    os.replace(tmp, out)
    json.dump(info, open(out.replace(".json", "_train.json"), "w"), default=float, indent=0)
    print(f"{ds}: {len(folds)} folds, {len(rows)} rows -> {out}, {time.time() - t0:.0f}s; "
          f"slowest fold {max(t for _, _, _, t in res):.0f}s; training steps "
          f"{min(i['steps'] for i in info)}-{max(i['steps'] for i in info)}")
