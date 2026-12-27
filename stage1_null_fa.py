"""Stage 1: false-alarm rate of the authors' SWCPD on change-free streams (gap G2).

Settings follow pilot A: w=50, n_theta=500, max_history=50, p=2, T=1000 per stream, nominal q=0.05.
100 streams per (d, noise) cell, CPU workers in parallel.
"""
import os, sys, json, time
os.environ["TQDM_DISABLE"] = "1"
import numpy as np
from multiprocessing import Pool

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "SWCPD_Code"))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen import noise  # noqa: E402


def one(args):
    import torch
    torch.set_num_threads(1)
    from src.swcpd import BaseDetector
    d, kind, s = args
    r = np.random.default_rng(10_000 + 97 * d + s)
    X = noise(kind, 1000, d, r).astype(np.float32)
    det = BaseDetector(data=X, window_length=50, max_history=50, significance=0.05, use_cuda=False)
    det.run(n_theta=500, p=2, seed=s)
    # share of steps over the threshold (one-step test) and number of alarms (rising edges)
    cs, up = np.array(det.cumsum[1:]), np.array(det.upper[:-1])
    return dict(d=d, kind=kind, s=s, over=float((cs >= up).mean()), alarms=len(det.change_points["loc"]),
                steps=len(cs))


if __name__ == "__main__":
    jobs = [(d, k, s) for d in (5, 20, 100) for k in ("gauss", "t3", "ar0.7") for s in range(100)]
    t0 = time.time()
    with Pool(22) as p:
        res = p.map(one, jobs, chunksize=4)
    json.dump(res, open("results/stage1_null_fa.json", "w"))
    print("time %.0fs" % (time.time() - t0))
    print("%4s %-6s %10s %18s %8s" % ("d", "noise", "share>thr", "alarms/1000 steps", "95%CI"))
    for d in (5, 20, 100):
        for k in ("gauss", "t3", "ar0.7"):
            R = [x for x in res if x["d"] == d and x["kind"] == k]
            ov = np.array([x["over"] for x in R]); al = np.array([x["alarms"] * 1000 / x["steps"] for x in R])
            se = ov.std(ddof=1) / np.sqrt(len(ov))
            print("%4d %-6s %10.3f %18.1f  [%.3f, %.3f]" % (d, k, ov.mean(), al.mean(), ov.mean() - 1.96 * se, ov.mean() + 1.96 * se))
