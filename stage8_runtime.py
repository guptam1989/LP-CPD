"""Runtime per time step (single process, quiet machine): LP-CPD scoring on CPU vs SWCPD (authors' code) on CPU and GPU,
at the settings used on each dataset. Excludes calibration (done once, offline).

LP-CPD is timed two ways: 'online' scores one window per call, as a deployed monitor would (includes the Python
overhead of each call); 'batch' scores a whole stream in one vectorised call (useful for offline evaluation only).
SWCPD's own loop is online by construction.

usage: python stage8_runtime.py [--json results/runtime.json]
"""
import os, sys, time, json, platform
os.environ["TQDM_DISABLE"] = "1"
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "SWCPD_Code"))
from src.swcpd import BaseDetector
from lpcpd2 import LPCPD2
from stage4_real import SWCPD_HP

T, T_ONLINE, REPS = 3000, 600, 3
r = np.random.default_rng(0)
rows = []
print(f"{'setting':40s} {'ms/step':>9s}")
for ds, d, w, L, chs in (("har", 20, 20, 500, [("sw", "mean", "scale"), ("sw", "dep"), ("sw", "mean", "scale", "dep")]),
                         ("hasc", 6, 500, 100, [("sw",), ("sw", "dep"), ("sw", "mean", "scale", "dep")])):
    X = r.normal(size=(T, d))
    for ch in chs:
        m = LPCPD2(w=w, L=L, block=5, channels=ch, seed=0).prepare(d, with_dep="dep" in ch)
        m.raw(X[:600])  # warm-up
        best_b, best_o = np.inf, np.inf
        for _ in range(REPS):  # best of REPS: least disturbed by other activity
            t0 = time.perf_counter(); m.raw(X); best_b = min(best_b, (time.perf_counter() - t0) / (T - w + 1))
            t0 = time.perf_counter()
            for t in range(w, w + T_ONLINE):
                m.raw(X[t - w:t])
            best_o = min(best_o, (time.perf_counter() - t0) / T_ONLINE)
        for mode, v in (("online", best_o), ("batch", best_b)):
            rows.append(dict(dataset=ds, method="LP-CPD", channels="+".join(ch), mode=mode, device="CPU", ms=1000 * v))
            print(f"{ds} LP-CPD {'+'.join(ch):22s} {mode:6s} {1000 * v:9.3f}")
    Ls, ws, p, q, K = SWCPD_HP[ds]
    for cuda in (False, True):
        det = BaseDetector(data=X.astype(np.float32), window_length=ws, max_history=K, significance=q, use_cuda=cuda)
        t0 = time.perf_counter(); det.run(n_theta=Ls, p=p, seed=2025); dt = time.perf_counter() - t0
        dev = "GPU" if cuda else "CPU"
        rows.append(dict(dataset=ds, method="SWCPD", channels=f"L={Ls}", mode="online", device=dev, ms=1000 * dt / (T - ws)))
        print(f"{ds} SWCPD L={Ls} ({dev}){'':19s} {1000 * dt / (T - ws):9.3f}")
if "--json" in sys.argv:
    meta = dict(cpu=platform.processor(), python=platform.python_version(), numpy=np.__version__, T=T, T_online=T_ONLINE)
    json.dump(dict(meta=meta, rows=rows), open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
