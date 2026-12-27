"""Equal tuning budget for the baseline: SWCPD (authors' code, GPU) over a grid of q, other
hyperparameters as in the paper, scored as reported and with the same in-window localisation.

usage: python stage4_swcpd_grid.py {har|hasc|occupancy} [q ...]
"""
import os, sys, json, time
os.environ["TQDM_DISABLE"] = "1"
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "SWCPD_Code"))
from src.swcpd import BaseDetector  # noqa: E402
import data
from stage4_real import metrics, MARGIN, SWCPD_HP
from lpcpd import localise

ds = sys.argv[1]
qs = [float(x) for x in sys.argv[2:]] or [0.01, 0.05, 0.075, 0.1, 0.2]
seqs = {"har": data.load_har, "hasc": data.load_hasc, "occupancy": data.load_occupancy}[ds]()
L, w, p, _, K = SWCPD_HP[ds]
shard = os.environ.get("SHARD")  # "i/n": process every n-th series starting at i, own output file
if shard:
    i0, ns = map(int, shard.split("/"))
    seqs = seqs[i0::ns]
out = f"results/e3/swcpd_grid_{ds}" + (f"_s{shard.replace('/', 'of')}" if shard else "") + ".json"
sub = os.environ.get("SUB")  # "j/m": split a shard's unfinished series over m extra processes
if sub:
    j0, ms = map(int, sub.split("/"))
    prev = json.load(open(out)) if os.path.exists(out) else []
    left = [s for s in seqs if any((s["name"], q) not in {(r["name"], r["q"]) for r in prev} for q in qs)]
    seqs = left[j0::ms]
    out = out[:-5] + f"_sub{j0}of{ms}.json"
    rows = json.load(open(out)) if os.path.exists(out) else []
    done = {(r["name"], r["q"]) for r in prev + rows}
else:
    rows = json.load(open(out)) if os.path.exists(out) else []
    done = {(r["name"], r["q"]) for r in rows}
t0 = time.time()
for q in qs:
    for s in seqs:
        if (s["name"], q) in done:
            continue
        if len(s["X"]) < w + 2:  # shorter than one window: SWCPD's dataset length would be negative
            al = []
        else:
            det = BaseDetector(data=s["X"].astype(np.float32), window_length=w, max_history=K, significance=q, use_cuda=True)
            det.run(n_theta=L, p=p, seed=2025)
            al = [int(a) for a in det.change_points["loc"]]
        at = [a - 1 for a in al]
        loc = sorted(set(localise(s["X"], at, w)))
        rec = metrics(s["cps"], al, len(s["X"]), MARGIN[ds])
        recl = metrics(s["cps"], loc, len(s["X"]), MARGIN[ds])
        rec.update({k + "_loc": v for k, v in recl.items()})
        rec.update(name=s["name"], subject=str(s["subject"]), q=q, alarms=al, loc=loc)
        rows.append(rec)
        if len(rows) % 10 == 0:
            json.dump(rows, open(out, "w"), default=float)  # resumable
    json.dump(rows, open(out, "w"), default=float)
    print(f"q={q} done, {time.time() - t0:.0f}s", flush=True)

print(f"{'q':>6s} | {'F1':>5s} {'COV':>5s} {'FP':>5s} {'miss%':>5s} | localised: {'F1':>5s} {'COV':>5s} {'FP':>5s} {'miss%':>5s}")
for q in sorted(set(r["q"] for r in rows)):
    R = [r for r in rows if r["q"] == q]
    nc = sum(r["n_cps"] for r in R) or 1
    f = lambda k: np.mean([r[k] for r in R])
    print(f"{q:6.3f} | {f('f1'):5.3f} {f('cov'):5.3f} {f('fp'):5.2f} {100*sum(r['miss'] for r in R)/nc:5.1f} |"
          f"            {f('f1_loc'):5.3f} {f('cov_loc'):5.3f} {f('fp_loc'):5.2f} {100*sum(r['miss_loc'] for r in R)/nc:5.1f}")
