"""Real-data loaders. Files are parsed as data only (ast.literal_eval, never eval)."""
import ast, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DS = os.path.join(HERE, "..", "datasets")
REPO = os.path.join(HERE, "..", "SWCPD_Code")
# Gyroscope is missing in all 144 outdoor series, so acc + mag (6 channels) are used for every series.
IMU = ["x-acc", "y-acc", "z-acc", "x-mag", "y-mag", "z-mag"]


def _arr(s):
    v = ast.literal_eval(s)
    return np.asarray(v, dtype=float)


def load_occupancy():
    X = pd.read_csv(os.path.join(REPO, "data/Occupancy/Occupancy.csv")).iloc[:, 1:].to_numpy(float)
    gt = pd.read_csv(os.path.join(REPO, "data/Occupancy/OccupancyTargets.csv")).iloc[:, 1:].to_numpy().ravel().astype(int)
    return [dict(name="occupancy", subject="occ", X=X, cps=list(gt))]


def load_hasc():
    """All 250 HASC series, 6 channels (acc + mag; lat/lon/speed empty indoors, gyro empty outdoors)."""
    df = pd.read_csv(os.path.join(DS, "hasc/has2023_master.csv.zip"), compression="zip", dtype=str)
    out = []
    for _, r in df.iterrows():
        X = np.column_stack([_arr(r[c]) for c in IMU])
        out.append(dict(name=f"hasc{int(r.ts_id)}", ts_id=int(r.ts_id), subject=f"{r.group}-{r.subject}",
                        group=r.group, X=X, cps=[int(c) for c in ast.literal_eval(r.change_points)]))
    return out


def load_har():
    """One sequence per subject (30), recording order kept, 561 features; CP where the activity changes."""
    base = os.path.join(DS, "har", "UCI HAR Dataset")
    seqs = []
    for part in ("train", "test"):
        X = np.loadtxt(os.path.join(base, part, f"X_{part}.txt"))
        y = np.loadtxt(os.path.join(base, part, f"y_{part}.txt"), dtype=int)
        s = np.loadtxt(os.path.join(base, part, f"subject_{part}.txt"), dtype=int)
        for subj in np.unique(s):
            idx = np.where(s == subj)[0]
            yy = y[idx]
            cps = list(np.where(np.diff(yy) != 0)[0] + 1)
            seqs.append(dict(name=f"har{subj}", subject=int(subj), X=X[idx], y=yy, cps=[int(c) for c in cps]))
    return sorted(seqs, key=lambda d: d["subject"])


TEP_ONSET = 160  # faults are introduced after 8 h = 160 samples (3-min sampling) in every *_te file
SKAB_CAL = 400   # SKAB convention: the first 400 samples of each experiment serve as normal training data


def load_tep():
    """Tennessee Eastman (Braatz): calibration = d00.dat (500 normal samples; stored transposed in the file);
    test series = d00_te (normal, no change) + d01_te..d21_te (one change at sample 160). 52 variables."""
    base = os.path.join(DS, "tep")
    cal = np.loadtxt(os.path.join(base, "d00.dat")).T
    seqs = [dict(name="tep00", subject="tep00", X=np.loadtxt(os.path.join(base, "d00_te.dat")), cps=[])]
    for f in range(1, 22):
        seqs.append(dict(name=f"tep{f:02d}", subject=f"tep{f:02d}", fault=f,
                         X=np.loadtxt(os.path.join(base, f"d{f:02d}_te.dat")), cps=[TEP_ONSET]))
    return cal, seqs


def load_skab(include_contaminated=False):
    """SKAB: 34 experiments, 8 sensors, 1 Hz. Each series keeps its first SKAB_CAL samples as 'cal' and the rest as
    the test stream (change points shifted accordingly). other/2.csv has anomalies inside its first 400 samples
    (change points 104, 144), so it is excluded unless include_contaminated."""
    import glob
    out = []
    for f in sorted(glob.glob(os.path.join(DS, "skab", "data", "*", "*.csv"))):
        grp, nm = os.path.basename(os.path.dirname(f)), os.path.splitext(os.path.basename(f))[0]
        if grp == "anomaly-free":
            continue
        df = pd.read_csv(f, sep=";")
        X = df.drop(columns=["datetime", "anomaly", "changepoint"]).to_numpy(float)
        cps = [int(c) for c in np.flatnonzero(df["changepoint"].to_numpy() > 0)]
        if min(cps) < SKAB_CAL and not include_contaminated:
            continue
        out.append(dict(name=f"skab_{grp}_{nm}", subject=f"skab_{grp}_{nm}", group=grp, cal=X[:SKAB_CAL],
                        X=X[SKAB_CAL:], cps=[c - SKAB_CAL for c in cps if c >= SKAB_CAL]))
    return out


def load_skab_free():
    df = pd.read_csv(os.path.join(DS, "skab", "data", "anomaly-free", "anomaly-free.csv"), sep=";")
    return df.drop(columns=["datetime"]).to_numpy(float)


def segments(seq, min_len):
    """Change-free segments of a sequence that are at least min_len long."""
    b = [0] + list(seq["cps"]) + [len(seq["X"])]
    return [seq["X"][a:c] for a, c in zip(b[:-1], b[1:]) if c - a >= min_len]


if __name__ == "__main__":
    for nm, f in (("occupancy", load_occupancy), ("hasc", load_hasc), ("har", load_har)):
        S = f()
        L = [len(s["X"]) for s in S]; K = [len(s["cps"]) for s in S]
        print(f"{nm:9s} n={len(S):3d} d={S[0]['X'].shape[1]:3d} len {min(L)}-{max(L)} (mean {np.mean(L):.0f}) "
              f"cps {min(K)}-{max(K)} zero-cp series {sum(k == 0 for k in K)} subjects {len(set(s['subject'] for s in S))}"
              f" nan {sum(np.isnan(s['X']).sum() for s in S)}")
