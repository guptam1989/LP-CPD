"""Stage 0: reproduce SWCPD on Occupancy with the authors' own code and notebook settings."""
import os, sys, time
import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "SWCPD_Code"))
sys.path.insert(0, REPO)
from src.swcpd import BaseDetector  # noqa: E402

occ = pd.read_csv(os.path.join(REPO, "data/Occupancy/Occupancy.csv")).iloc[:, 1:]
gt = list(pd.read_csv(os.path.join(REPO, "data/Occupancy/OccupancyTargets.csv")).iloc[:, 1:].to_numpy().flatten())
X = occ.to_numpy().astype(np.float32)
print("data", X.shape, "ground truth", gt)

t0 = time.time()
det = BaseDetector(data=X, window_length=500, max_history=500, significance=0.05, use_cuda=True)
det.run(p=2, n_theta=1000, explanations=False)
el = time.time() - t0
print("device", det.device, "runtime %.1fs" % el)
print("detections", det.change_points["loc"])
f1, cov, auc, fp, dd = det.evaluate(gt, 30, return_outputs=True)
print("REPRO f1=%.4f auc=%.4f covering=%.4f fp=%d (paper notebook: 0.5833 / 0.5874 / 0.8045 / 4)" % (f1, auc, cov, fp))
