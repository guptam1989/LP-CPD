"""Vectorised lpcpd.py must reproduce Appendix A exactly for the starter configuration."""
import time
import numpy as np
import lpcpd, lpcpd_ref
from gen import noise

r = np.random.default_rng(1)
Xc = noise("t3", 3800, 20, r)
Xt = noise("t3", 400, 20, r); Xt[200:, 0] += 1.5
for mode in ("sw", "learned", "hybrid"):
    t0 = time.time(); a = lpcpd_ref.LPCPD(mode=mode, seed=3).fit(Xc); ta = time.time() - t0
    t0 = time.time(); b = lpcpd.LPCPD(mode=mode, seed=3).fit(Xc); tb = time.time() - t0
    Sa, Sb = a.raw(Xt), b.raw(Xt)
    assert np.allclose(Sa, Sb, equal_nan=True, rtol=1e-9, atol=1e-9), np.nanmax(np.abs(Sa - Sb))
    assert np.isclose(a.h, b.h), (a.h, b.h)
    assert a.detect(Xt)[0] == b.detect(Xt)[0]
    print(f"{mode:8s} identical  h={b.h:.4f}  alarms={b.detect(Xt)[0]}  fit ref {ta:.1f}s vs vec {tb:.1f}s")
print("OK")
