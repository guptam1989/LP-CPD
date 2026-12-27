"""lpcpd2 with channels (sw, mean) must equal lpcpd hybrid/either; single channels must equal sw / learned."""
import numpy as np
import lpcpd, lpcpd2
from gen import noise, inject

r = np.random.default_rng(5)
Xc = noise("t3", 6000, 20, r)
Xt = inject(noise("t3", 400, 20, r), 200, "mean", 1, 1.5)
pairs = [(dict(mode="hybrid", combine="either"), ("sw", "mean")),
         (dict(mode="sw"), ("sw",)), (dict(mode="learned"), ("mean",))]
for kw1, ch in pairs:
    a = lpcpd.LPCPD(seed=7, **kw1).fit(Xc)
    b = lpcpd2.LPCPD2(seed=7, channels=ch).fit(Xc)
    za, zb = a.score(Xt), b.score(Xt)
    if kw1["mode"] == "hybrid":
        assert np.allclose(a.hc, b.hc), (a.hc, b.hc)
    else:
        assert np.allclose(a.h, b.hc[0]); za = za / a.h
    assert np.allclose(za, zb, equal_nan=True)
    assert a.detect(Xt)[0] == b.detect(Xt)[0]
    print(ch, "identical", b.detect(Xt)[0])

# the scale channel should react to a variance change on one feature that the others mostly miss
hits = {c: 0 for c in (("sw",), ("mean",), ("scale",), ("sw", "mean", "scale"))}
for s in range(30):
    rr = np.random.default_rng([9, s])
    Xc = noise("gauss", 8000, 20, rr)
    Xt = inject(noise("gauss", 250, 20, rr), 150, "var", 2, 1.0)
    for c in hits:
        m = lpcpd2.LPCPD2(seed=s, channels=c).fit(Xc)
        al, _ = m.detect(Xt)
        hits[c] += any(150 <= a < 200 for a in al)
print("variance change (2 of 20 features, sd x2), detected out of 30:", hits)
