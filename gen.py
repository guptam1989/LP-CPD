"""Synthetic stream generators shared by all stages. All noise has unit marginal variance."""
import numpy as np


def noise(kind, T, d, r):
    if kind == "gauss":
        return r.normal(size=(T, d))
    if kind == "t3":
        return r.standard_t(3, size=(T, d)) / np.sqrt(3)
    if kind.startswith("ar"):
        phi = float(kind[2:])
        burn = 200
        e = r.normal(size=(T + burn, d)) * np.sqrt(1 - phi ** 2)
        x = np.zeros((T + burn, d))
        for t in range(1, T + burn):
            x[t] = phi * x[t - 1] + e[t]
        return x[burn:]
    raise ValueError(kind)


def inject(X, tau, kind, k, size, r=None):
    """Apply a change at time tau to the first k features.

    mean: shift by `size`; var: scale by (1+size); corr: introduce correlation `size`
    between consecutive pairs of the first k features while keeping marginal variance 1.
    """
    X = X.copy()
    if kind == "mean":
        X[tau:, :k] += size
    elif kind == "var":
        X[tau:, :k] *= (1 + size)
    elif kind == "corr":
        rho = size
        a = np.sqrt((1 + np.sqrt(1 - rho ** 2)) / 2); b = rho / (2 * a)  # [[a,b],[b,a]] has unit diag, corr rho
        for j in range(0, k - 1, 2):
            u, v = X[tau:, j].copy(), X[tau:, j + 1].copy()
            X[tau:, j], X[tau:, j + 1] = a * u + b * v, b * u + a * v
    else:
        raise ValueError(kind)
    return X
