"""q -> 0 limit of the window upper bound (one-factor, one exchangeable null block with b = sqrt(1 - sigma^2/c^2),
m1 alternatives of ANY law, conditionally independent of the nulls given Y):
  W(K, m1, sigma) = int e^{-v} min( (m0/K) E[ max_{J' <= k <= J''} (K/k) F_k(v) ], 1 ) dv,
  F_k(v) = Phi((v - sigma^2/2 - log(K/k)) / sigma),
J', J'' from the iid counts of the other m0 - 1 nulls (window_dp._E_core).  usage: python limit_window.py K,m1 ..."""
import math
import sys
from multiprocessing import Pool

import numpy as np
from numba import njit, prange
from scipy import optimize
from scipy.special import gammaln

from window_dp import _E_core


@njit(cache=True)
def _Phi(x):
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


@njit(parallel=True, cache=True)
def _vals(K, m1, sigma, vs, lg, thr):
    out = np.zeros(vs.shape[0])
    m0 = K - m1
    for i in prange(vs.shape[0]):
        F = np.zeros(K + 1)
        rho = np.zeros(K + 1)
        for j in range(1, K + 1):
            F[j] = _Phi((vs[i] - 0.5 * sigma * sigma - math.log(K / j)) / sigma)
            rho[j] = (K / j) * F[j]
        E = _E_core(K, m1, F, rho, lg, thr)
        val = (m0 / K) * E
        out[i] = val if val < 1.0 else 1.0
    return out


def W(K, m1, sigma, n_gl=16, piece=0.5):
    vmin = -0.5 * sigma * sigma - 10.0 * sigma - 10.0
    vmax = 0.5 * sigma * sigma + 10.0 * sigma + math.log(K) + 40.0
    edges = np.arange(vmin, vmax + piece, piece)
    x, w = np.polynomial.legendre.leggauss(n_gl)
    a, b = edges[:-1], edges[1:]
    vs = (0.5 * (b - a))[:, None] * x[None, :] + (0.5 * (a + b))[:, None]
    ws = (0.5 * (b - a))[:, None] * w[None, :] * np.exp(-vs)
    vs, ws = vs.ravel(), ws.ravel()
    lg = gammaln(np.arange(0, K + 2) + 1.0)
    return float(ws @ _vals(K, m1, sigma, vs, lg, 1e-30))


def best(arg):
    K, m1 = arg
    grid = np.array([1.5, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0, 10.0])
    vals = np.array([W(K, m1, s, n_gl=8) for s in grid])
    i = int(np.argmax(vals))
    r = optimize.minimize_scalar(lambda s: -W(K, m1, s, n_gl=8), bounds=(grid[max(i - 1, 0)], grid[min(i + 1, 11)]),
                                 method="bounded", options={"xatol": 1e-4})
    s = float(r.x)
    return K, m1, W(K, m1, s, n_gl=8), W(K, m1, s, n_gl=16), s, vals.round(5).tolist()


if __name__ == "__main__":
    # sanity: one null, no alternative is not allowed (m1 >= 1); check sigma-insensitivity of K=2,m1=1 is not needed
    args = [tuple(map(int, a.split(","))) for a in sys.argv[1:]]
    with Pool(min(8, len(args))) as p:
        for K, m1, v8, v16, s, vals in p.imap_unordered(best, args):
            print(f"K={K} m1={m1}: limit window bound sup = {v16:.6f} (n_gl 8: {v8:.6f}) at sigma = {s:.4f}", flush=True)
