"""q -> 0 'half-window' bound for ONE type-A Gaussian alternative (always rejected on the side Y > 0, arbitrary
law on the side Y < 0, conditionally independent of the nulls), exchangeable nulls with scale sigma:
  FDR/q <= 1/2 int e^{-v} h_present(v) dv + 1/2 int e^{-v} min( (m0/K) E[max_{J'<=k<=J''} (K/k) F_k(v)], 1 ) dv.
h_present: exact FDR given v with the alternative's p-value below every threshold (verify_upward.fdr_y).
usage: python halfwindow.py K ..."""
import math
import sys
from multiprocessing import Pool

import numpy as np
from numba import njit, prange
from scipy import optimize
from scipy.special import gammaln

from verify_upward import fdr_y
from window_dp import _E_core


@njit(parallel=True, cache=True)
def _both(K, sigma, vs, lg, thr):
    m1 = 1
    n = K - m1
    hp = np.zeros(vs.shape[0])
    wm = np.zeros(vs.shape[0])
    for i in prange(vs.shape[0]):
        F0 = np.empty(K)
        F1 = np.zeros(K + 1)
        rho = np.zeros(K + 1)
        af = np.ones(K, np.int64)
        for j in range(K):
            Fj = 0.5 * math.erfc(-((vs[i] - 0.5 * sigma * sigma - math.log(K / (j + 1.0))) / sigma) / math.sqrt(2.0))
            F0[j] = Fj
            F1[j + 1] = Fj
            rho[j + 1] = (K / (j + 1.0)) * Fj
        hp[i] = fdr_y(n, m1, F0, af, K)
        E = _E_core(K, m1, F1, rho, lg, thr)
        val = ((K - 1.0) / K) * E
        wm[i] = val if val < 1.0 else 1.0
    return hp, wm


def HW(K, sigma, n_gl=12, piece=0.5):
    vmin = -0.5 * sigma * sigma - 10.0 * sigma - 10.0
    vmax = 0.5 * sigma * sigma + 10.0 * sigma + math.log(K) + 40.0
    edges = np.arange(vmin, vmax + piece, piece)
    x, w = np.polynomial.legendre.leggauss(n_gl)
    a, b = edges[:-1], edges[1:]
    vs = ((0.5 * (b - a))[:, None] * x[None, :] + (0.5 * (a + b))[:, None]).ravel()
    ws = ((0.5 * (b - a))[:, None] * w[None, :]).ravel() * np.exp(-vs)
    lg = gammaln(np.arange(0, K + 2) + 1.0)
    hp, wm = _both(K, sigma, vs, lg, 1e-30)
    return 0.5 * float(ws @ hp) + 0.5 * float(ws @ wm), 0.5 * float(ws @ hp), 0.5 * float(ws @ wm)


def best(K):
    grid = np.array([3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0])
    vals = np.array([HW(K, s, n_gl=8)[0] for s in grid])
    i = int(np.argmax(vals))
    r = optimize.minimize_scalar(lambda s: -HW(K, s, n_gl=8)[0], bounds=(grid[max(i - 1, 0)], grid[min(i + 1, 7)]),
                                 method="bounded", options={"xatol": 1e-3})
    s = float(r.x)
    tot, plus, minus = HW(K, s, n_gl=12)
    return K, tot, plus, minus, s


if __name__ == "__main__":
    Ks = [int(k) for k in sys.argv[1:]]
    with Pool(min(6, len(Ks))) as p:
        for K, tot, plus, minus, s in p.imap_unordered(best, Ks):
            print(f"K={K}: half-window bound sup = {tot:.6f} (side+ exact {plus:.6f}, side- window {minus:.6f}) at sigma={s:.4f}",
                  flush=True)
