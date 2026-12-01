"""Exact BH FDR (two-sided) for: n0 exchangeable nulls X_i = b Y + sqrt(1-b^2) e_i, plus ONE alternative
T = mu + c Y + sqrt(1-c^2) e (|c| <= 1), plus n_ind independent nulls folded into the null block via b-mixture is NOT
supported (use n_ind = 0). Integration over Y: Gauss-Legendre on pieces split at the alternative's breakpoints.
Given Y, nulls are iid -> multinomial band counts; FDP table over (null counts, alt band) is precomputed."""
import itertools
from functools import lru_cache

import numpy as np
from scipy.special import gammaln, ndtr, ndtri


def crit(K, q):
    t = q * np.arange(1, K + 1) / K
    return t, -ndtri(t / 2)


@lru_cache(maxsize=None)
def table(K, n0):
    rows = [np.bincount(np.array(cmb, int), minlength=K + 1) for cmb in itertools.combinations_with_replacement(range(K + 1), n0)]
    C = np.array(rows, dtype=np.int64)
    logc = gammaln(n0 + 1) - gammaln(C + 1).sum(axis=1)
    M = len(C)
    T = np.zeros((M, K + 1))
    ks = np.arange(1, K + 1)
    for j in range(K + 1):
        ca = np.zeros(K + 1, np.int64); ca[j] = 1
        N = np.cumsum(C + ca, axis=1)[:, :K]
        R = ((N >= ks) * ks).max(axis=1)
        V = np.where(R > 0, np.cumsum(C, axis=1)[np.arange(M), np.maximum(R - 1, 0)], 0)
        T[:, j] = V / np.maximum(R, 1)
    return C, logc, T


def band_probs(m, s, c):
    """m: (N,) conditional means, s scalar sd; returns (N, K+1)."""
    if s == 0:
        a = np.abs(m)[:, None]
        b = (a < c[None, :]).sum(axis=1)
        P = np.zeros((len(m), len(c) + 1)); P[np.arange(len(m)), b] = 1.0
        return P
    G = ndtr((m[:, None] - c[None, :]) / s) + ndtr((-c[None, :] - m[:, None]) / s)
    return np.maximum(np.diff(np.concatenate([np.zeros((len(m), 1)), G, np.ones((len(m), 1))], axis=1), axis=1), 0.0)


def fdr(K, q, n0, b, mu, c, ngl=40, L=9.0):
    """FDR/q with n0 = K - 1 nulls."""
    assert n0 == K - 1
    t, cr = crit(K, q)
    C, logc, T = table(K, n0)
    s0 = np.sqrt(max(1 - b * b, 0.0)); sa = np.sqrt(max(1 - c * c, 0.0))
    bps = [-L, L]
    if c != 0:
        for v in np.concatenate([cr, -cr]):
            y = (v - mu) / c
            if -L < y < L:
                bps.append(y)
    if b != 0:
        for v in np.concatenate([cr, -cr]):
            y = v / b
            if -L < y < L:
                bps.append(y)
    bps = np.unique(bps)
    x, w = np.polynomial.legendre.leggauss(ngl)
    ys, ws = [], []
    for lo, hi in zip(bps[:-1], bps[1:]):
        ys.append(0.5 * (hi - lo) * x + 0.5 * (hi + lo)); ws.append(0.5 * (hi - lo) * w)
    y = np.concatenate(ys); wy = np.concatenate(ws) * np.exp(-0.5 * y ** 2) / np.sqrt(2 * np.pi)
    P0 = band_probs(b * y, s0, cr)  # (N, K+1)
    Pa = band_probs(mu + c * y, sa, cr)
    with np.errstate(divide="ignore"):
        lP0 = np.where(P0 > 0, np.log(np.where(P0 > 0, P0, 1.0)), -1e250)
    tot = 0.0
    for a in range(0, len(y), 64):
        lp = logc[None, :] + (lP0[a:a + 64] @ C.T.astype(float))  # (n, M)
        pass
        pr = np.exp(lp)
        tot += float(wy[a:a + 64] @ np.einsum("nm,mj,nj->n", pr, T, Pa[a:a + 64]))
    return tot / q


if __name__ == "__main__":
    # checks: b=1 limit with c=-1 vs f1 identical-null formula (K-1)(2K+1)/(2K^2); b=0 -> (K-1)/K
    for K in (4, 6):
        print(K, fdr(K, 0.05, K - 1, 0.0, 3.0, -0.5), (K - 1) / K, fdr(K, 0.05, K - 1, 0.999999, 4.0, -1.0),
              (K - 1) * (2 * K + 1) / (2 * K * K))
