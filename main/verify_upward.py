"""Independent exact check of BH FDR for: n iid nulls given Y (T = b0 Y + s0 e) and m1 identical singular
alternatives T = mu + Y.  Method (different from blockfdr's leave-one-out downward DP):
given Y = y the alternatives' p-value p_a is fixed; with a_k = m1 * 1{p_a <= t_k},
  R = k  <=>  N0(t_k) = k - a_k  and  N0(t_j) <= j - 1 - a_j for all j > k,
  E[FDP | y] = sum_k (1 - a_k / k) P(R = k).
P(R = k) = C(n, m) F_k^m (1-F_k)^(n-m) * P(upper constraints | the n - m nulls lie above t_k), computed by an
UPWARD DP over bands k+1..K (binomial sequential allocation).  Y-integral: Gauss-Legendre on pieces split at
the alternatives' band switching points y = +-c_k - mu, |y| <= L."""
import math
import sys

import numpy as np
from numba import njit, prange
from scipy.special import ndtr, ndtri


@njit(cache=True)
def lgam(x):
    return math.lgamma(x)


@njit(cache=True)
def fdr_y(n, m1, F, aflag, K):
    """F[j] = P(null p <= t_{j+1}), j = 0..K-1;  aflag[j] = 1 if alternatives' p <= t_{j+1}."""
    lf = np.empty(n + 2)
    for i in range(n + 2):
        lf[i] = math.lgamma(i + 1.0)
    # binomial tables per band j (independent of k): T[j][left, x] = P(Bin(left, p_j) = x)
    T = np.zeros((K + 1, n + 1, n + 1))
    for j in range(2, K + 1):
        denom = 1.0 - F[j - 2]
        pj = (F[j - 1] - F[j - 2]) / denom if denom > 0 else 0.0
        if pj < 0.0:
            pj = 0.0
        if pj > 1.0:
            pj = 1.0
        for left in range(n + 1):
            if pj == 0.0:
                T[j, left, 0] = 1.0
                continue
            if pj == 1.0:
                T[j, left, left] = 1.0
                continue
            lp1 = math.log(pj); lq1 = math.log1p(-pj)
            for x in range(left + 1):
                T[j, left, x] = math.exp(lf[left] - lf[x] - lf[left - x] + x * lp1 + (left - x) * lq1)
    tot = 0.0
    for k in range(1, K + 1):
        ak = m1 * aflag[k - 1]
        m = k - ak
        if m < 0 or m > n:
            continue
        Fk = F[k - 1]
        if Fk <= 0.0 and m > 0:
            continue
        if Fk >= 1.0:
            if m != n:
                continue
            lp = 0.0
        else:
            lp = lf[n] - lf[m] - lf[n - m]
            if m > 0:
                lp += m * math.log(Fk)
            lp += (n - m) * math.log1p(-Fk)
        base = math.exp(lp)
        if base < 1e-300:
            continue
        r = n - m
        dist = np.zeros(r + 1)
        dist[0] = 1.0
        for j in range(k + 1, K + 1):
            new = np.zeros(r + 1)
            for c in range(r + 1):
                d = dist[c]
                if d < 1e-300:
                    continue
                left = r - c
                for x in range(left + 1):
                    new[c + x] += d * T[j, left, x]
            cap = j - 1 - m1 * aflag[j - 1] - m
            for c in range(r + 1):
                if c > cap:
                    new[c] = 0.0
            dist = new
        tot += (1.0 - ak / k) * base * dist.sum()
    return tot


@njit(parallel=True, cache=True)
def fdr_nodes(n, m1, b0, s0, mu, c, ys):
    K = c.shape[0]
    out = np.zeros(ys.shape[0])
    for i in prange(ys.shape[0]):
        y = ys[i]
        F = np.empty(K)
        af = np.zeros(K, np.int64)
        for j in range(K):
            F[j] = 0.5 * math.erfc(-((b0 * y - c[j]) / s0) / math.sqrt(2.0)) + 0.5 * math.erfc(-((-c[j] - b0 * y) / s0) / math.sqrt(2.0))
            af[j] = 1 if abs(mu + y) >= c[j] else 0
        out[i] = fdr_y(n, m1, F, af, K)
    return out


def fdr_total(K, m1, q, mu, b0, n_gl=24, L=12.0):
    t = q * np.arange(1, K + 1) / K
    c = -ndtri(t / 2)
    s0 = math.sqrt(1 - b0 * b0)
    bps = sorted(set([-L, L] + [v for v in np.concatenate([c - mu, -c - mu]) if -L < v < L]))
    pts = [bps[0]]
    for a, b in zip(bps[:-1], bps[1:]):
        k = max(1, int(math.ceil((b - a) / 1.0)))
        pts.extend(np.linspace(a, b, k + 1)[1:])
    x, w = np.polynomial.legendre.leggauss(n_gl)
    ys, ws = [], []
    for a, b in zip(pts[:-1], pts[1:]):
        ys.append(0.5 * (b - a) * x + 0.5 * (a + b)); ws.append(0.5 * (b - a) * w)
    ys = np.concatenate(ys); ws = np.concatenate(ws) * np.exp(-0.5 * ys ** 2) / math.sqrt(2 * math.pi)
    vals = fdr_nodes(K - m1, m1, b0, s0, mu, c, ys)
    return float(ws @ vals)


if __name__ == "__main__":
    K, m1 = 100, 2
    q = 10 ** -3.971461854835084; mu = 7.310522019665308; b0 = 0.5391889564524895
    # sanity: b0 -> 0 must give (K - m1)/K
    print("indep check:", fdr_total(20, 2, 0.1, 3.0, 1e-9, n_gl=12) / 0.1, "expect 0.9", flush=True)
    for ngl in (8, 12):
        v = fdr_total(K, m1, q, mu, b0, n_gl=ngl)
        print(f"K=100 candidate, upward DP, n_gl={ngl}: FDR/q = {v / q:.12f}", flush=True)
