"""Rigorous lower bound for the FDR of two-sided BH in the counterexample structure
  K-1 nulls T_i = b Y + s e_i (s = sqrt(1-b^2)),  one alternative T = mu + Y  (singular, deterministic given Y).

Given Y = y, FDR|Y = n0 * sum_k (1/k) F_k P(R' = k-1)  (leave-one-out), and this is a polynomial with NONNEGATIVE
coefficients in the null band masses B_0..B_K (B_0 = P(p <= t_1), B_j = P(t_j < p <= t_{j+1}), B_K = P(p > t_K)),
evaluated by the "E-form" downward recursion, which uses only additions and multiplications of nonnegative numbers:
  E_{K-1}(c) = C(m,c) B_K^{m-c};  at level r: P_r = sum_{c + a_r >= r} E_r(c) F_{r+1}^c,  zero those states,
  E_{r-1}(c') = sum_{c >= c'} E_r(c) C(c,c') B_r^{c-c'},   F_s = B_0 + ... + B_{s-1},
with a_r = 1{alternative p <= t_{r+1}} (constant on a cell that contains no breakpoint y = +-c_k - mu).
Monotonicity in each B_j means: replacing every B_j by a lower bound valid on a y-cell gives a lower bound of FDR|Y on
the whole cell.  Lower bounds of B_j on a cell of half-width h: B_j(mid) - h * sup|B_j'| (mean value theorem, with an
explicit bound on |B_j'| through max |z| phi(z) or max phi(z) over the z-range of the cell).
FDR >= sum_cells [ h*2 * min_cell phi(y) ] * lowerFDR|Y(cell), cells away from breakpoints, |y| <= Ymax (dropping the
rest only lowers the bound).  Rounding: every operation is on nonnegative doubles, so relative errors are bounded by
gamma_N; a final factor (1 - 1e-9) covers them.  Band masses carry a relative safety factor (1 - 1e-9) and derivative bounds (1 + 1e-9): Phi has relative error
<= 2.5e-14 on [-12, 8] (cert_validate.py) and a difference of nearby Phi values amplifies it by at most ~230; its adequacy is checked against 50-digit mpmath in cert_validate.py.
usage: python cert.py K q mu b delta Ymax [mode]   mode = 'lower' (default) or 'mid' (plain midpoint rule, for checking)"""
import math
import sys
import time

import numpy as np
from numba import njit, prange
from scipy.special import ndtri

SQ2 = math.sqrt(2.0)
INV_SQ2PI = 1.0 / math.sqrt(2.0 * math.pi)


@njit(cache=True)
def Phi(x):
    return 0.5 * math.erfc(-x / SQ2)


@njit(cache=True)
def phi(x):
    return INV_SQ2PI * math.exp(-0.5 * x * x)


@njit(cache=True)
def dPhi(a, b):
    """Phi(a) - Phi(b) for a >= b, computed without cancellation near 1."""
    if b > 0.0:
        return Phi(-b) - Phi(-a)
    return Phi(a) - Phi(b)


@njit(cache=True)
def max_phi(lo, hi):
    """max of phi on [lo, hi]."""
    if lo <= 0.0 <= hi:
        return phi(0.0)
    if hi < 0.0:
        return phi(hi)
    return phi(lo)


@njit(cache=True)
def max_zphi(lo, hi):
    """max of |z| phi(z) on [lo, hi] (maxima at z = +-1, minimum at 0, monotone in between)."""
    if (lo <= 1.0 <= hi) or (lo <= -1.0 <= hi):
        return phi(1.0)
    a = abs(lo) * phi(lo)
    b = abs(hi) * phi(hi)
    return a if a > b else b


@njit(cache=True)
def band_masses(y, h, b, s, c, K, lower, B):
    """B[0..K]: band masses at y (lower=False) or lower bounds valid on [y-h, y+h] (lower=True)."""
    k = b / s
    ylo = y - h
    yhi = y + h
    # B_0 = Phi((by - c1)/s) + Phi((-c1 - by)/s)
    z = (b * y - c[0]) / s
    w = (-c[0] - b * y) / s
    val = Phi(z) + Phi(w)
    if lower:
        d = k * max(max_phi((b * ylo - c[0]) / s, (b * yhi - c[0]) / s), max_phi((-c[0] - b * yhi) / s, (-c[0] - b * ylo) / s))
        val = max(0.0, val - h * d * (1.0 + 1e-9)) * (1.0 - 1e-9)
    B[0] = val
    for j in range(1, K):
        # band (t_j, t_{j+1}]: c[j-1] > |T| >= c[j]  (c is 0-based: c[i] = c_{i+1})
        cj = c[j - 1]
        cj1 = c[j]
        z1 = (b * y - cj1) / s
        z2 = (b * y - cj) / s
        w1 = (-cj1 - b * y) / s
        w2 = (-cj - b * y) / s
        val = dPhi(z1, z2) + dPhi(w1, w2)
        if lower:
            dz = (cj - cj1) / s
            d = k * dz * (max_zphi((b * ylo - cj) / s, (b * yhi - cj1) / s) + max_zphi((-cj - b * yhi) / s, (-cj1 - b * ylo) / s))
            val = max(0.0, val - h * d * (1.0 + 1e-9)) * (1.0 - 1e-9)
        B[j] = val
    # B_K = P(|T| < c_K) = Phi((c_K - by)/s) - Phi((-c_K - by)/s)
    cK = c[K - 1]
    v1 = (cK - b * y) / s
    v2 = (-cK - b * y) / s
    val = dPhi(v1, v2)
    if lower:
        d = k * max(max_phi((cK - b * yhi) / s, (cK - b * ylo) / s), max_phi((-cK - b * yhi) / s, (-cK - b * ylo) / s))
        val = max(0.0, val - h * d * (1.0 + 1e-9)) * (1.0 - 1e-9)
    B[K] = val


@njit(cache=True)
def fdr_given_bands(B, a, K, n0, Cb):
    """n0 * sum_k (1/k) F_k P(R'=k-1) for nonnegative band masses B (only + and *)."""
    m = n0 - 1
    F = np.zeros(K + 2)  # F[s] = B_0 + ... + B_{s-1}
    acc = 0.0
    for s_ in range(1, K + 1):
        acc += B[s_ - 1]
        F[s_] = acc
    E = np.zeros(m + 1)
    pw = np.ones(m + 1)
    for e in range(1, m + 1):
        pw[e] = pw[e - 1] * B[K]
    for cc in range(m + 1):
        E[cc] = Cb[m, cc] * pw[m - cc]
    P = np.zeros(K)  # P[r] = P(R' = r), r = 0..K-1
    newE = np.zeros(m + 1)
    for r in range(K - 1, 0, -1):
        Fr1 = F[r + 1]
        ar = a[r]
        # P_r = sum_{c + a_r >= r} E(c) F_{r+1}^c
        tot = 0.0
        p = 1.0
        for cc in range(m + 1):
            if cc + ar >= r:
                tot += E[cc] * p
                E[cc] = 0.0
            p *= Fr1
        P[r] = tot
        if r >= 2:
            Br = B[r]
            for e in range(1, m + 1):
                pw[e] = pw[e - 1] * Br
            for c2 in range(m + 1):
                newE[c2] = 0.0
            for cc in range(m + 1):
                ec = E[cc]
                if ec == 0.0:
                    continue
                for c2 in range(cc + 1):
                    newE[c2] += ec * Cb[cc, c2] * pw[cc - c2]
            for c2 in range(m + 1):
                E[c2] = newE[c2]
    # after level 1: remaining mass (only c = 0 can survive) is P(R' = 0)
    tot = 0.0
    for cc in range(m + 1):
        tot += E[cc]
    P[0] = tot
    out = 0.0
    for k in range(1, K + 1):
        out += F[k] * P[k - 1] / k
    return n0 * out


@njit(parallel=True, cache=True)
def cells_value(ys, h, b, s, mu, c, K, n0, Cb, lower):
    out = np.zeros(ys.shape[0])
    for i in prange(ys.shape[0]):
        y = ys[i]
        B = np.zeros(K + 1)
        band_masses(y, h, b, s, c, K, lower, B)
        a = np.zeros(K, np.int64)  # a[r] = 1{|mu + y| >= c_{r+1}} = alt p <= t_{r+1}
        for r in range(1, K):
            a[r] = 1 if abs(mu + y) >= c[r] else 0
        v = fdr_given_bands(B, a, K, n0, Cb)
        if lower:
            mass = 2.0 * h * phi(max(abs(y - h), abs(y + h))) * (1.0 - 1e-12)
        else:
            mass = dPhi(y + h, y - h)
        out[i] = mass * v
    return out


def build_cells(K, c, mu, delta, Ymax, eps=1e-10):
    bps = sorted(set([v for v in np.concatenate([c - mu, -c - mu]) if -Ymax < v < Ymax] + [-Ymax, Ymax]))
    mids = []
    for lo, hi in zip(bps[:-1], bps[1:]):
        lo2, hi2 = lo + eps, hi - eps
        if hi2 <= lo2:
            continue
        n = int(math.ceil((hi2 - lo2) / delta))
        hh = (hi2 - lo2) / (2 * n)
        mids.append((lo2 + hh * (2 * np.arange(n) + 1), hh))
    return mids


def main():
    K, q, mu, b, delta, Ymax = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
    mode = sys.argv[7] if len(sys.argv) > 7 else "lower"
    s = math.sqrt(1.0 - b * b)
    t = q * np.arange(1, K + 1) / K
    c = -ndtri(t / 2.0)
    n0 = K - 1
    m = n0 - 1
    Cb = np.zeros((m + 1, m + 1))
    for n in range(m + 1):
        for k in range(n + 1):
            Cb[n, k] = float(math.comb(n, k))
    t0 = time.time()
    total = []
    ncells = 0
    for mids, hh in build_cells(K, c, mu, delta, Ymax):
        vals = cells_value(mids, hh, b, s, mu, c, K, n0, Cb, mode == "lower")
        total.append(math.fsum(vals.tolist()))
        ncells += len(mids)
    S = math.fsum(total)
    if mode == "lower":
        S *= (1.0 - 1e-9)
    print(f"K={K} q={q} mu={mu} b={b} delta={delta} Ymax={Ymax} mode={mode}: cells={ncells}  "
          f"FDR {'lower bound' if mode == 'lower' else 'midpoint'} = {S:.12e}  FDR/q = {S / q:.10f}  ({time.time() - t0:.0f}s)",
          flush=True)


if __name__ == "__main__":
    main()
