"""Refined upper bound for one-factor models with ONE exchangeable null block (loading b), ANY alternatives.
Given Y, R' (shifted step-up count of the other K-1 tests) is stochastically at least R'_0, the same count with
all alternative p-values set to 1 (BH is monotone).  Hence, with rho_k(y) = F0(t_k|y)/t_k,
  FDR/q <= E[ min( (m0/K) sum_k P(R'_0 = k-1 | Y) max_{k' >= k} rho_{k'}(Y), 1/q ) ].
R'_0 uses the m0 - 1 other nulls (iid given Y) and thresholds u_r = t_{r+1}."""
import sys

import numpy as np
from scipy import optimize
from scipy.special import gammaln, ndtr, ndtri

XG, WG = np.polynomial.legendre.leggauss(240)
YN = 6.0 * (XG + 1)  # nodes on [0, 12]
WN = 6.0 * WG * 2 * np.exp(-0.5 * YN ** 2) / np.sqrt(2 * np.pi)


def binom_mat(n, p):
    """M[c, c'] = P(Binom(c, p) = c'), c, c' = 0..n."""
    c = np.arange(n + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        lc = gammaln(c[:, None] + 1) - gammaln(c[None, :] + 1) - gammaln(np.maximum(c[:, None] - c[None, :], 0) + 1)
        lp = c[None, :] * np.log(p) + (c[:, None] - c[None, :]) * np.log1p(-p) if 0 < p < 1 else None
    if p <= 0:
        M = np.zeros((n + 1, n + 1)); M[:, 0] = 1; return M
    if p >= 1:
        return np.eye(n + 1)
    M = np.where(c[None, :] <= c[:, None], np.exp(lc + lp), 0.0)
    return M


def rprime0(n, F):
    """pmf of R' (0..K-1) for n iid tests with P(p <= u_r) = F[r-1], r = 1..K-1 (K-1 = len(F))."""
    Km1 = len(F)
    out = np.zeros(Km1 + 1)
    c = np.arange(n + 1)
    lpmf = gammaln(n + 1) - gammaln(c + 1) - gammaln(n - c + 1)
    Fn = F[-1]
    if Fn <= 0:
        D = np.zeros(n + 1); D[0] = 1
    else:
        with np.errstate(divide="ignore"):
            D = np.exp(lpmf + c * np.log(Fn) + (n - c) * np.log1p(-Fn)) if Fn < 1 else (c == n).astype(float)
    for r in range(Km1, 0, -1):
        out[r] = D[r:].sum() if r <= n else 0.0
        D = D.copy(); D[min(r, n + 1):] = 0.0
        if r >= 2:
            ratio = F[r - 2] / F[r - 1] if F[r - 1] > 0 else 0.0
            D = D @ binom_mat(n, min(max(ratio, 0.0), 1.0))
    out[0] = D.sum()
    return out


def bound(K, q, b, m0=None):
    m0 = K - 1 if m0 is None else m0
    t = q * np.arange(1, K + 1) / K
    c = -ndtri(t / 2)
    s = np.sqrt(1 - b * b)
    tot = 0.0
    for y, w in zip(YN, WN):
        F = ndtr((b * y - c) / s) + ndtr((-c - b * y) / s)  # F0(t_k | y), k = 1..K
        rho = F / t
        rmax = np.maximum.accumulate(rho[::-1])[::-1]  # max_{k' >= k} rho_k'
        pm = rprime0(m0 - 1, F[1:])  # thresholds u_r = t_{r+1}
        val = (m0 / K) * float(pm @ rmax)
        tot += w * min(val, 1 / q)
    return tot


def best(K):
    out = (0, None)
    for lq in (-10, -6, -3, -1):
        for b0 in (0.2, 0.5, 0.8):
            r = optimize.minimize(lambda x: -bound(K, float(np.exp(-np.exp(x[0]))) if False else 1 / (1 + np.exp(-x[0])), np.tanh(abs(x[1]))),
                                  [lq, np.arctanh(b0)], method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-8, "maxfev": 250})
            if -r.fun > out[0]:
                out = (-r.fun, (1 / (1 + np.exp(-r.x[0])), np.tanh(abs(r.x[1]))))
    return out


if __name__ == "__main__":
    print("check indep b=0, K=10, q=.1 (expect 0.9):", bound(10, 0.1, 1e-9))
    for K in [int(k) for k in sys.argv[1:]]:
        v, (q, b) = best(K)
        print(f"K={K}: refined bound = {v:.5f} at q={q:.3e}, b={b:.4f}", flush=True)
