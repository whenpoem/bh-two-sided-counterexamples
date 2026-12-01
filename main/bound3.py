"""Window bound for one-factor models: one exchangeable null block (m0 nulls, loading b), m1 alternatives arbitrary
but conditionally independent of the nulls given Y.  Given Y, BH monotonicity gives
  R'_0 <= R' <= m1 + R''_0,
R'_0 = max{r: N(t_{r+1}) >= r},  R''_0 = max{r: N(t_{r+m1+1}) >= r}  (N counts the other m0-1 nulls).
Hence FDR/q <= E_Y[ min( (m0/K) E[ max_{R'_0+1 <= k <= R''_0+m1+1} rho_k(Y) | Y ], 1/q ) ].
Inner expectation by exact enumeration of the other nulls' band counts (small K) or Monte Carlo (mode='mc')."""
import itertools
import sys
from functools import lru_cache

import numpy as np
from scipy import optimize
from scipy.special import gammaln, ndtr, ndtri

XG, WG = np.polynomial.legendre.leggauss(160)


@lru_cache(maxsize=None)
def count_states(n, K, m1):
    """all band-count vectors of n items in K+1 bands, with R'_0, R''_0 and log multinomial coeff."""
    rows = [np.bincount(np.array(c, int), minlength=K + 1) for c in itertools.combinations_with_replacement(range(K + 1), n)] if n else [np.zeros(K + 1, int)]
    C = np.array(rows, dtype=np.int64)
    N = np.cumsum(C, axis=1)  # N[:, j] = number with band <= j = number with p <= t_{j+1}
    r = np.arange(0, K)  # candidate r
    # R'_0 = max r in 0..K-1 with N(t_{r+1}) >= r  (r=0 always)
    ok1 = N[:, :K] >= r[None, :]  # column r uses N(t_{r+1}) = N[:, r]
    R1 = (ok1 * r[None, :]).max(axis=1)
    # R''_0 = max r with N(t_{r+m1+1}) >= r, r <= K-1-m1
    rr = np.arange(0, K - m1)
    ok2 = N[:, rr + m1] >= rr[None, :]
    R2 = (ok2 * rr[None, :]).max(axis=1)
    logc = gammaln(n + 1) - gammaln(C + 1).sum(axis=1)
    return C, R1, R2, logc


def bound(K, m1, q, b, L=None):
    m0 = K - m1
    t = q * np.arange(1, K + 1) / K
    c = -ndtri(t / 2)
    s = np.sqrt(1 - b * b)
    C, R1, R2, logc = count_states(m0 - 1, K, m1)
    # window max table: for each state, the window [R1+1, R2+m1+1] (1-based k)
    lo = R1; hi = np.minimum(R2 + m1, K - 1)  # 0-based indices into rho
    # y range: the null rejection region is around |y| ~ c/b; integrate [0, Lmax]
    Lmax = (c[0] / max(b, 0.05) + 8.0) if L is None else L
    yn = 0.5 * Lmax * (XG + 1); wn = 0.5 * Lmax * WG * 2 * np.exp(-0.5 * yn ** 2) / np.sqrt(2 * np.pi)
    tot = 0.0
    for y, w in zip(yn, wn):
        if w < 1e-300:
            continue
        F = ndtr((b * y - c) / s) + ndtr((-c - b * y) / s)
        rho = F / t
        P = np.diff(np.concatenate([[0.0], F, [1.0]]))
        with np.errstate(divide="ignore"):
            lp = np.where(P > 0, np.log(np.where(P > 0, P, 1)), -1e300)
        pr = np.exp(logc + C @ lp)
        # window max via prefix structure: compute max over [lo, hi] for each state
        # (K small) -> direct
        M = np.array([rho[a:h + 1].max() for a, h in zip(lo, hi)]) if len(lo) < 50000 else None
        val = (m0 / K) * float(pr @ M)
        tot += w * min(val, 1.0 / q)
    return tot


def best(K, m1):
    out = (0, None)
    for lq in (-60, -25, -10, -4, -1.5):
        for b0 in (0.3, 0.7, 0.95):
            f = lambda x: -bound(K, m1, 10 ** min(x[0], -0.22), min(np.tanh(abs(x[1])), 0.9995))
            r = optimize.minimize(f, [lq, np.arctanh(b0)], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-8, "maxfev": 150})
            if -r.fun > out[0]:
                out = (-r.fun, (10 ** min(r.x[0], -0.22), min(np.tanh(abs(r.x[1])), 0.9995)))
    return out


if __name__ == "__main__":
    print("indep check K=6 m1=2 q=.1 b~0 (expect 4/6):", bound(6, 2, 0.1, 1e-6))
    for arg in sys.argv[1:]:
        K, m1 = map(int, arg.split(","))
        v, (q, b) = best(K, m1)
        print(f"K={K} m1={m1}: window bound max {v:.5f} at q={q:.3e} b={b:.4f}", flush=True)
