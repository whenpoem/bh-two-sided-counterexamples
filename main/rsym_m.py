"""Sign-symmetric relaxation with m1 alternatives, all driven by the same unit-variance W (the null factor).
Constraint per alternative j: min(b+_j, b-_j) <= beta(|W|).  For a subset S of alternatives forced in the
'+' reflection (the rest forced in '-'):
  R_sym = E[ max_S 1/2 ( max_{b: b_S <= beta} G_b(|W|) + max_{b: b_{S^c} <= beta} G_b(|W|) ) ],
G_b(w) = E[FDP | W = w, alt bands b]; nulls X_i = r_i W + sqrt(1-r_i^2) e_i.
usage: python rsym_m.py K m1"""
import itertools
import sys

import numpy as np
from scipy import optimize
from scipy.special import ndtr, ndtri


def fdp_table(K, m0):
    grid = np.array(list(itertools.product(range(K + 1), repeat=K)), dtype=np.int8)
    R = np.zeros(len(grid), dtype=np.int8)
    for k in range(1, K + 1):
        R = np.where((grid <= k - 1).sum(axis=1) >= k, k, R)
    rej = grid <= (R[:, None] - 1)
    V = rej[:, :m0].sum(axis=1)
    return (V / np.maximum(R, 1)).astype(np.float64).reshape((K + 1,) * K)


def rsym(K, m1, q, r, F, nw=1500, L=9.0):
    m0 = K - m1
    t = q * np.arange(1, K + 1) / K
    c = -ndtri(t / 2)
    w = np.linspace(0, L, nw); dw = w[1] - w[0]
    pw = 2 * np.exp(-0.5 * w ** 2) / np.sqrt(2 * np.pi) * dw; pw[0] *= 0.5; pw[-1] *= 0.5
    beta = (w[:, None] < c[None, :]).sum(axis=1)
    A = None
    for i in range(m0):
        ri = min(abs(r[i]), 1.0); s = np.sqrt(max(1 - ri * ri, 0.0))
        m = ri * w
        if s < 1e-12:
            bi = (np.abs(m)[:, None] < c[None, :]).sum(axis=1)
            P = np.zeros((nw, K + 1)); P[np.arange(nw), bi] = 1
        else:
            G = ndtr((m[:, None] - c[None, :]) / s) + ndtr((-c[None, :] - m[:, None]) / s)
            P = np.diff(np.concatenate([np.zeros((nw, 1)), G, np.ones((nw, 1))], axis=1), axis=1)
        A = np.einsum("nj,j...->n...", P, F) if i == 0 else np.einsum("nj,nj...->n...", P, A)
    Gb = A.reshape(nw, -1)  # alt band vectors flattened, (K+1)^m1
    bands = np.array(list(itertools.product(range(K + 1), repeat=m1)))  # (B, m1)
    tot = np.zeros(nw)
    best = np.full(nw, -1.0)
    for S in itertools.product((0, 1), repeat=m1):
        S = np.array(S, bool)
        okp = (bands[None, :, :] <= beta[:, None, None]) | ~S[None, None, :]
        okm = (bands[None, :, :] <= beta[:, None, None]) | S[None, None, :]
        vp = np.where(okp.all(axis=2), Gb, -1).max(axis=1)
        vm = np.where(okm.all(axis=2), Gb, -1).max(axis=1)
        best = np.maximum(best, 0.5 * (vp + vm))
    return float(pw @ best) / q


if __name__ == "__main__":
    K, m1 = int(sys.argv[1]), int(sys.argv[2])
    m0 = K - m1
    F = fdp_table(K, m0)
    rng = np.random.default_rng(2)
    for q in (0.01, 0.05, 0.2):
        ident = rsym(K, m1, q, [1.0] * m0, F)
        indep1 = rsym(K, m1, q, [1.0] + [0.0] * (m0 - 1), F)
        best = (0, None)
        for s in range(24):
            x0 = rng.uniform(-2, 3, m0)
            res = optimize.minimize(lambda x: -rsym(K, m1, q, np.tanh(np.abs(x)) * 1.0000001, F, nw=800), x0,
                                    method="Nelder-Mead", options={"maxfev": 300})
            if -res.fun > best[0]:
                best = (-res.fun, np.minimum(np.tanh(np.abs(res.x)) * 1.0000001, 1))
        print(f"K={K} m1={m1} q={q}: identical {ident:.5f}  one-coupled {indep1:.5f}  max {best[0]:.5f} at r={np.round(best[1], 3)}",
              flush=True)
