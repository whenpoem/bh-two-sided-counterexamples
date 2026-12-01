"""Sign-symmetric relaxation bound for ONE alternative.

Alternative T = mu + W', W' ~ N(0,1) jointly Gaussian with the nulls (noise absorbed into W').
Under the global sign flip, (Q, W') -> (Q, -W'), and max(|mu + w|, |mu - w|) >= |w|.  Hence
  FDR <= R_sym = E_W[ 1/2 max_b G_b(|W|) + 1/2 max_{b <= beta(|W|)} G_b(|W|) ],
  G_b(w) = E[ FDP(null bands, alt band b) | W = w ],  beta(w) = band of |w|.
Here the nulls follow a one-factor model whose factor IS W: X_i = r_i W + sqrt(1-r_i^2) e_i.
Exact for identical nulls (r = 1): K=4 gives 27/32."""
import itertools
import sys

import numpy as np
from scipy import optimize
from scipy.special import ndtr, ndtri



def fdp_table(K, m0):
    grid = np.array(list(itertools.product(range(K + 1), repeat=K)), dtype=np.int16)
    R = np.zeros(len(grid), dtype=np.int16)
    for k in range(1, K + 1):
        R = np.where((grid <= k - 1).sum(axis=1) >= k, k, R)
    rej = grid <= (R[:, None] - 1)
    V = (rej[:, :m0]).sum(axis=1)
    return (V / np.maximum(R, 1)).reshape((K + 1,) * K)  # last axis = alternative


def rsym(K, q, r, nw=4000, L=9.0, F=None):
    m0 = K - 1
    if F is None:
        F = fdp_table(K, m0)
    t = q * np.arange(1, K + 1) / K
    c = -ndtri(t / 2)
    w = np.linspace(0, L, nw); dw = w[1] - w[0]
    pw = 2 * np.exp(-0.5 * w ** 2) / np.sqrt(2 * np.pi) * dw; pw[0] *= 0.5; pw[-1] *= 0.5
    beta = (w[:, None] < c[None, :]).sum(axis=1)  # band of |w|
    # band probabilities of null i given W = w
    A = F
    for i in range(m0):
        ri = r[i]; s = np.sqrt(max(1 - ri * ri, 0.0))
        m = ri * w
        if s == 0:
            bi = (np.abs(m)[:, None] < c[None, :]).sum(axis=1)
            P = np.zeros((nw, K + 1)); P[np.arange(nw), bi] = 1
        else:
            G = ndtr((m[:, None] - c[None, :]) / s) + ndtr((-c[None, :] - m[:, None]) / s)
            P = np.diff(np.concatenate([np.zeros((nw, 1)), G, np.ones((nw, 1))], axis=1), axis=1)
        if i == 0:
            A = np.einsum("nj,j...->n...", P, A)
        else:
            A = np.einsum("nj,nj...->n...", P, A)
    Gb = A  # (nw, K+1): G_b(w)
    free = Gb.max(axis=1)
    mask = np.arange(K + 1)[None, :] <= beta[:, None]
    con = np.where(mask, Gb, -1).max(axis=1)
    return float(pw @ (0.5 * free + 0.5 * con)) / q


if __name__ == "__main__":
    K = 4
    F = fdp_table(K, K - 1)
    for q in (0.01, 0.05, 0.2, 0.5):
        print("q", q, "identical:", rsym(K, q, [1, 1, 1], F=F), " 27/32 =", 27 / 32, " r=(1,0,0):", rsym(K, q, [1, 0, 0], F=F))
        best = (0, None)
        rng = np.random.default_rng(1)
        for s in range(40):
            x0 = rng.uniform(-2, 3, 3)
            res = optimize.minimize(lambda x: -rsym(K, q, np.tanh(np.abs(x)) * 1.0000001, nw=1500, F=F), x0, method="Nelder-Mead",
                                    options={"maxfev": 400})
            if -res.fun > best[0]:
                best = (-res.fun, np.minimum(np.tanh(np.abs(res.x)) * 1.0000001, 1))
        print("    max over one-factor r:", best[0], "at r =", np.round(best[1], 4))
