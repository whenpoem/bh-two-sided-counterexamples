"""Optimise f2_exact (K-1 exchangeable nulls with loading b, one alternative mu + c Y) over (b, c, mu) per q."""
import sys
from multiprocessing import Pool

import numpy as np
from scipy import optimize

from f2_exact import fdr


def run(args):
    K, q, seed = args
    rng = np.random.default_rng(seed)

    def neg(x):
        b = 0.99999 * np.tanh(x[0]); c = np.tanh(x[1]) if abs(x[1]) < 30 else np.sign(x[1])
        return -fdr(K, q, K - 1, b, abs(x[2]), -abs(c), ngl=24)

    x0 = np.array([rng.uniform(0, 3), rng.uniform(0.5, 4), rng.uniform(1, 7)])
    r = optimize.minimize(neg, x0, method="Nelder-Mead", options={"maxfev": 600, "xatol": 1e-5, "fatol": 1e-9})
    b = 0.99999 * np.tanh(r.x[0]); c = -abs(np.tanh(r.x[1]))
    return K, q, -r.fun, b, c, abs(r.x[2])


if __name__ == "__main__":
    Ks = [int(k) for k in sys.argv[1:]]
    jobs = [(K, q, 100 * K + i) for K in Ks for q in (0.01, 0.05, 0.2) for i in range(8)]
    with Pool(8) as p:
        res = p.map(run, jobs, chunksize=1)
    for K in Ks:
        for q in (0.01, 0.05, 0.2):
            rk = sorted([r for r in res if r[0] == K and r[1] == q], key=lambda r: -r[2])
            r = rk[0]
            print(f"K={K} q={q}: best FDR/q={r[2]:.6f} b={r[3]:.6f} c={r[4]:.6f} mu={r[5]:.4f}", flush=True)
