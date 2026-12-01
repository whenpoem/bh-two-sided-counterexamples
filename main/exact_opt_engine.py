"""Exact optimisation with the fixed blockfdr engine: K-1 nulls with loading b0 = sqrt(1 - sigma^2/c^2), one singular
alternative T = 2c + nu/c + Y, c = -ndtri(q/2).  x = (log10 q, sigma, nu).  usage: python exact_opt_engine.py out.jsonl K ..."""
import json
import math
import sys
from multiprocessing import Pool

import numpy as np
from scipy import optimize
from scipy.special import ndtri

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), ".."))


def value(K, lq, sigma, nu, n_gl=24, threads=2):
    import blockfdr as B
    q = 10.0 ** lq
    c = -ndtri(q / 2)
    if not (0.05 < sigma < 0.95 * c):
        return 0.0
    b0 = math.sqrt(1 - sigma * sigma / (c * c))
    mu = 2 * c + nu / c
    L = float(min(38.5, max(14.0, c / b0 + 8.0, abs(mu) + c + 8.0)))
    return B.fdr_block([K - 1, 1], [0.0, mu], [b0, 1.0], [True, False], q, n_gl=n_gl, L=L, maxlen=1.0, n_threads=threads) / q


def run(job):
    K, x0 = job
    best = [0.0, None]

    def f(x):
        if not (-290 < x[0] < -2):
            return 0.0
        v = value(K, *x)
        if v > best[0]:
            best[0], best[1] = v, [float(a) for a in x]
        return -v

    simplex = [x0, [x0[0] + 15, x0[1], x0[2]], [x0[0], x0[1] + 0.3, x0[2]], [x0[0], x0[1], x0[2] + 0.6]]
    optimize.minimize(f, x0, method="Nelder-Mead", options={"maxfev": 160, "xatol": 1e-4, "fatol": 1e-9, "initial_simplex": simplex})
    lq, sg, nu = best[1]
    check = value(K, lq, sg, nu, n_gl=48)
    return dict(K=K, ratio=best[0], ratio_ngl48=check, lq=lq, sigma=sg, nu=nu)


if __name__ == "__main__":
    out = sys.argv[1]
    jobs = []
    for K in map(int, sys.argv[2:]):
        for x0 in ([-200.0, 5.2, -6.4], [-280.0, 5.4, -6.4], [-130.0, 5.0, -6.0]):
            jobs.append((K, x0))
    with Pool(8) as p, open(out, "a", encoding="utf-8") as fo:
        for r in p.imap_unordered(run, jobs):
            fo.write(json.dumps(r) + "\n"); fo.flush()
            print(json.dumps(r), flush=True)
