"""Richer structures at tiny q with the fixed engine, K = 36..43.  Scaled parameters (c = -ndtri(q/2)):
null loading b = sqrt(1 - sigma^2/c^2);  alternative T = 2c + nu/c + b_a Y + sqrt(1-b_a^2) e with b_a = sqrt(1 - sa^2/c^2).
  S1: one null block (sigma0) + 1 alternative (nu, sa)
  S2: two null blocks (n1 nulls sigma1, rest sigma2) + 1 singular alternative (nu)
  S3: one null block (sigma0) + 2 singular alternatives with opposite loadings (nu1 on +Y, nu2 on -Y)
usage: python rich_search.py out.jsonl lq K1 K2 ..."""
import json
import math
import sys
from multiprocessing import Pool

import numpy as np
from scipy import optimize
from scipy.special import ndtri

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), ".."))


def ld(s, c):
    return math.sqrt(1 - s * s / (c * c)) if 0 < s < 0.95 * c else None


def value(kind, K, lq, x, n_gl=12):
    import blockfdr as B
    q = 10.0 ** lq
    c = -ndtri(q / 2)
    L = float(min(38.5, 3 * c + 12))
    if kind == "S1":
        s0, nu, sa = x
        b0, ba = ld(s0, c), ld(abs(sa) + 1e-9, c)
        if b0 is None or ba is None:
            return 0.0
        return B.fdr_block([K - 1, 1], [0, 2 * c + nu / c], [b0, ba], [True, False], q, n_gl=n_gl, L=L, n_threads=1) / q
    if kind == "S2":
        s1, s2, nu, frac = x
        b1, b2 = ld(s1, c), ld(s2, c)
        n1 = int(round(min(max(frac, 0.0), 1.0) * (K - 1)))
        if b1 is None or b2 is None or n1 < 1 or n1 > K - 2:
            return 0.0
        return B.fdr_block([n1, K - 1 - n1, 1], [0, 0, 2 * c + nu / c], [b1, b2, 1.0], [True, True, False], q, n_gl=n_gl, L=L,
                           n_threads=1) / q
    if kind == "S3":
        s0, nu1, nu2 = x
        b0 = ld(s0, c)
        if b0 is None:
            return 0.0
        return B.fdr_block([K - 2, 1, 1], [0, 2 * c + nu1 / c, 2 * c + nu2 / c], [b0, 1.0, -1.0], [True, False, False], q,
                           n_gl=n_gl, L=L, n_threads=1) / q
    raise ValueError


def run(job):
    kind, K, lq, x0 = job
    best = [0.0, None]

    def f(x):
        v = value(kind, K, lq, x)
        if v > best[0]:
            best[0], best[1] = v, [float(a) for a in x]
        return -v

    optimize.minimize(f, x0, method="Nelder-Mead", options={"maxfev": 220, "xatol": 1e-4, "fatol": 1e-10})
    chk = value(kind, K, lq, best[1], n_gl=24) if best[1] else 0.0
    return dict(kind=kind, K=K, lq=lq, ratio=best[0], ratio24=chk, x=best[1])


if __name__ == "__main__":
    out, lq = sys.argv[1], float(sys.argv[2])
    Ks = [int(k) for k in sys.argv[3:]]
    jobs = []
    for K in Ks:
        jobs.append(("S1", K, lq, [5.0, -6.5, 1.0]))
        jobs.append(("S2", K, lq, [4.0, 6.0, -6.5, 0.5]))
        jobs.append(("S2", K, lq, [5.0, 3.0, -6.5, 0.8]))
        jobs.append(("S3", K, lq, [5.0, -6.5, -6.5]))
        jobs.append(("S3", K, lq, [5.0, -6.5, 2.0]))
    with Pool(12) as p, open(out, "a", encoding="utf-8") as fo:
        for r in p.imap_unordered(run, jobs):
            fo.write(json.dumps(r) + "\n"); fo.flush(); print(json.dumps(r), flush=True)
