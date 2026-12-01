"""Smallest K (one-factor, exchangeable nulls with loading b0, m1 identical singular alternatives T = mu + Y) for which
max over (mu, b0) of FDR/q exceeds 1, for a list of q.  Bisection in K with warm-started Nelder-Mead.
usage: python kmin_curve.py out.jsonl m1 lq1 lq2 ..."""
import json
import math
import sys
from multiprocessing import Pool

import numpy as np
from scipy import optimize
from scipy.special import ndtri

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), ".."))


def maxratio(K, m1, q, x0, threads):
    import blockfdr as B
    c1 = -ndtri(q / K / 2)
    L = float(min(38.5, max(12.0, 3 * c1 + 6)))

    def f(x):
        mu, b0 = x
        if not (0 <= b0 < 0.9999) or mu < 0:
            return 0.0
        return -B.fdr_block([K - m1, m1], [0.0, mu], [b0, 1.0], [True, False], q, n_gl=12, L=L, n_threads=threads) / q

    best = (0.0, x0)
    for start in (x0, [x0[0] * 1.03, x0[1] * 0.95], [x0[0] * 0.97, min(x0[1] * 1.05, 0.995)]):
        r = optimize.minimize(f, start, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-11, "maxfev": 160})
        if -r.fun > best[0]:
            best = (-r.fun, list(map(float, r.x)))
    return best


def seed(q):
    c = -ndtri(q / 2)
    b0 = 0.44 if q > 1e-4 else min(0.99, math.sqrt(max(1 - (4.8 / c) ** 2, 0.05)))
    return [2 * c - 1.0, b0]


def run(job):
    m1, lq, threads = job
    q = 10.0 ** lq
    x0 = seed(q)
    lo, hi = None, None
    K = 40
    hist = []
    # grow until exceeds
    while K <= 1200:
        v, x0 = maxratio(K, m1, q, x0, threads)
        hist.append((K, v))
        if v > 1:
            hi = K
            break
        lo = K
        K = int(math.ceil(K * 1.4))
    if hi is None:
        return dict(m1=m1, lq=lq, kmin=None, hist=hist)
    lo = lo if lo is not None else m1 + 2
    xs = x0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        v, xm = maxratio(mid, m1, q, xs, threads)
        hist.append((mid, v))
        if v > 1:
            hi, xs = mid, xm
        else:
            lo = mid
    vhi, xhi = maxratio(hi, m1, q, xs, threads)
    return dict(m1=m1, lq=lq, kmin=hi, ratio_at_kmin=vhi, x=xhi, hist=hist)


if __name__ == "__main__":
    out = sys.argv[1]
    m1 = int(sys.argv[2])
    lqs = [float(a) for a in sys.argv[3:]]
    jobs = [(m1, lq, 4) for lq in lqs]
    with Pool(min(5, len(jobs))) as p, open(out, "a", encoding="utf-8") as fo:
        for r in p.imap_unordered(run, jobs):
            fo.write(json.dumps(r) + "\n"); fo.flush()
            print(f"m1={r['m1']} q=1e{r['lq']}: K_min = {r['kmin']}  ratio there {r.get('ratio_at_kmin')}  x={r.get('x')}", flush=True)
