"""Fixed-q optimisation with the fixed engine: K - m1 nulls (loading b0) + m1 alternatives (mean mu, loading b1).
x = (mu, b0, b1).  usage: python fixedq_opt.py out.jsonl   (jobs listed below)"""
import json
import sys
from multiprocessing import Pool

import numpy as np
from scipy import optimize
from scipy.special import ndtri

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), ".."))


def run(job):
    import blockfdr as B
    K, m1, q, x0 = job
    best = [0.0, None]

    def f(x):
        mu, b0, b1 = x
        if not (0 <= b0 < 0.999) or abs(b1) > 1 or mu < 0:
            return 0.0
        v = B.fdr_block([K - m1, m1], [0.0, mu], [b0, b1], [True, False], q, n_gl=12, L=12.0, n_threads=2) / q
        if v > best[0]:
            best[0], best[1] = v, [float(a) for a in x]
        return -v

    simplex = [x0, [x0[0] + 0.5, x0[1], x0[2]], [x0[0], x0[1] + 0.08, x0[2]], [x0[0], x0[1], x0[2] - 0.05]]
    optimize.minimize(f, x0, method="Nelder-Mead", options={"maxfev": 150, "xatol": 1e-4, "fatol": 1e-9, "initial_simplex": simplex})
    return dict(K=K, m1=m1, q=q, ratio=best[0], mu=best[1][0], b0=best[1][1], b1=best[1][2])


if __name__ == "__main__":
    jobs = []
    for q in (1e-3, 1e-2, 5e-2):
        c1 = -ndtri(q / 200 / 2)
        for K in (100, 200, 400):
            for m1 in (1, 2, 4):
                cK = -ndtri(q / 2)
                jobs.append((K, m1, q, [float(c1 + cK), 0.5, 1.0]))
    with Pool(8) as p, open(sys.argv[1], "a", encoding="utf-8") as fo:
        for r in p.imap_unordered(run, jobs):
            fo.write(json.dumps(r) + "\n"); fo.flush()
            print(json.dumps(r), flush=True)
