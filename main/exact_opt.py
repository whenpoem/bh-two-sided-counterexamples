"""Exact optimisation (verify_upward, independent of blockfdr) of: K - m1 nulls with loading b0, m1 identical
singular alternatives T = mu + Y.  x = (log10 q, mu, b0).  usage: python exact_opt.py out.jsonl K1,m1 K2,m1 ..."""
import json
import sys
from multiprocessing import Pool

import numpy as np
from scipy import optimize
from scipy.special import ndtri


def run(job):
    import verify_upward as V
    K, m1, x0 = job
    best = [0.0, None]

    def f(x):
        lq, mu, b0 = x
        if not (-150 < lq < -0.2) or not (0.05 < b0 < 0.999) or mu < 0:
            return 0.0
        q = 10.0 ** lq
        c1 = -ndtri(q / K / 2)
        L = max(14.0, c1 / b0 + 6.0, mu + c1 + 6.0)
        v = V.fdr_total(K, m1, q, mu, b0, n_gl=8, L=L) / q
        if v > best[0]:
            best[0], best[1] = v, [float(a) for a in x]
        return -v

    step = np.array([1.0, 0.5, 0.04])
    simplex = np.vstack([x0] + [np.array(x0) + np.eye(3)[i] * step[i] for i in range(3)])
    optimize.minimize(f, x0, method="Nelder-Mead", options={"maxfev": 260, "xatol": 1e-4, "fatol": 1e-9, "initial_simplex": simplex})
    return dict(K=K, m1=m1, ratio=best[0], lq=best[1][0], mu=best[1][1], b0=best[1][2])


if __name__ == "__main__":
    out = sys.argv[1]
    jobs = []
    for a in sys.argv[2:]:
        K, m1 = map(int, a.split(","))
        for x0 in ([-40.0, 26.28, 0.927], [-70.0, 34.5, 0.94], [-110.0, 43.0, 0.95]):
            jobs.append((K, m1, x0))
    with Pool(12) as p, open(out, "a", encoding="utf-8") as fo:
        for r in p.imap_unordered(run, jobs):
            fo.write(json.dumps(r) + "\n"); fo.flush()
            print(json.dumps(r), flush=True)
