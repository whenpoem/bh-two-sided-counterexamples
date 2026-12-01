"""Large-K local optimisation of: one null block (b0) + one alternative block (m1 tests, mean mu, loading b1).
Parameters x = (log10 q, mu, b0, b1).  Runs a list of (K, m1, seed) jobs in parallel, one thread each.
usage: python bigk.py jobs.json out.jsonl"""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy import optimize

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), ".."))


def run(job):
    import blockfdr as B
    K, m1, x0, maxfev = job["K"], job["m1"], np.array(job["x0"], float), job.get("maxfev", 220)
    t0 = time.time()
    best = [0.0, None]

    def f(x):
        lq, mu, b0, b1 = x
        q = 10.0 ** lq
        if not (-12 < lq < -0.1) or not (0 <= b0 < 0.9995) or abs(b1) > 1 or mu < 0:
            return 0.0
        L = 8.5 if q > 1e-12 else 12.0
        v = B.fdr_block([K - m1, m1], [0.0, mu], [b0, b1], [True, False], q, n_gl=12, L=L, n_threads=1) / q
        if v > best[0]:
            best[0], best[1] = v, list(map(float, x))
        return -v

    step = np.array([0.3, 0.4, 0.06, 0.08])
    simplex = np.vstack([x0] + [x0 + np.eye(4)[i] * step[i] for i in range(4)])
    optimize.minimize(f, x0, method="Nelder-Mead", options={"maxfev": maxfev, "xatol": 1e-4, "fatol": 1e-8, "initial_simplex": simplex})
    out = dict(K=K, m1=m1, ratio=best[0], lq=best[1][0], mu=best[1][1], b0=best[1][2], b1=best[1][3], secs=round(time.time() - t0))
    return out


if __name__ == "__main__":
    jobs = json.load(open(sys.argv[1], encoding="utf-8"))
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 12) as p, open(sys.argv[2], "a", encoding="utf-8") as fo:
        for r in p.imap_unordered(run, jobs):
            fo.write(json.dumps(r) + "\n"); fo.flush()
            print(json.dumps(r), flush=True)
