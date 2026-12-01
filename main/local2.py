"""Local optimisation of the two-block structure (n0 nulls with loading b0, m1 alternatives with mean mu, loading b1)
at fixed (K, m1), q free, starting from given seeds. usage: python local2.py  (jobs hard-coded below)"""
import json
import sys
from multiprocessing import Pool

import numpy as np
from scipy import optimize

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), ".."))
import blockfdr as B  # noqa: E402


def val(K, m1, q, mu, b0, b1, n_gl=12):
    if not (0 < q < 1) or abs(b0) >= 1 or abs(b1) > 1:
        return 0.0
    return B.fdr_block([K - m1, m1], [0.0, mu], [b0, b1], [True, False], q, n_gl=n_gl) / q


def run(job):
    K, m1, x0 = job
    hist = []

    def neg(x):
        v = val(K, m1, *x)
        hist.append((v, list(map(float, x))))
        return -v

    r = optimize.minimize(neg, np.array(x0, float), method="Nelder-Mead",
                          options={"maxfev": 260, "xatol": 1e-4, "fatol": 1e-7,
                                   "initial_simplex": None})
    q, mu, b0, b1 = r.x
    v24 = val(K, m1, q, mu, b0, b1, n_gl=24)
    out = dict(K=K, m1=m1, ratio12=-r.fun, ratio24=v24, q=q, mu=mu, b0=b0, b1=b1, nfev=r.nfev)
    print(json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    seedC1 = [0.2947, 2.615, 0.136, -0.5]
    seedC2 = [0.1952, 1.502, 0.125, 0.292]
    jobs = [(90, 1, seedC1), (60, 1, seedC1), (120, 1, seedC1), (34, 1, seedC2), (69, 2, seedC2), (120, 2, seedC1)]
    with Pool(6) as p:
        res = p.map(run, jobs, chunksize=1)
    json.dump(res, open("local2_results.json", "w", encoding="utf-8"), indent=1)
