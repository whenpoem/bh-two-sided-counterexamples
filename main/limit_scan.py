"""Sup over (sigma, nu) of the q -> 0 limit model, K = 30..44, m1 = 1 (and 2 for a few)."""
import json
import sys
from multiprocessing import Pool

from scipy import optimize


def run(job):
    import limit_model as M
    K, m1 = job
    best = (0, None)
    for x0 in ([5.28, -6.6], [4.5, -5.0], [6.0, -8.0]):
        r = optimize.minimize(lambda z: -M.limit_ratio(K, m1, abs(z[0]) + 1e-3, z[1], n_gl=12), x0, method="Nelder-Mead",
                              options={"xatol": 1e-4, "fatol": 1e-10, "maxfev": 90})
        if -r.fun > best[0]:
            best = (-r.fun, [abs(r.x[0]) + 1e-3, r.x[1]])
    return dict(K=K, m1=m1, limit_sup=best[0], sigma=best[1][0], nu=best[1][1])


if __name__ == "__main__":
    jobs = [(K, 1) for K in (30, 34, 38, 40, 41, 42, 43, 44)] + [(K, 2) for K in (44, 60)]
    with Pool(10) as p, open("limit_scan.jsonl", "a", encoding="utf-8") as fo:
        for r in p.imap_unordered(run, jobs):
            fo.write(json.dumps(r) + "\n"); fo.flush(); print(json.dumps(r), flush=True)
