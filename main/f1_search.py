"""Search the singular one-factor family (f1_exact) for K = 4..8."""
import itertools
import json
import sys
from multiprocessing import Pool

import numpy as np
from scipy import optimize

from f1_exact import fdr


def structures(K):
    out = []
    for a in (1, 2, 3):
        for nc in range(1, 5):
            for ia in range(0, 3):
                n = K - a - nc - ia
                if n < 0:
                    continue
                for sg in itertools.product((-1, 1), repeat=nc - 1):
                    signs = (-1,) + sg
                    if list(signs[1:]) != sorted(signs[1:]):
                        continue  # coupled alts are exchangeable given equal signs; keep sorted
                    out.append((K, a, signs, n, ia))
    return out


def optimise(args):
    K, a, signs, n, ia, q = args
    nc = len(signs)
    rng = np.random.default_rng(hash((K, a, signs, n, ia, q)) % 2 ** 32)

    def neg(x):
        mus = x[:nc]
        nus = tuple(np.abs(x[nc:]))
        return -fdr(K, q, a, mus, signs, n, nus)

    best = (-1, None)
    for _ in range(25):
        x0 = np.concatenate([rng.uniform(-1, 8, nc), rng.uniform(0, 8, ia)])
        r = optimize.minimize(neg, x0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-10, "maxfev": 3000})
        if -r.fun > best[0]:
            best = (-r.fun, r.x)
    return dict(K=K, a=a, signs=signs, n=n, ia=ia, q=q, ratio=best[0], x=list(map(float, best[1])))


if __name__ == "__main__":
    Ks = [int(k) for k in sys.argv[1:]] or [4, 5, 6, 7]
    jobs = [s + (q,) for K in Ks for s in structures(K) for q in (0.01, 0.05, 0.2)]
    print(len(jobs), "jobs", flush=True)
    with Pool(20) as p:
        res = p.map(optimise, jobs, chunksize=1)
    res.sort(key=lambda d: -d["ratio"])
    json.dump(res, open("f1_search_%s.json" % "_".join(map(str, Ks)), "w", encoding="utf-8"), indent=1)
    for K in Ks:
        rk = [d for d in res if d["K"] == K]
        print(f"K={K}: best {rk[0]['ratio']:.5f}")
        for d in rk[:6]:
            print("   ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items() if k != "x"},
                  np.round(d["x"], 3))
