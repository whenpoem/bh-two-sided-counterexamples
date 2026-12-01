"""Scan: a identical nulls (T = Y), one coupled alternative T = mu - Y (optionally a second one), n independent nulls.
Optimise mu (1-d, grid + bounded refine) for each (K, a, n, q)."""
import sys
from multiprocessing import Pool

import numpy as np
from scipy import optimize

from f1_exact import fdr


def best_mu(args):
    K, a, n, q = args
    g = np.linspace(0.5, 9, 172)
    v = [fdr(K, q, a, [m], [-1], n) for m in g]
    i = int(np.argmax(v))
    r = optimize.minimize_scalar(lambda m: -fdr(K, q, a, [m], [-1], n), bounds=(g[max(i - 1, 0)], g[min(i + 1, len(g) - 1)]),
                                 method="bounded", options={"xatol": 1e-7})
    return K, a, n, q, -r.fun, r.x


if __name__ == "__main__":
    Ks = [int(k) for k in sys.argv[1:]]
    jobs = [(K, a, K - 1 - a, q) for K in Ks for a in range(1, K) for q in (0.001, 0.01, 0.05, 0.2)]
    with Pool(16) as p:
        res = p.map(best_mu, jobs, chunksize=1)
    for K in Ks:
        rk = sorted([r for r in res if r[0] == K], key=lambda r: -r[4])
        print(f"K={K}: best {rk[0][4]:.6f} at a={rk[0][1]} n={rk[0][2]} q={rk[0][3]} mu={rk[0][5]:.4f}")
        for r in rk[1:5]:
            print(f"      {r[4]:.6f} a={r[1]} n={r[2]} q={r[3]} mu={r[5]:.4f}")
        sys.stdout.flush()
