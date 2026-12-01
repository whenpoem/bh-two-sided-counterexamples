"""Grid scan of the refined one-factor bound (bound2.bound) over (q, b) for several K, then local refine."""
import sys
from multiprocessing import Pool

import numpy as np
from scipy import optimize

import bound2


def scan(K):
    qs = np.logspace(-7, np.log10(0.6), 22)
    bs = np.concatenate([np.linspace(0.05, 0.95, 19), [0.97, 0.985, 0.995]])
    V = np.array([[bound2.bound(K, q, b) for b in bs] for q in qs])
    i, j = np.unravel_index(np.argmax(V), V.shape)
    x0 = [np.log10(qs[i]), np.arctanh(bs[j])]
    r = optimize.minimize(lambda x: -bound2.bound(K, 10 ** min(x[0], -0.22), np.tanh(abs(x[1]))), x0, method="Nelder-Mead",
                          options={"xatol": 1e-4, "fatol": 1e-8, "maxfev": 120})
    return K, -r.fun, 10 ** min(r.x[0], -0.22), np.tanh(abs(r.x[1])), V.max()


if __name__ == "__main__":
    Ks = [int(k) for k in sys.argv[1:]]
    with Pool(min(len(Ks), 8)) as p:
        for K, v, q, b, vg in p.imap(scan, Ks):
            print(f"K={K}: max refined bound {v:.5f} (grid {vg:.5f}) at q={q:.3e}, b={b:.4f}", flush=True)
