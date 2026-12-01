"""Maximise the window bound (bound3.bound) over (q, b) for given (K, m1) pairs. usage: python bound3_scan.py K,m1 ..."""
import sys
from multiprocessing import Pool

import numpy as np
from scipy import optimize

import bound3


def scan(arg):
    K, m1 = arg
    lqs = np.array([-40, -24, -14, -8, -5, -3, -2, -1.2, -0.5])
    bs = np.array([0.1, 0.3, 0.5, 0.65, 0.8, 0.9, 0.95, 0.98, 0.995, 0.9995])
    V = np.array([[bound3.bound(K, m1, 10.0 ** lq, b) for b in bs] for lq in lqs])
    i, j = np.unravel_index(np.argmax(V), V.shape)
    f = lambda x: -bound3.bound(K, m1, 10 ** min(x[0], -0.25), min(abs(np.tanh(x[1])), 0.99995))
    r = optimize.minimize(f, [lqs[i], np.arctanh(bs[j])], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-8, "maxfev": 120})
    return K, m1, max(-r.fun, V.max()), 10 ** min(r.x[0], -0.25), min(abs(np.tanh(r.x[1])), 0.99995), V.max(), lqs[i], bs[j]


if __name__ == "__main__":
    args = [tuple(map(int, a.split(","))) for a in sys.argv[1:]]
    with Pool(min(len(args), 10)) as p:
        for K, m1, v, q, b, vg, lq, bg in p.imap_unordered(scan, args):
            print(f"K={K} m1={m1}: max window bound {v:.5f} at q={q:.2e} b={b:.4f}  (grid best {vg:.5f} at 1e{lq} b={bg})", flush=True)
