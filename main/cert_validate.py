"""Validate the double-precision normal CDF (math.erfc, as used inside cert.py through numba) and the critical values
(scipy ndtri) against 50-digit mpmath, over the argument ranges cert.py uses.  Reports max relative errors."""
import math
import sys

import mpmath as mp
import numpy as np
from numba import njit
from scipy.special import ndtri

mp.mp.dps = 50


@njit(cache=True)
def Phi_nb(x):
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


@njit(cache=True)
def phi_nb(x):
    return (1.0 / math.sqrt(2.0 * math.pi)) * math.exp(-0.5 * x * x)


def main():
    rng = np.random.default_rng(1)
    xs = np.concatenate([rng.uniform(-38, 8, 200000), rng.uniform(-8, 8, 100000)])
    worst_Phi = 0.0
    worst_phi = 0.0
    for x in xs:
        x = float(x)
        exact = mp.ncdf(x)
        if exact == 0:
            continue
        v = Phi_nb(x)
        worst_Phi = max(worst_Phi, float(abs((mp.mpf(v) - exact) / exact)))
        e2 = mp.npdf(x)
        v2 = phi_nb(x)
        worst_phi = max(worst_phi, float(abs((mp.mpf(v2) - e2) / e2)))
    print(f"Phi via math.erfc: max relative error over {len(xs)} points in [-38, 8]: {worst_Phi:.3e}", flush=True)
    print(f"phi via math.exp: max relative error: {worst_phi:.3e}", flush=True)
    # critical values used by cert.py: c_k = -ndtri(k q / (2K))
    for K, q in ((100, 0.001), (150, 0.01), (400, 0.05)):
        t = q * np.arange(1, K + 1) / K
        c = -ndtri(t / 2.0)
        worst = 0.0
        for tk, ck in zip(t, c):
            exact = -mp.sqrt(2) * mp.erfinv(2 * (mp.mpf(tk) / 2) - 1)
            worst = max(worst, float(abs(mp.mpf(ck) - exact)))
        print(f"K={K} q={q}: max |c_k(double) - c_k(exact)| = {worst:.3e}", flush=True)


if __name__ == "__main__":
    main()
