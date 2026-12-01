"""Compare the double-precision band masses of cert.py (band_masses, lower=False) with 40-digit mpmath values of the
same quantities (same double inputs y, b, c'_k), at random (y, j) pairs for the certified instances."""
import math
import sys

import mpmath as mp
import numpy as np
from scipy.special import ndtri

from cert import band_masses

mp.mp.dps = 40


def exact_band(y, b, c, j, K):
    yb = mp.mpf(y); bb = mp.mpf(b); s = mp.sqrt(1 - bb * bb)
    cc = [mp.mpf(float(v)) for v in c]
    if j == 0:
        return mp.ncdf((bb * yb - cc[0]) / s) + mp.ncdf((-cc[0] - bb * yb) / s)
    if j == K:
        return mp.ncdf((cc[K - 1] - bb * yb) / s) - mp.ncdf((-cc[K - 1] - bb * yb) / s)
    cj, cj1 = cc[j - 1], cc[j]
    return (mp.ncdf((bb * yb - cj1) / s) - mp.ncdf((bb * yb - cj) / s)) + (mp.ncdf((-cj1 - bb * yb) / s) - mp.ncdf((-cj - bb * yb) / s))


def main():
    rng = np.random.default_rng(11)
    for K, q, b in ((100, 0.001, 0.435368701424218), (150, 0.01, 0.3240), (400, 0.05, 0.222191), (86, 0.001, 0.4395269891805166),
                    (124, 0.01, 0.328745), (237, 0.05, 0.231594)):
        t = q * np.arange(1, K + 1) / K
        c = -ndtri(t / 2.0)
        s = math.sqrt(1.0 - b * b)
        worst = 0.0
        B = np.zeros(K + 1)
        for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 20000):
            y = float(rng.uniform(-7, 7))
            j = int(rng.integers(0, K + 1))
            band_masses(y, 0.0, b, s, c, K, False, B)
            ex = exact_band(y, b, c, j, K)
            if ex > 1e-300:
                worst = max(worst, float(abs((mp.mpf(B[j]) - ex) / ex)))
        print(f"K={K} q={q} b={b}: max relative error of band masses = {worst:.3e}", flush=True)


if __name__ == "__main__":
    main()
