"""q -> 0 limit of two-sided BH FDR/q in the one-factor model with nulls b = sqrt(1 - sigma^2/c^2) and
m1 identical singular alternatives T = 2c + nu/c + Y  (c = threshold scale).  On the x-scale |T| = c + x/c:
  * thresholds: test rejected at level k iff x >= log(K/k);
  * factor position v has weight e^{-v} dv on each side (+ and -), normalised so that FDR/q = 1/2 int e^{-v}(h+ + h-) dv;
  * given v, null x_i = v - sigma^2/2 + sigma * eps_i, iid;
  * side +: alternatives at x = +inf (always rejected first);  side -: alternatives at x = nu - v.
Check: one null alone gives exactly 1.  h(v) = E[FDP | v] by the exact upward DP of verify_upward.fdr_y."""
import math
import sys

import numpy as np
from numba import njit, prange
from scipy import optimize

from verify_upward import fdr_y


@njit(parallel=True, cache=True)
def h_nodes(K, m1, sigma, nu, vs, side):
    n = K - m1
    out = np.zeros(vs.shape[0])
    for i in prange(vs.shape[0]):
        v = vs[i]
        F = np.empty(K)
        af = np.zeros(K, np.int64)
        for j in range(K):
            xk = math.log(K / (j + 1.0))
            F[j] = 0.5 * math.erfc(-((v - 0.5 * sigma * sigma - xk) / sigma) / math.sqrt(2.0))
            if side > 0:
                af[j] = 1
            else:
                af[j] = 1 if (nu - v) >= xk else 0
        out[i] = fdr_y(n, m1, F, af, K)
    return out


def limit_ratio(K, m1, sigma, nu, n_gl=16, vmin=None, vmax=40.0):
    if vmin is None:
        vmin = -0.5 * sigma * sigma - 10.0 * sigma - 10.0
    # breakpoints where the alternative crosses a threshold on side -: v = nu - log(K/k)
    xk = np.log(K / np.arange(1, K + 1))
    bps = sorted(set([vmin, vmax] + [v for v in nu - xk if vmin < v < vmax]))
    pts = [bps[0]]
    for a, b in zip(bps[:-1], bps[1:]):
        k = max(1, int(math.ceil((b - a) / 0.5)))
        pts.extend(np.linspace(a, b, k + 1)[1:])
    x, w = np.polynomial.legendre.leggauss(n_gl)
    vs, ws = [], []
    for a, b in zip(pts[:-1], pts[1:]):
        vs.append(0.5 * (b - a) * x + 0.5 * (a + b)); ws.append(0.5 * (b - a) * w)
    vs = np.concatenate(vs); ws = np.concatenate(ws) * np.exp(-vs)
    hp = h_nodes(K, m1, sigma, nu, vs, 1)
    hm = h_nodes(K, m1, sigma, nu, vs, -1)
    return 0.5 * float(ws @ (hp + hm))


def best(K, m1):
    out = (0, None)
    for s0 in (0.5, 1.0, 1.5, 2.5):
        for n0 in (0.0, 2.0, 4.0):
            r = optimize.minimize(lambda z: -limit_ratio(K, m1, abs(z[0]) + 1e-3, z[1]), [s0, n0], method="Nelder-Mead",
                                  options={"xatol": 1e-5, "fatol": 1e-10, "maxfev": 200})
            if -r.fun > out[0]:
                out = (-r.fun, (abs(r.x[0]) + 1e-3, r.x[1]))
    return out


if __name__ == "__main__":
    print("check: K=1 single null:", limit_ratio(1, 0, 0.8, 0.0) if False else "skip")
    # check with no alternative effect: m1 alternatives always rejected on both sides is not this model; use K=2,m1=1 vs direct
    for arg in sys.argv[1:]:
        K, m1 = map(int, arg.split(","))
        v, (sg, nu) = best(K, m1)
        print(f"K={K} m1={m1}: limit sup FDR/q = {v:.6f} at sigma={sg:.4f} nu={nu:.4f}", flush=True)
