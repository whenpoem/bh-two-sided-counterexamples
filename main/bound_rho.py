"""Upper bound for one-factor models with ONE exchangeable null block (loading b), ANY alternatives:
  FDR/q = (m0/K) sum_k E[rho_k(Y) P(R' = k-1 | Y)] <= E[ min( (m0/K) max_k rho_k(Y), 1/q ) ],
  rho_k(y) = P(p <= t_k | Y = y) / t_k,  t_k = k q / K.
(Also FDR | Y <= 1.)  B_K = sup_{b, q} of the right side, with m0 = K - 1.  If B_K < 1, no counterexample
in this class with K tests."""
import sys

import numpy as np
from scipy import optimize
from scipy.special import ndtr, ndtri

Y = np.linspace(0, 12, 6001)
WY = 2 * np.exp(-0.5 * Y ** 2) / np.sqrt(2 * np.pi) * (Y[1] - Y[0])
WY[0] *= 0.5


def bound(K, q, b, m0=None):
    m0 = K - 1 if m0 is None else m0
    t = q * np.arange(1, K + 1) / K
    c = -ndtri(t / 2)
    s = np.sqrt(1 - b * b)
    m = b * Y[:, None]
    F = ndtr((m - c[None, :]) / s) + ndtr((-c[None, :] - m) / s)
    rho = (F / t[None, :]).max(axis=1)
    return float(WY @ np.minimum(m0 / K * rho, 1 / q))


def best(K, m0=None):
    out = (0, None)
    for q0 in (0.001, 0.01, 0.05, 0.2, 0.5):
        for b0 in (0.2, 0.5, 0.8, 0.95):
            r = optimize.minimize(lambda x: -bound(K, 1 / (1 + np.exp(-x[0])), np.tanh(abs(x[1])), m0),
                                  [np.log(q0 / (1 - q0)), np.arctanh(b0)], method="Nelder-Mead",
                                  options={"xatol": 1e-6, "fatol": 1e-9, "maxfev": 400})
            if -r.fun > out[0]:
                out = (-r.fun, (1 / (1 + np.exp(-r.x[0])), np.tanh(abs(r.x[1]))))
    return out


if __name__ == "__main__":
    for K in [int(k) for k in sys.argv[1:]]:
        v, (q, b) = best(K)
        print(f"K={K}: B_K = {v:.5f} at q={q:.5f}, b={b:.4f}", flush=True)
