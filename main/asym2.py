"""Vectorised K -> infinity limit of BH FDR in one-factor block models, plus optimisation.

Block g: proportion pi_g, mean mu_g (0 for nulls), loading b_g in (-1, 1).
Given Y = y, the p-value CDF is G(t|y) = sum_g pi_g F_g(t|y); BH threshold tau(y) = largest t with G(t|y) >= t/q;
FDP(y) = sum_{null g} pi_g F_g(tau|y) / G(tau|y).  FDR_inf = E_y[FDP(y)].
"""
import sys

import numpy as np
from scipy import optimize
from scipy.special import ndtr, ndtri

LT = np.linspace(np.log(1e-16), 0.0, 1500)  # log t grid


def _F(logt, m, s):
    """P(|m + s Z| >= c(t)), c(t) = Phi^{-1}(1 - t/2); broadcasting arrays."""
    c = -ndtri(0.5 * np.exp(logt))
    return ndtr((m - c) / s) + ndtr((-c - m) / s)


def fdr_inf(q, pis, mus, bs, null, n=96):
    pis, mus, bs = map(lambda v: np.asarray(v, float), (pis, mus, bs))
    null = np.asarray(null, bool)
    s = np.sqrt(1 - bs ** 2)
    x, w = np.polynomial.hermite_e.hermegauss(n)
    w = w / np.sqrt(2 * np.pi)
    m = mus[None, :] + bs[None, :] * x[:, None]  # (n, G)
    Fg = _F(LT[None, :, None], m[:, None, :], s[None, None, :])  # (n, T, G)
    G = Fg @ pis
    ok = G >= np.exp(LT)[None, :] / q
    any_ok = ok.any(axis=1)
    idx = np.where(any_ok, ok.shape[1] - 1 - np.argmax(ok[:, ::-1], axis=1), 0)
    lo = LT[idx]; hi = LT[np.minimum(idx + 1, len(LT) - 1)]
    for _ in range(50):  # bisection for the crossing in [lo, hi]
        mid = 0.5 * (lo + hi)
        Gm = _F(mid[:, None], m, s[None, :]) @ pis
        good = Gm >= np.exp(mid) / q
        lo = np.where(good, mid, lo); hi = np.where(good, hi, mid)
    Ft = _F(lo[:, None], m, s[None, :])
    fdp = (Ft[:, null] @ pis[null]) / (Ft @ pis)
    fdp = np.where(any_ok, fdp, 0.0)
    return float(w @ fdp)


def unpack(x, G0, G1):
    """parameters: logits for proportions (G0+G1), null loadings (G0), alt means and loadings (G1), log q."""
    G = G0 + G1
    z = np.concatenate([[0.0], x[:G - 1]])
    pis = np.exp(z - z.max()); pis /= pis.sum()
    k = G - 1
    bnull = np.tanh(x[k:k + G0]); k += G0
    mus = np.abs(x[k:k + G1]); k += G1
    balt = np.tanh(x[k:k + G1]); k += G1
    q = 1 / (1 + np.exp(-x[k]))
    return q, pis, np.concatenate([np.zeros(G0), mus]), np.concatenate([bnull, balt]), np.arange(G) < G0


def search(G0, G1, starts=40, seed=0, x0=None):
    rng = np.random.default_rng(seed)
    nprm = (G0 + G1 - 1) + G0 + 2 * G1 + 1

    def neg(x):
        q, pis, mus, bs, null = unpack(x, G0, G1)
        if np.any(np.abs(bs) > 0.995):
            return 0.0
        return -fdr_inf(q, pis, mus, bs, null) / q

    best = (0, None)
    for i in range(starts):
        if x0 is not None and i == 0:
            xs = np.asarray(x0, float)
        else:
            xs = rng.normal(size=nprm)
            xs[:G0 + G1 - 1] += 3.0  # nulls dominate
            xs[G0 + G1 - 1 + G0:G0 + G1 - 1 + G0 + G1] = rng.uniform(1, 5, G1)
            xs[-1] = np.log(rng.uniform(0.005, 0.3) / (1 - 0.3))
        r = optimize.minimize(neg, xs, method="Nelder-Mead", options={"maxfev": 4000, "xatol": 1e-7, "fatol": 1e-12})
        if -r.fun > best[0]:
            best = (-r.fun, r.x)
            q, pis, mus, bs, null = unpack(r.x, G0, G1)
            print(f"  start {i}: FDR/q={-r.fun:.6f} q={q:.4f} pis={np.round(pis, 4)} mus={np.round(mus, 3)} bs={np.round(bs, 3)}",
                  flush=True)
    return best


if __name__ == "__main__":
    pis, mus, bs = [0.96, 0.01, 0.03], [0, 2.4, 4.4], [0.3, -0.3, -0.72]
    null = [True, False, False]
    for n in (64, 96, 160):
        print("Dobriban check n=%d:" % n, fdr_inf(0.01, pis, mus, bs, null, n=n) / 0.01)
    G0, G1 = int(sys.argv[1]), int(sys.argv[2])
    print("search G0=%d G1=%d" % (G0, G1))
    search(G0, G1, starts=int(sys.argv[3]) if len(sys.argv) > 3 else 30, seed=G0 * 10 + G1)
