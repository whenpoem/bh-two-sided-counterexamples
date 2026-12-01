"""K -> infinity limit of BH FDR in one-factor block models (law of large numbers given Y)."""
import numpy as np
from scipy import stats, optimize


def fdp_given_y(y, q, pis, mus, bs, null):
    """BH threshold tau solves G(tau) = tau/q (largest root); returns FDP."""
    pis, mus, bs = map(np.asarray, (pis, mus, bs))
    s = np.sqrt(1 - bs ** 2)
    m = mus + bs * y

    def F(t):  # per-block P(p <= t | y)
        c = stats.norm.isf(t / 2)
        if np.any(s == 0):
            raise ValueError
        return stats.norm.sf((c - m) / s) + stats.norm.cdf((-c - m) / s)

    tg = np.logspace(-14, 0, 4000)
    G = np.array([pis @ F(t) for t in tg])
    ok = G >= tg / q
    if not ok.any():
        return 0.0
    i = np.nonzero(ok)[0].max()
    if i + 1 < len(tg):
        tau = optimize.brentq(lambda t: pis @ F(t) - t / q, tg[i], tg[i + 1])
    else:
        tau = 1.0
    Ft = F(tau)
    return float((pis * Ft)[null].sum() / (pis @ Ft))


def fdr_asym(q, pis, mus, bs, null, n=241, L=7.0):
    x, w = np.polynomial.hermite_e.hermegauss(n)
    w = w / np.sqrt(2 * np.pi)
    return sum(wi * fdp_given_y(xi, q, pis, mus, bs, null) for xi, wi in zip(x, w))


if __name__ == "__main__":
    pis, mus, bs = [0.96, 0.01, 0.03], [0, 2.4, 4.4], [0.3, -0.3, -0.72]
    null = np.array([True, False, False])
    v = fdr_asym(0.01, pis, mus, bs, null, n=121)
    print("Dobriban 3-block, q=0.01: FDR_inf =", v, " FDR/q =", v / 0.01)
