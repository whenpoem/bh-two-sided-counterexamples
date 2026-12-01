"""asymptotic FDR with FDP(y) evaluated on a fine grid (FDP(y) jumps where the BH crossing jumps)."""
import numpy as np
from scipy.special import ndtr, ndtri
LT = np.linspace(np.log(1e-300), 0.0, 6000)

def _F(logt, m, s):
    c = -ndtri(0.5 * np.exp(logt))
    return ndtr((m - c) / s) + ndtr((-c - m) / s)

def fdp_y(y, q, pis, mus, bs, null):
    pis, mus, bs = map(lambda v: np.asarray(v, float), (pis, mus, bs)); null = np.asarray(null, bool)
    s = np.sqrt(1 - bs ** 2)
    m = mus[None, :] + bs[None, :] * y[:, None]
    out = np.zeros(len(y)); tau = np.zeros(len(y))
    for a in range(0, len(y), 200):
        mm = m[a:a+200]
        Fg = _F(LT[None, :, None], mm[:, None, :], s[None, None, :])
        G = Fg @ pis
        ok = G >= np.exp(LT)[None, :] / q
        any_ok = ok.any(axis=1)
        idx = np.where(any_ok, ok.shape[1] - 1 - np.argmax(ok[:, ::-1], axis=1), 0)
        lo = LT[idx]; hi = LT[np.minimum(idx + 1, len(LT) - 1)]
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            good = (_F(mid[:, None], mm, s[None, :]) @ pis) >= np.exp(mid) / q
            lo = np.where(good, mid, lo); hi = np.where(good, hi, mid)
        Ft = _F(lo[:, None], mm, s[None, :])
        out[a:a+200] = np.where(any_ok, (Ft[:, null] @ pis[null]) / np.maximum(Ft @ pis, 1e-300), 0.0)
        tau[a:a+200] = np.where(any_ok, np.exp(lo), 0.0)
    return out, tau

def fdr_inf(q, pis, mus, bs, null, h=0.005, L=8.0):
    y = np.arange(-L, L + h / 2, h)
    f, _ = fdp_y(y, q, pis, mus, bs, null)
    w = np.exp(-0.5 * y ** 2) / np.sqrt(2 * np.pi) * h
    return float(w @ f)

if __name__ == "__main__":
    args = (0.01, [0.96, 0.01, 0.03], [0, 2.4, 4.4], [0.3, -0.3, -0.72], [1, 0, 0])
    for h in (0.04, 0.02, 0.01, 0.005):
        print("h", h, fdr_inf(*args, h=h) / 0.01, flush=True)
    y = np.linspace(-6, 6, 49)
    f, tau = fdp_y(y, *args)
    for yi, fi, ti in zip(y, f, tau):
        print(f"{yi:6.2f} {fi:.5f} {ti:.3e}")
