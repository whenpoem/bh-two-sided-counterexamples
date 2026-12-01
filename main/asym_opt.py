"""Optimise the K -> infinity BH FDR over one-factor block structures, with a finite-K proxy:
FDP(y) counted only where the limiting BH threshold tau(y) >= q / Kp (Kp = proxy number of tests; Kp = 0 -> no cut).
usage: python asym_opt.py G0 G1 Kp starts"""
import sys
from multiprocessing import Pool

import numpy as np
from scipy import optimize
from scipy.special import ndtr, ndtri

LT = np.linspace(np.log(1e-30), 0.0, 1500)
H = 0.04
YG = np.arange(-8, 8 + H / 2, H)
WG = np.exp(-0.5 * YG ** 2) / np.sqrt(2 * np.pi) * H


def _F(logt, m, s):
    c = -ndtri(0.5 * np.exp(logt))
    return ndtr((m - c) / s) + ndtr((-c - m) / s)


def fdp_y(q, pis, mus, bs, null):
    s = np.sqrt(1 - bs ** 2)
    m = mus[None, :] + bs[None, :] * YG[:, None]
    Fg = _F(LT[None, :, None], m[:, None, :], s[None, None, :])
    G = Fg @ pis
    ok = G >= np.exp(LT)[None, :] / q
    any_ok = ok.any(axis=1)
    idx = np.where(any_ok, ok.shape[1] - 1 - np.argmax(ok[:, ::-1], axis=1), 0)
    lo = LT[idx]; hi = LT[np.minimum(idx + 1, len(LT) - 1)]
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        good = (_F(mid[:, None], m, s[None, :]) @ pis) >= np.exp(mid) / q
        lo = np.where(good, mid, lo); hi = np.where(good, hi, mid)
    Ft = _F(lo[:, None], m, s[None, :])
    f = np.where(any_ok, (Ft[:, null] @ pis[null]) / np.maximum(Ft @ pis, 1e-300), 0.0)
    return f, np.where(any_ok, np.exp(lo), 0.0)


def unpack(x, G0, G1):
    G = G0 + G1
    z = np.concatenate([[0.0], x[:G - 1]])
    pis = np.exp(z - z.max()); pis /= pis.sum()
    k = G - 1
    bnull = 0.995 * np.tanh(x[k:k + G0]); k += G0
    mus = np.abs(x[k:k + G1]); k += G1
    balt = 0.995 * np.tanh(x[k:k + G1]); k += G1
    q = 0.6 / (1 + np.exp(-x[k]))
    return q, pis, np.concatenate([np.zeros(G0), mus]), np.concatenate([bnull, balt]), np.arange(G) < G0


def objective(x, G0, G1, Kp):
    q, pis, mus, bs, null = unpack(x, G0, G1)
    f, tau = fdp_y(q, pis, mus, bs, null)
    if Kp > 0:
        f = f * (tau >= q / Kp)
    return float(WG @ f) / q


def run(args):
    G0, G1, Kp, seed = args
    rng = np.random.default_rng(seed)
    nprm = (G0 + G1 - 1) + G0 + 2 * G1 + 1
    xs = rng.normal(size=nprm)
    xs[:G0 + G1 - 1] = rng.uniform(-6, 0, G0 + G1 - 1)  # z_1 = 0 is the first null block
    xs[G0 + G1 - 1 + G0:G0 + G1 - 1 + G0 + G1] = rng.uniform(1, 6, G1)
    xs[-1] = rng.uniform(-4, 2)
    r = optimize.minimize(lambda x: -objective(x, G0, G1, Kp), xs, method="Nelder-Mead",
                          options={"maxfev": 3000, "xatol": 1e-6, "fatol": 1e-10})
    q, pis, mus, bs, null = unpack(r.x, G0, G1)
    full = objective(r.x, G0, G1, 0)
    return -r.fun, full, q, pis, mus, bs, r.x


if __name__ == "__main__":
    G0, G1, Kp, starts = map(int, sys.argv[1:5])
    with Pool(int(sys.argv[5]) if len(sys.argv) > 5 else 6) as p:
        res = p.map(run, [(G0, G1, Kp, 1000 * G0 + 100 * G1 + i) for i in range(starts)], chunksize=1)
    res.sort(key=lambda r: -r[0])
    for v, full, q, pis, mus, bs, x in res[:6]:
        print(f"obj={v:.5f} full={full:.5f} q={q:.4f} pis={np.round(pis, 4)} mus={np.round(mus, 3)} bs={np.round(bs, 3)}")
    np.save(f"asym_opt_{G0}{G1}_K{Kp}.npy", np.array(res[0][6]))
