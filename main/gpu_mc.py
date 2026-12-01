"""Direct GPU Monte Carlo of two-sided BH (no recursion): K-1 nulls T = b0 Y + s0 e_i, one alternative T = mu + Y.
Stratified sampling over Y (strata with exact Gaussian probabilities, Neyman-type allocation from a pilot run);
within a stratum Y is drawn from the truncated normal by inverse CDF.  BH is applied by comparing sorted |T| with
critical values c_k = Phi^{-1}(1 - k q / (2K)) (computed in float64).  Reports FDR/q and its standard error.
usage: python gpu_mc.py K q mu b0 total_samples"""
import math
import sys
import time

import numpy as np
import torch
from scipy.special import ndtr, ndtri


def run_stratum(K, q, mu, b0, lo, hi, n, gen, crit, batch=None):
    if batch is None:
        batch = max(50_000, int(1e8 // K))
    """returns sum of FDP and sum of FDP^2 over n draws with Y ~ N(0,1) conditioned on [lo, hi)."""
    dev = crit.device
    s0 = math.sqrt(1 - b0 * b0)
    plo, phi = ndtr(lo), ndtr(hi)
    tot = 0.0; tot2 = 0.0; done = 0
    ks = torch.arange(1, K + 1, device=dev, dtype=torch.float32)
    while done < n:
        m = min(batch, n - done)
        u = plo + (phi - plo) * torch.rand(m, device=dev, dtype=torch.float64, generator=gen)
        y = torch.special.ndtri(u).to(torch.float32)
        e = torch.randn(m, K - 1, device=dev, dtype=torch.float32, generator=gen)
        Tn = (b0 * y[:, None] + s0 * e).abs()
        Ta = (mu + y).abs()[:, None]
        T = torch.cat([Tn, Ta], dim=1)
        isnull = torch.zeros(K, dtype=torch.bool, device=dev); isnull[:K - 1] = True
        Ts, idx = torch.sort(T, dim=1, descending=True)
        ok = Ts >= crit[None, :]
        R = torch.where(ok, ks[None, :], torch.zeros_like(ks)[None, :]).amax(dim=1)  # max k with |T|_(k) >= c_k
        nullsorted = isnull[idx]
        rank = ks[None, :]
        rej = rank <= R[:, None]
        V = (rej & nullsorted).sum(dim=1).to(torch.float32)
        fdp = torch.where(R > 0, V / R.clamp(min=1), torch.zeros_like(R))
        fdp = fdp.to(torch.float64)
        tot += float(fdp.sum()); tot2 += float((fdp * fdp).sum())
        done += m
    return tot, tot2


def main():
    K, q, mu, b0, N = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(float(sys.argv[5]))
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev); gen.manual_seed(20261127)
    t = q * np.arange(1, K + 1) / K
    crit = torch.tensor(-ndtri(t / 2), device=dev, dtype=torch.float32)
    edges = np.array([-np.inf, -6, -5, -4.5, -4, -3.5, -3, -2.5, -2, -1.5, -1, 0, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, np.inf])
    P = ndtr(edges[1:]) - ndtr(edges[:-1])
    # pilot
    pilot = 200_000
    sd = []
    for a, b in zip(edges[:-1], edges[1:]):
        s1, s2 = run_stratum(K, q, mu, b0, a, b, pilot, gen, crit)
        m = s1 / pilot; v = max(s2 / pilot - m * m, 1e-30)
        sd.append(math.sqrt(v))
    sd = np.array(sd)
    alloc = P * sd; alloc = alloc / alloc.sum()
    n_h = np.maximum((alloc * N).astype(np.int64), 100_000)
    t0 = time.time()
    est = 0.0; var = 0.0
    for (a, b), p, n in zip(zip(edges[:-1], edges[1:]), P, n_h):
        s1, s2 = run_stratum(K, q, mu, b0, a, b, int(n), gen, crit)
        m = s1 / n; v = max(s2 / n - m * m, 0.0)
        est += p * m; var += p * p * v / n
    print(f"K={K} q={q} mu={mu} b0={b0}: FDR/q = {est / q:.6f} +- {math.sqrt(var) / q:.6f} (1 se), samples={int(n_h.sum()):.3e}, "
          f"time={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
