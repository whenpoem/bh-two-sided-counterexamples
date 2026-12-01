"""Exact (quadrature) BH FDR for two-sided Gaussian tests under factor-model dependence.

T_i = theta_i + sum_k B_ik Z_k + s_i eps_i,  s_i = sqrt(1 - ||B_i||^2).
Given Z, the T_i are independent; the FDP depends only on the band assignment.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import itertools
from functools import lru_cache
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.special import ndtr, ndtri

BMAX = np.sqrt(0.99)


def crit(K, q):
    """c_k = Phi^{-1}(1 - k q / (2K)), k = 1..K."""
    k = np.arange(1, K + 1)
    return -ndtri(k * q / (2.0 * K))


@lru_cache(maxsize=None)
def fdp_tensor(K, m0):
    """FDP for every band assignment; shape (K+1,)*K. Coordinates 0..m0-1 are nulls.
    Band j (0-based, j<K): c_{j+1} <= |T| < c_j  (c_0 = inf); band K: |T| < c_K."""
    null_mask = np.arange(K) < m0
    grid = np.array(list(itertools.product(range(K + 1), repeat=K)), dtype=np.int16)
    R = np.zeros(len(grid), dtype=np.int16)
    for k in range(1, K + 1):
        Nk = (grid <= k - 1).sum(axis=1)  # number with |T| >= c_k
        R = np.where(Nk >= k, k, R)
    rej = grid <= (R[:, None] - 1)
    V = (rej & null_mask[None, :]).sum(axis=1)
    fdp = V / np.maximum(R, 1)
    return np.ascontiguousarray(fdp.reshape((K + 1,) * K))


@lru_cache(maxsize=None)
def nodes(r, rule):
    """rule = ('gh', n) or ('trap', h, L). Returns z (N, r), w (N,) with sum w ~ 1 (standard normal weights)."""
    if rule[0] == "gh":
        x, w = hermegauss(rule[1])
        w = w / np.sqrt(2 * np.pi)
    elif rule[0] == "trap":
        h, L = rule[1], rule[2]
        n = int(round(L / h))
        x = np.arange(-n, n + 1) * h
        w = h * np.exp(-0.5 * x ** 2) / np.sqrt(2 * np.pi)
    else:
        raise ValueError(rule)
    if r == 1:
        return x[:, None].copy(), w.copy()
    grids = np.meshgrid(*([x] * r), indexing="ij")
    ww = np.ones_like(grids[0])
    for g in range(r):
        ww = ww * w.reshape([-1 if i == g else 1 for i in range(r)])
    z = np.stack([g.ravel() for g in grids], axis=1)
    return z, ww.ravel()


def band_probs(theta, B, q, z):
    """P(T_i in band j | z): shape (N, K, K+1)."""
    K = len(theta)
    c = crit(K, q)
    s = np.sqrt(1.0 - np.sum(B ** 2, axis=1))
    m = theta[None, :] + z @ B.T  # (N, K)
    mm = m[:, :, None]
    G = ndtr((mm - c) / s[None, :, None]) + ndtr((-c - mm) / s[None, :, None])  # P(|T|>=c_k)
    N = z.shape[0]
    Gp = np.concatenate([np.zeros((N, K, 1)), G, np.ones((N, K, 1))], axis=2)
    P = np.diff(Gp, axis=2)
    return np.maximum(P, 0.0)


def fdr_factor(theta, B, q, m0, rule=("gh", 100), chunk=2000):
    theta = np.asarray(theta, float)
    B = np.asarray(B, float)
    if B.ndim == 1:
        B = B[:, None]
    K, r = B.shape
    fdp = fdp_tensor(K, m0)
    T0 = fdp.reshape(K + 1, -1)
    z, w = nodes(r, rule)
    total = 0.0
    for a in range(0, len(w), chunk):
        zz, ww = z[a:a + chunk], w[a:a + chunk]
        P = band_probs(theta, B, q, zz)
        N = len(ww)
        A = P[:, 0, :] @ T0
        for i in range(1, K):
            A = A.reshape(N, K + 1, -1)
            A = np.einsum("nj,njr->nr", P[:, i, :], A)
        total += float(ww @ A[:, 0])
    return total


def cell_probs_factor(theta, B, q, rule=("gh", 100)):
    """Probability of every band-assignment cell, shape (K+1,)*K (use for K <= 4)."""
    theta = np.asarray(theta, float)
    B = np.asarray(B, float)
    if B.ndim == 1:
        B = B[:, None]
    K, r = B.shape
    z, w = nodes(r, rule)
    P = band_probs(theta, B, q, z)
    N = len(w)
    A = P[:, 0, :]
    for i in range(1, K):
        A = (A[:, :, None] * P[:, i, None, :]).reshape(N, -1)
    return (w @ A).reshape((K + 1,) * K)


def sigma_from_B(B):
    B = np.asarray(B, float)
    if B.ndim == 1:
        B = B[:, None]
    S = B @ B.T
    S[np.diag_indices_from(S)] = 1.0
    return S


def mc_fdr(theta, B, q, m0, n=10 ** 6, seed=0, chunk=10 ** 6):
    """Monte Carlo from N(theta, Sigma) directly, using p-values (independent of the |T|-threshold code).
    Returns (mean FDP, standard error)."""
    from scipy.stats import norm
    theta = np.asarray(theta, float)
    B = np.asarray(B, float)
    if B.ndim == 1:
        B = B[:, None]
    K = len(theta)
    L = np.linalg.cholesky(sigma_from_B(B))
    rng = np.random.default_rng(seed)
    thr = q * np.arange(1, K + 1) / K
    s1 = s2 = 0.0
    done = 0
    while done < n:
        mch = min(chunk, n - done)
        T = theta + rng.standard_normal((mch, K)) @ L.T
        p = 2 * norm.sf(np.abs(T))
        ps = np.sort(p, axis=1)
        ok = ps <= thr
        R = np.where(ok, np.arange(1, K + 1), 0).max(axis=1)
        pR = np.where(R > 0, ps[np.arange(mch), np.maximum(R, 1) - 1], -1.0)
        V = ((p <= pR[:, None]) & (np.arange(K) < m0)[None, :]).sum(axis=1)
        f = V / np.maximum(R, 1)
        s1 += f.sum()
        s2 += (f ** 2).sum()
        done += mch
    mean = s1 / n
    var = max(s2 / n - mean ** 2, 0.0)
    return mean, np.sqrt(var / n)


def _mvn_worker(args):
    theta, S, abseps, maxpts, pts = args
    from scipy.stats import multivariate_normal as mvn
    dist = mvn(mean=theta, cov=S, allow_singular=False, maxpts=maxpts, abseps=abseps, releps=abseps)
    return [float(dist.cdf(p)) for p in pts]


def cell_probs_mvn(theta, B, q, abseps=1e-9, nproc=1, maxpts=None):
    """Band-cell probabilities from the full covariance via scipy MVN cdf; the factor structure is not
    used in the integration. CDF is evaluated on the knot grid [-inf, -c_1..-c_K, c_K..c_1, +inf]
    (F = 0 whenever a coordinate is -inf) and differenced along each axis."""
    theta = np.asarray(theta, float)
    K = len(theta)
    S = sigma_from_B(B)
    c = crit(K, q)
    g = np.concatenate([[-np.inf], -c, c[::-1], [np.inf]])  # 2K+2 knots
    if maxpts is None:
        maxpts = 4000000 * K
    idxs = list(itertools.product(range(1, len(g)), repeat=K))  # skip knot 0 (F=0)
    pts = [g[list(ix)] for ix in idxs]
    if nproc > 1:
        from multiprocessing import Pool
        chunks = [pts[i::nproc * 4] for i in range(nproc * 4)]
        with Pool(nproc) as pool:
            res = pool.map(_mvn_worker, [(theta, S, abseps, maxpts, ch) for ch in chunks])
        vals = np.empty(len(pts))
        for i, r_ in enumerate(res):
            vals[i::nproc * 4] = r_
    else:
        vals = np.array(_mvn_worker((theta, S, abseps, maxpts, pts)))
    F = np.zeros((len(g),) * K)
    F[(slice(1, None),) * K] = vals.reshape((len(g) - 1,) * K)
    for ax in range(K):
        F = np.diff(F, axis=ax)  # interval probabilities, shape (2K+1,)*K
    band = np.array([min(j, 2 * K - j) for j in range(2 * K + 1)])
    M = np.zeros((2 * K + 1, K + 1))
    M[np.arange(2 * K + 1), band] = 1.0
    for ax in range(K):
        F = np.moveaxis(np.tensordot(F, M, axes=([ax], [0])), -1, ax)
    return F


def fdr_from_cells(cells, m0):
    K = cells.ndim
    return float(np.sum(cells * fdp_tensor(K, m0)))
