"""Exact BH FDR for two-sided Gaussian tests with a one-factor structure, organised in blocks.

T_i = mu_i + b_i Y + sqrt(1 - b_i^2) eps_i,  |b_i| <= 1 (|b_i| = 1: T_i is a function of Y).
Tests in a block share (mu, b, is_null).  Given Y the tests are independent, and

  FDR | Y = sum_{null blocks g} n_g sum_{k=1}^K (1/k) F_g(t_k | Y) P(R'_g = k-1 | Y),

where R'_g is the step-up count of the other K-1 tests with thresholds u_r = t_{r+1}.  P(R'_g = .) is
computed by a downward threshold DP over per-block counts (see _rprime_pmf).  The Y-integral uses
Gauss-Legendre rules on pieces delimited by the breakpoints where deterministic (or nearly
deterministic) blocks change band.

API
  fdr_block(K_sizes, mus, bs, is_null, q, n_gl=24, L=8.5, refine=False) -> FDR (not divided by q)
  fdr_given_y(K_sizes, mus, bs, is_null, q, y)                          -> FDR | Y = y
  mc_block(K_sizes, mus, bs, is_null, q, n=2e6, seed=0, chunk=...)     -> (mean, standard error)
"""
import math

import numpy as np
import numba
from numba import njit, prange
from scipy.special import ndtri

_SQ2 = math.sqrt(2.0)
_SQ2PI = math.sqrt(2.0 * math.pi)
_LF = np.zeros(1)


def _get_lf(K):
    """log(n!) for n = 0..max(K, 2000)+1, built lazily (no overflow for any K)."""
    global _LF
    need = max(int(K), 2000) + 2
    if len(_LF) < need:
        _LF = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, need + 1)))])
    return _LF


_BT = _get_lf(2000)   # kept under the old name: now the log-factorial table


@njit(cache=True)
def _Phi(x):
    return 0.5 * math.erfc(-x / _SQ2)


@njit(cache=True)
def _binom_pmf_vec(mg, p, lf, out):
    """out[c] = Binom(c; mg, p), c = 0..mg, evaluated in log space."""
    if p <= 0.0:
        for c in range(mg + 1):
            out[c] = 1.0 if c == 0 else 0.0
    elif p >= 1.0:
        for c in range(mg + 1):
            out[c] = 1.0 if c == mg else 0.0
    else:
        lp = math.log(p)
        l1 = math.log1p(-p)
        for c in range(mg + 1):
            out[c] = math.exp(lf[mg] - lf[c] - lf[mg - c] + c * lp + (mg - c) * l1)


@njit(cache=True)
def _rprime_pmf(m, Fk, K, lf, out):
    """Distribution of R' for the K-1 tests with block sizes m (length G).

    Fk[g, j] = F_g(t_{j+1}) (j = 0..K-1).  Writes P(R' = r), r = 0..K-1, into out.
    Binomial pmfs are evaluated in log space.  Truncation is relative only: in each step, states below
    1e-40 times the largest current state are dropped, and each source count scatters into targets outward
    from the mode of its binomial until the contribution falls below the same threshold."""
    G = m.shape[0]
    n = K - 1
    stride = np.empty(G, np.int64)
    size = 1
    for g in range(G - 1, -1, -1):
        stride[g] = size
        size *= m[g] + 1
    mx = 0
    for g in range(G):
        mx = max(mx, m[g])
    tot = np.zeros(size, np.int64)
    D = np.ones(size)
    pv = np.empty(mx + 1)
    tmp = np.empty(mx + 1)
    for g in range(G):
        p = Fk[g, n] if n >= 1 else 0.0
        _binom_pmf_vec(m[g], p, lf, pv)
        sg = stride[g]
        for idx in range(size):
            c = (idx // sg) % (m[g] + 1)
            tot[idx] += c
            D[idx] *= pv[c]
    for i in range(K):
        out[i] = 0.0
    for r in range(n, 0, -1):
        s = 0.0
        for idx in range(size):
            if tot[idx] >= r:
                s += D[idx]
                D[idx] = 0.0
        out[r] = s
        dmax = 0.0
        for idx in range(size):
            if D[idx] > dmax:
                dmax = D[idx]
        thr = 1e-40 * dmax
        if r >= 2:
            for g in range(G):
                mg = m[g]
                if mg == 0:
                    continue
                den = Fk[g, r]
                rho = 0.0
                if den > 0.0:
                    rho = Fk[g, r - 1] / den
                    if rho > 1.0:
                        rho = 1.0
                if rho == 1.0:
                    continue
                lr = 0.0
                l1 = 0.0
                if rho > 0.0:
                    lr = math.log(rho)
                    l1 = math.log1p(-rho)
                sg = stride[g]
                nout = size // (sg * (mg + 1))
                for a in range(nout):
                    for bb in range(sg):
                        idx = a * sg * (mg + 1) + bb
                        jmax = r - 1 - tot[idx]
                        if jmax < 0:
                            continue
                        if jmax > mg:
                            jmax = mg
                        jlo = -1
                        jhi = -1
                        for c in range(jmax + 1):
                            if D[idx + c * sg] > thr:
                                if jlo < 0:
                                    jlo = c
                                jhi = c
                        if jhi < 0:
                            for c in range(jmax + 1):
                                D[idx + c * sg] = 0.0
                            continue
                        for cp in range(jhi + 1):
                            tmp[cp] = 0.0
                        for c in range(jlo, jhi + 1):
                            d = D[idx + c * sg]
                            if d <= thr:
                                continue
                            if rho <= 0.0:
                                tmp[0] += d
                                continue
                            mode = int((c + 1) * rho)
                            if mode > c:
                                mode = c
                            base = lf[c]
                            for cp in range(mode, c + 1):
                                v = d * math.exp(base - lf[cp] - lf[c - cp] + cp * lr + (c - cp) * l1)
                                tmp[cp] += v
                                if v < thr:
                                    break
                            for cp in range(mode - 1, -1, -1):
                                v = d * math.exp(base - lf[cp] - lf[c - cp] + cp * lr + (c - cp) * l1)
                                tmp[cp] += v
                                if v < thr:
                                    break
                        for c in range(jhi + 1):
                            D[idx + c * sg] = tmp[c]
                        for c in range(jhi + 1, jmax + 1):
                            D[idx + c * sg] = 0.0
    out[0] = D[0]


@njit(cache=True)
def _fk_all(mus, bs, cc, y, Fk):
    G = mus.shape[0]
    K = cc.shape[0]
    for g in range(G):
        mm = mus[g] + bs[g] * y
        s2 = 1.0 - bs[g] * bs[g]
        if abs(bs[g]) > 1.0 - 1e-12 or s2 <= 0.0:
            for k in range(K):
                Fk[g, k] = 1.0 if abs(mm) >= cc[k] else 0.0
        else:
            s = math.sqrt(s2)
            for k in range(K):
                Fk[g, k] = _Phi((mm - cc[k]) / s) + _Phi((-cc[k] - mm) / s)


@njit(cache=True)
def _fdr_y(sizes, mus, bs, isnull, cc, y, lf, Fk, pmf):
    G = sizes.shape[0]
    K = cc.shape[0]
    _fk_all(mus, bs, cc, y, Fk)
    m = sizes.copy()
    tot = 0.0
    for g in range(G):
        if not isnull[g] or sizes[g] == 0:
            continue
        m[g] -= 1
        _rprime_pmf(m, Fk, K, lf, pmf)
        m[g] += 1
        a = 0.0
        for k in range(1, K + 1):
            a += Fk[g, k - 1] * pmf[k - 1] / k
        tot += sizes[g] * a
    return tot


@njit(cache=True, parallel=True)
def _fdr_nodes(sizes, mus, bs, isnull, cc, ys, lf):
    G = sizes.shape[0]
    K = cc.shape[0]
    out = np.empty(ys.shape[0])
    for i in prange(ys.shape[0]):
        Fk = np.empty((G, K))
        pmf = np.empty(K)
        out[i] = _fdr_y(sizes, mus, bs, isnull, cc, ys[i], lf, Fk, pmf)
    return out


def _set_threads(n):
    numba.set_num_threads(max(1, min(int(n), numba.config.NUMBA_NUM_THREADS)))


def _prep(K_sizes, mus, bs, is_null, q):
    sizes = np.asarray(K_sizes, np.int64)
    mus = np.asarray(mus, float)
    bs = np.asarray(bs, float)
    isnull = np.asarray(is_null, np.bool_)
    K = int(sizes.sum())
    t = q * np.arange(1, K + 1) / K
    cc = -ndtri(t / 2.0)   # not ndtri(1 - t/2): that loses all precision for tiny q
    return sizes, mus, bs, isnull, K, cc


def fdr_given_y(K_sizes, mus, bs, is_null, q, y, n_threads=8):
    """FDR conditional on Y = y."""
    _set_threads(n_threads)
    sizes, mus, bs, isnull, K, cc = _prep(K_sizes, mus, bs, is_null, q)
    return float(_fdr_nodes(sizes, mus, bs, isnull, cc, np.array([float(y)]), _get_lf(K))[0])


def rprime_pmf(K_sizes, mus, bs, q, y, g):
    """P(R'_g = r | Y = y), r = 0..K-1, for the block g reduced by one test (for checks)."""
    sizes, mus, bs, isnull, K, cc = _prep(K_sizes, mus, bs, [True] * len(K_sizes), q)
    Fk = np.empty((len(sizes), K))
    _fk_all(mus, bs, cc, float(y), Fk)
    m = sizes.copy()
    m[g] -= 1
    out = np.empty(K)
    _rprime_pmf(m, Fk, K, _get_lf(K), out)
    return out


def _breakpoints(sizes, mus, bs, cc, L, maxlen):
    pts = []
    for g in range(len(sizes)):
        b = bs[g]
        if b == 0.0:
            continue
        s = math.sqrt(max(0.0, 1.0 - b * b))
        if abs(b) > 1.0 - 1e-12 or s < 0.3:
            pts.extend(((cc - mus[g]) / b).tolist())
            pts.extend(((-cc - mus[g]) / b).tolist())
    pts = np.array([p for p in pts if -L < p < L] + [-L, L])
    pts = np.unique(pts)
    # keep pieces short so that a fixed-order rule resolves the Gaussian weight
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        k = max(1, int(math.ceil((b - a) / maxlen)))
        out.extend(np.linspace(a, b, k + 1)[1:].tolist())
    return np.array(out)


def _integrate(sizes, mus, bs, isnull, cc, brk, n_gl):
    x, w = np.polynomial.legendre.leggauss(n_gl)
    a, b = brk[:-1], brk[1:]
    ys = (0.5 * (b - a))[:, None] * x[None, :] + (0.5 * (a + b))[:, None]
    ws = (0.5 * (b - a))[:, None] * w[None, :] * np.exp(-0.5 * ys ** 2) / _SQ2PI
    ys, ws = ys.ravel(), ws.ravel()
    vals = _fdr_nodes(sizes, mus, bs, isnull, cc, ys, _get_lf(len(cc)))
    return float(ws @ vals)


def fdr_block(K_sizes, mus, bs, is_null, q, n_gl=24, L=8.5, refine=False, maxlen=2.0, n_threads=8):
    """Exact FDR (not divided by q).  With refine=True returns (fdr, fdr with 2*n_gl nodes, |difference|)."""
    _set_threads(n_threads)
    sizes, mus, bs, isnull, K, cc = _prep(K_sizes, mus, bs, is_null, q)
    brk = _breakpoints(sizes, mus, bs, cc, L, maxlen)
    v = _integrate(sizes, mus, bs, isnull, cc, brk, n_gl)
    if not refine:
        return v
    v2 = _integrate(sizes, mus, bs, isnull, cc, brk, 2 * n_gl)
    return v, v2, abs(v - v2)


def mc_block(K_sizes, mus, bs, is_null, q, n=2_000_000, seed=0, chunk=50_000):
    """Direct Monte Carlo of the BH procedure; returns (mean FDP, standard error)."""
    from scipy.special import ndtr
    sizes = np.asarray(K_sizes, int)
    K = int(sizes.sum())
    mu = np.repeat(np.asarray(mus, float), sizes)
    b = np.repeat(np.asarray(bs, float), sizes)
    nul = np.repeat(np.asarray(is_null, bool), sizes)
    sd = np.sqrt(np.maximum(0.0, 1.0 - b ** 2))
    thr = q * np.arange(1, K + 1) / K
    ks = np.arange(1, K + 1)
    rng = np.random.default_rng(seed)
    s1 = s2 = 0.0
    done = 0
    n = int(n)
    while done < n:
        mch = min(chunk, n - done)
        Y = rng.standard_normal((mch, 1))
        T = mu + b * Y + sd * rng.standard_normal((mch, K))
        p = 2.0 * ndtr(-np.abs(T))
        ps = np.sort(p, axis=1)
        R = np.where(ps <= thr, ks, 0).max(axis=1)
        pR = np.where(R > 0, ps[np.arange(mch), np.maximum(R, 1) - 1], -1.0)
        V = ((p <= pR[:, None]) & nul[None, :]).sum(axis=1)
        f = V / np.maximum(R, 1)
        s1 += f.sum()
        s2 += (f ** 2).sum()
        done += mch
    mean = s1 / n
    return mean, math.sqrt(max(s2 / n - mean ** 2, 0.0) / n)
