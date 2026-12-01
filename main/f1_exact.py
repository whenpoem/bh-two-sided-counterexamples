"""Exact BH FDR for two-sided Gaussian tests in a singular one-factor family (main session's own engine).

Tests:
  * a coupled nulls:  T = Y  (all identical, |Y|)
  * coupled alternatives: T = mu_j + s_j * Y,  s_j = +-1 (deterministic given Y)
  * n independent nulls
  * independent alternatives with means nu_j (nu = inf -> always band 0)
Y ~ N(0,1). Given Y every coupled test has a fixed band, so FDR is a finite sum of Phi differences.
Band j (0..K-1): c_{j+1} <= |T| < c_j (c_0 = inf); band K: |T| < c_K.
"""
import itertools
from functools import lru_cache

import numpy as np
from scipy import stats
from scipy.special import gammaln


def crit(K, q):
    t = q * np.arange(1, K + 1) / K
    return t, stats.norm.isf(t / 2)


def band(a, c):
    """band index of |T| = a (vectorised)."""
    return (np.abs(np.asarray(a))[..., None] < c).sum(axis=-1)


@lru_cache(maxsize=None)
def comps(n, B):
    """all count vectors of n items in B bands, with log multinomial coefficient."""
    rows = []
    for combo in itertools.combinations_with_replacement(range(B), n):
        rows.append(np.bincount(np.array(combo, dtype=int), minlength=B) if n else np.zeros(B, int))
    C = np.array(rows, dtype=np.int64).reshape(-1, B)
    logc = gammaln(n + 1) - gammaln(C + 1).sum(axis=1)
    return C, logc


def fdp_counts(cn, ca, K):
    """cn, ca: (M, K+1) null / alt counts per band -> FDP (M,)."""
    N = np.cumsum(cn + ca, axis=1)[:, :K]
    ks = np.arange(1, K + 1)
    R = ((N >= ks) * ks).max(axis=1)
    Vc = np.cumsum(cn, axis=1)
    V = np.where(R > 0, Vc[np.arange(len(R)), np.maximum(R - 1, 0)], 0)
    return V / np.maximum(R, 1)


def alt_band_probs(nu, c):
    if np.isinf(nu):
        p = np.zeros(len(c) + 1); p[0] = 1.0
        return p
    G = stats.norm.sf(c - nu) + stats.norm.cdf(-c - nu)
    return np.diff(np.concatenate([[0.0], G, [1.0]]))


def background(K, q, n_ind_null, nus):
    """States of the Y-independent tests: null counts, alt counts, probabilities."""
    t, c = crit(K, q)
    pn = np.diff(np.concatenate([[0.0], t, [1.0]]))
    C, logc = comps(n_ind_null, K + 1)
    with np.errstate(divide="ignore"):
        lp = logc + (C * np.log(pn)).sum(axis=1)
    pr = np.exp(lp)
    cn, ca = C, np.zeros_like(C)
    for nu in nus:
        pa = alt_band_probs(nu, c)
        keep = np.nonzero(pa > 0)[0]
        cn = np.repeat(cn, len(keep), axis=0)
        ca = np.repeat(ca, len(keep), axis=0)
        e = np.zeros((len(keep), K + 1), dtype=np.int64); e[np.arange(len(keep)), keep] = 1
        ca = ca + np.tile(e, (len(pr), 1))
        pr = (pr[:, None] * pa[keep][None, :]).ravel()
    return cn, ca, pr, c


def fdr(K, q, a, mus, signs, n_ind_null, nus=()):
    """exact FDR/q. a = number of coupled nulls (T = Y); coupled alts T = mu + s Y."""
    assert a + len(mus) + n_ind_null + len(nus) == K
    cn0, ca0, pr, c = background(K, q, n_ind_null, nus)
    mus = np.asarray(mus, float); signs = np.asarray(signs, float)
    bps = [-np.inf, np.inf]
    if a:
        bps += list(c) + list(-c)
    for mu, s in zip(mus, signs):
        bps += list(s * (c - mu)) + list(s * (-c - mu))
    bps = np.unique(np.array(bps))
    lo, hi = bps[:-1], bps[1:]
    mid = np.where(np.isfinite(lo) & np.isfinite(hi), 0.5 * (lo + hi), np.where(np.isfinite(hi), hi - 1, lo + 1))
    wts = stats.norm.cdf(hi) - stats.norm.cdf(lo)
    tot = 0.0
    cache = {}
    for y, w in zip(mid, wts):
        if w <= 0:
            continue
        key = []
        add_n = np.zeros(K + 1, np.int64); add_a = np.zeros(K + 1, np.int64)
        if a:
            add_n[band(y, c)] += a
        for mu, s in zip(mus, signs):
            add_a[band(mu + s * y, c)] += 1
        key = (tuple(add_n), tuple(add_a))
        if key not in cache:
            cache[key] = float(pr @ fdp_counts(cn0 + add_n, ca0 + add_a, K))
        tot += w * cache[key]
    return tot / q


if __name__ == "__main__":
    # check: K=4 optimum structure (1 coupled null, 1 alt mu - Y, 2 indep nulls) -> 0.8120 at q=0.01, mu=5.8304
    print(fdr(4, 0.01, 1, [5.8304], [-1], 2))
    print(fdr(4, 0.05, 1, [4.7391], [-1], 2), "expect 0.809787")
    # independence check: all independent with alt nu -> m0/K
    print(fdr(5, 0.1, 0, [], [], 3, nus=(2.0, 3.0)), "expect 0.6")
