"""Exact dynamic programme for the window bound B(K, m1, q, b) (fast replacement of bound3.bound).

For fixed y the other n = m0-1 nulls give a counting chain N_K -> N_{K-1} -> ... -> N_1 (binomial thinning).
J'' = max{j >= m1+1 : N_j >= j-m1-1} is found first (phase 1, scanning j downwards from K), then, started from
the distribution of N_{J''}, J' = max{j : N_j >= j-1} is found (phase 2).  The running maximum of rho over
[j, J''] depends only on (j, J''), not on the count, so for every J'' one forward pass over the counts suffices.
Binomial pmfs are generated around the mode with the ratio recursion; probabilities below eps are dropped.
"""
import math
import os

import numpy as np
from numba import njit, prange, set_num_threads, config as _nbconfig
from scipy.special import gammaln, ndtri

XG160, WG160 = np.polynomial.legendre.leggauss(160)


@njit(cache=True)
def _Phi(x):
    return 0.5 * math.erfc(-x * 0.7071067811865476)


@njit(cache=True)
def _thin(p, lo, hi, r, lg, thr, q):
    """q = law of Bin(c, r) mixed over c ~ p on [lo,hi]; returns new support (nlo, nhi) (nlo = -1 if empty)."""
    for k in range(hi + 1):
        q[k] = 0.0
    if r >= 1.0:
        for c in range(lo, hi + 1):
            q[c] = p[c]
    elif r <= 0.0:
        s = 0.0
        for c in range(lo, hi + 1):
            s += p[c]
        q[0] = s
    else:
        lr = math.log(r)
        l1r = math.log1p(-r)
        ratio = r / (1.0 - r)
        thr_row = 0.1 * thr
        for c in range(lo, hi + 1):
            pc = p[c]
            if pc <= 0.0:
                continue
            m = int((c + 1) * r)
            if m > c:
                m = c
            v = math.exp(lg[c] - lg[m] - lg[c - m] + m * lr + (c - m) * l1r)
            k = m
            w = v
            while True:
                q[k] += pc * w
                if k == c:
                    break
                w *= (c - k) / (k + 1.0) * ratio
                k += 1
                if pc * w < thr_row:
                    break
            w = v
            k = m
            while k > 0:
                w *= k / (c - k + 1.0) / ratio
                k -= 1
                if pc * w < thr_row:
                    break
                q[k] += pc * w
    nlo = -1
    nhi = -1
    for k in range(hi + 1):
        if q[k] < thr:
            q[k] = 0.0
        else:
            if nlo < 0:
                nlo = k
            nhi = k
    return nlo, nhi


@njit(cache=True)
def _phase2(bufA, bufB, lo, hi, a, F, rho, lg, thr):
    """sum over J' of P(J'=j) * max rho[j..a], starting from the (sub-)distribution in bufA[lo..hi] at level a."""
    cur = bufA
    nxt = bufB
    M = 0.0
    total = 0.0
    j = a
    while True:
        if rho[j] > M:
            M = rho[j]
        s = 0.0
        for c in range(max(lo, j - 1), hi + 1):
            s += cur[c]
        total += s * M
        if hi > j - 2:
            hi = j - 2
        if hi < lo or j == 1:
            break
        r = 0.0
        if F[j] > 0.0:
            r = F[j - 1] / F[j]
            if r > 1.0:
                r = 1.0
        lo, hi = _thin(cur, lo, hi, r, lg, thr, nxt)
        if lo < 0:
            break
        tmp = cur
        cur = nxt
        nxt = tmp
        j -= 1
    return total


@njit(cache=True)
def _E_core(K, m1, F, rho, lg, thr):
    n = K - m1 - 1
    cur = np.zeros(n + 1)
    nxt = np.zeros(n + 1)
    bufA = np.zeros(n + 1)
    bufB = np.zeros(n + 1)
    cur[n] = 1.0
    rK = F[K]
    if rK > 1.0:
        rK = 1.0
    lo, hi = _thin(cur, n, n, rK, lg, thr, nxt)
    tmp = cur
    cur = nxt
    nxt = tmp
    E = 0.0
    j = K
    while lo >= 0:
        e = max(lo, j - m1 - 1)
        if e <= hi:
            for c in range(e, hi + 1):
                bufA[c] = cur[c]
            E += _phase2(bufA, bufB, e, hi, j, F, rho, lg, thr)
        if hi > j - m1 - 2:
            hi = j - m1 - 2
        if hi < lo or j == m1 + 1:
            break
        r = 0.0
        if F[j] > 0.0:
            r = F[j - 1] / F[j]
            if r > 1.0:
                r = 1.0
        lo, hi = _thin(cur, lo, hi, r, lg, thr, nxt)
        tmp = cur
        cur = nxt
        nxt = tmp
        j -= 1
    return E


@njit(cache=True)
def _Fvec(K, b, s, y, cj, F):
    for j in range(1, K + 1):
        v = _Phi((b * y - cj[j]) / s) + _Phi((-cj[j] - b * y) / s)
        F[j] = v if v < 1.0 else 1.0


@njit(cache=True)
def _E_at(K, m1, b, s, y, cj, tj, lg, thr):
    F = np.zeros(K + 1)
    rho = np.zeros(K + 1)
    _Fvec(K, b, s, y, cj, F)
    for j in range(1, K + 1):
        rho[j] = F[j] / tj[j]
    return _E_core(K, m1, F, rho, lg, thr)


@njit(parallel=True, cache=True)
def _integrate(K, m1, q, b, s, ys, ws, cj, tj, lg, thr):
    out = np.zeros(ys.shape[0])
    m0 = K - m1
    for i in prange(ys.shape[0]):
        if ws[i] < 1e-300:
            continue
        E = _E_at(K, m1, b, s, ys[i], cj, tj, lg, thr)
        val = (m0 / K) * E
        cap = 1.0 / q
        out[i] = ws[i] * (val if val < cap else cap)
    return out


def _setup(K, m1, q):
    n = K - m1 - 1
    j = np.arange(0, K + 1, dtype=float)
    tj = q * j / K
    tj[0] = 1.0
    cj = -ndtri(tj / 2)
    cj[0] = 0.0
    lg = gammaln(np.arange(0, max(n, 0) + 2) + 1.0)
    return cj, tj, lg


def inner_E(K, m1, q, b, y, eps=1e-18):
    """E(y) = E[max_{k in [J',J'']} rho_k(y)] by the exact DP."""
    assert 1 <= m1 <= K - 1
    cj, tj, lg = _setup(K, m1, q)
    return float(_E_at(K, m1, float(b), math.sqrt(1 - b * b), float(abs(y)), cj, tj, lg, eps))


def y_nodes(K, m1, q, b, n_nodes=160, panels=1):
    """Gauss-Legendre nodes/weights (including phi(y) and the factor 2 for the two signs) on [0, Lmax].
    panels=1, n_nodes=160 reproduces bound3.bound.  panels>1 gives a composite rule with n_nodes per panel."""
    t1 = q / K
    c1 = -ndtri(t1 / 2)
    Lmax = c1 / max(b, 0.05) + 8.0
    X, W = np.polynomial.legendre.leggauss(n_nodes)
    ys, ws = [], []
    h = Lmax / panels
    for p in range(panels):
        a0 = p * h
        y = a0 + 0.5 * h * (X + 1)
        w = 0.5 * h * W
        ys.append(y)
        ws.append(w * 2 * np.exp(-0.5 * y ** 2) / np.sqrt(2 * np.pi))
    return np.concatenate(ys), np.concatenate(ws)


def y_nodes_composite(K, m1, q, b, n_gl=12, max_piece=1.0):
    """Composite Gauss-Legendre rule on [0, Ymax], Ymax = c_1/max(b,0.05)+8 (as in bound3).  The interval is split
    at every c_j/b (j=1..K), where F_j changes sharply when b is close to 1, and pieces longer than max_piece are
    subdivided evenly; n_gl nodes per piece."""
    t = q * np.arange(1, K + 1) / K
    c = -ndtri(t / 2)
    Ymax = c[0] / max(b, 0.05) + 8.0
    pts = [0.0, Ymax] + [x for x in (c / max(b, 1e-12)) if 0 < x < Ymax]
    pts = np.unique(np.array(pts))
    edges = [pts[0]]
    for a0, a1 in zip(pts[:-1], pts[1:]):
        k = max(1, int(math.ceil((a1 - a0) / max_piece - 1e-12)))
        edges.extend(list(a0 + (a1 - a0) * np.arange(1, k + 1) / k))
    edges = np.array(edges)
    X, W = np.polynomial.legendre.leggauss(n_gl)
    lo, hi = edges[:-1][:, None], edges[1:][:, None]
    y = (0.5 * (hi - lo) * (X[None, :] + 1) + lo).ravel()
    w = (0.5 * (hi - lo) * W[None, :]).ravel()
    return y, w * 2 * np.exp(-0.5 * y ** 2) / np.sqrt(2 * np.pi)


def window_bound(K, m1, q, b, n_nodes=160, n_threads=8, panels=1, eps=1e-18, rule="single", n_gl=12):
    """B(K, m1, q, b) = int phi(y) min((m0/K) E(|y|), 1/q) dy, via the exact DP.
    rule="single": n_nodes Gauss-Legendre nodes per panel on [0, Lmax] (n_nodes=160, panels=1 reproduces bound3).
    rule="composite": split at c_j/b and into pieces of length <= 1, n_gl nodes per piece (use when b is near 1)."""
    assert 1 <= m1 <= K - 1
    set_num_threads(max(1, min(int(n_threads), 8, _nbconfig.NUMBA_NUM_THREADS)))
    cj, tj, lg = _setup(K, m1, q)
    if rule == "composite":
        ys, ws = y_nodes_composite(K, m1, q, b, n_gl)
    else:
        ys, ws = y_nodes(K, m1, q, b, n_nodes, panels)
    perm = np.random.default_rng(12345).permutation(len(ys))  # spread heavy nodes over threads
    out = _integrate(K, m1, float(q), float(b), math.sqrt(1 - b * b), ys[perm], ws[perm], cj, tj, lg, eps)
    return float(np.sort(out).sum())
