"""Rigorous lower bound for the FDR of two-sided BH (Arb version of cert.py).

Model: Y ~ N(0,1); K-m1 nulls T_i = b Y + s e_i (s = sqrt(1-b^2)); m1 identical alternatives T = mu + Y.
Given Y = y, FDR|Y = n0 * sum_k (1/k) F_k P(R'=k-1) is a polynomial with NONNEGATIVE coefficients in the null band
masses B_0..B_K (see cert.py), evaluated by cert.fdr_given_bands (only + and * of nonnegative doubles).  The alternative
pattern enters through the COUNT a[r] = m1 * 1{|mu+y| >= c'_{r+1}} (alternatives with p <= t_{r+1}); the DP tests
"cc + a[r] >= r", which is the correct condition for a count (cc = nulls among the other K-1 with p <= t_{r+1}).

Every transcendental evaluation is done in Arb (python-flint) with q, mu, b given as exact decimal/rational strings:
  * critical values: the program evaluates the BH procedure with the DOUBLE critical values c'_k = -ndtri(k q_f/K/2).
    The exact c_k = -Phi^{-1}(k q/(2K)) is bracketed in Arb: c_k in (c'_k - D_k, c'_k + D_k) certainly.  Decisions with c and
    c' differ only if some |T_i| lies between c_k and c'_k; |T_i| has density <= 2 phi(0) < 0.8, and there are K
    hypotheses and K thresholds, so  FDR_true >= FDR(c') - K^2 * 0.8 * max_k D_k  (FDP <= 1).
  * cells: breakpoints y = +-c'_k - mu (doubles), shrunk by eps = 1e-10 on both sides (gaps dropped), split into
    ceil(len/delta) cells with DOUBLE endpoints e_i; a cell is the exact real interval [e_i, e_{i+1}].  |y| > Ymax dropped.
  * alternative pattern a[.] is certified in Arb on the whole cell (range of |mu+y|); an uncertain cell is dropped.
  * cell mass Phi(e_{i+1}) - Phi(e_i) in Arb, rounded DOWN to a double.
  * band masses B_j(mid) in Arb; lower bound B_j(mid) - h * D_j with D_j >= sup |B_j'| over the y-range of a chunk of
    consecutive cells (Arb, via max |z|phi(z) / max phi(z) with the case analysis of cert.py; every uncertain comparison
    falls back to the GLOBAL maximum phi(1), resp. phi(0)); then max(0, lower endpoint), rounded DOWN to a double.
    Arb -> double rounding is done by truncating the exact lower endpoint's 53-bit mantissa (down_double).
  Since B_j lower bounds are valid on the cell and the polynomial is monotone, conditional FDR >= DP(B_lo, a) on the cell.

Rounding depth of the double DP.  All quantities in fdr_given_bands are nonnegative doubles combined only by +, * and (at
the very end) division by the positive integers k.  Each operation has relative error <= u = 2^-53 (round to nearest), and
relative errors of nonnegative operands never cancel, so by induction computed <= exact(1+u)^L, computed >= exact(1-u)^L,
where L is the longest chain of roundings feeding one output.  Per level r: pw[e] chain (m), product ec*Cb*pw (2),
accumulation over c (m+1), i.e. <= 2m+3 per level; K-1 levels; plus F prefix chain (K), final sums over c and k (m+1+K),
Cb (one rounding of math.comb), one multiplication by the mass and the final fsum (<= 3 roundings):
  L <= K(2m+3) + 2K + m + 10 ~ 800 K  (K=400: 3.2e5, so L u = 3.6e-11 < 1e-9).
Hence true >= computed(1-1e-9) as long as L u < 1e-9 (checked at run time; otherwise the factor is 2 L u).  Neither cert.py's
fdr_given_bands nor this file uses fastmath (checked: the decorators are @njit(cache=True) only), and no FMA contraction is
enabled; an FMA would only reduce rounding errors anyway.
Underflow.  Intermediate values (notably pw[e] = B^e) fall into the subnormal range or to 0.  Rounding there is absolute
(<= 2^-1075 per operation) and an erroneous absolute amount delta injected into pw/E/newE reaches the output with weight at
most (number of cc terms it multiplies) * Cb * (continuation weight <= n0): continuation weights sum to <= n0 because
sum_{c'} C(c,c') B^{c-c'} F^{c'} <= 1 for true probabilities and the B_lo are below the true B.  With Cb <= 2^m < 3^m the
absolute error per DP evaluation is <= 2^-1074 * ops * n0 * 3^m, ops = K (m+1)^2 the number of arithmetic operations.  The
total over cells is weighted by cell masses (sum <= 1), so the allowance  UF = 2^-1074 * K (m+1)^2 * n0 * 3^m  is subtracted
once from the final result (it is printed; ~1e-118 for K=400, 1e-275 for K=100 -- a deliberately generous value).  The
1e-280 of the specification would not cover 3^m amplification, hence this deviation.

Mid mode: Arb midpoints, no derivative terms, no safety factors / adjustments (for checking only).
usage: python cert_arb.py K m1 q mu b delta Ymax [mode] [--workers N] [--prec P] [--log FILE] [--chunk C]
"""
import os

os.environ["NUMBA_NUM_THREADS"] = "1"
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import bisect
import json
import math
import multiprocessing as mp
import time
from fractions import Fraction

import numpy as np
from flint import arb, ctx
from scipy.special import ndtri

from cert import fdr_given_bands

U53 = 2.0 ** -53


# ----------------------------------------------------------------------------------------------------------------
def parse_exact(s):
    """Decimal or rational string -> (arb ball containing the exact value, nearest double, Fraction)."""
    s = s.strip()
    fr = Fraction(s)
    if "/" in s:
        a, b = s.split("/")
        ball = arb(a.strip()) / arb(b.strip())
    else:
        ball = arb(s)
    return ball, float(fr), fr


def down_double(x):
    """Largest double (53-bit truncation) that is <= the lower endpoint of the Arb ball x; 0.0 if that is <= 0."""
    if not x.is_finite():
        return 0.0
    man, ex = x.lower().man_exp()
    man = int(man)
    ex = int(ex)
    if man <= 0:
        return 0.0
    bl = man.bit_length()
    if bl > 53:
        sh = bl - 53
        man >>= sh
        ex += sh
        bl = 53
    if bl + ex - 1 < -1022:
        return 0.0
    return math.ldexp(float(man), ex)


def tail_half_erfc(x):
    return x.erfc() * 0.5


# ----------------------------------------------------------------------------------------------------------------
class Setup:
    def __init__(self, P):
        ctx.prec = P.get("prec", 80)
        self.P = P
        self.K = K = int(P["K"])
        self.m1 = m1 = int(P["m1"])
        self.n0 = n0 = K - m1
        self.m = m = n0 - 1
        self.lower = P.get("mode", "lower") == "lower"
        self.cert_mass = bool(P.get("cert_mass", False))
        self.delta = float(P["delta"])
        self.Ymax = float(P["Ymax"])
        self.qa, self.qf, self.qfr = parse_exact(P["q"])
        self.mua, self.muf, _ = parse_exact(P["mu"])
        self.ba, self.bf, _ = parse_exact(P["b"])
        assert 0.0 <= self.bf < 1.0, "b must be in [0,1)"
        self.s = (1 - self.ba * self.ba).sqrt()
        self.k = self.ba / self.s
        t = self.qf * np.arange(1, K + 1) / K
        c = -ndtri(t / 2.0)
        assert np.all(np.diff(c) < 0), "critical values must be strictly decreasing"
        self.c = c
        self.cl = [float(x) for x in c]
        self.negc = [-x for x in self.cl]
        self.ca = [arb(x) for x in self.cl]  # exact doubles
        self.cs = [x / self.s for x in self.ca]
        self.isq = 1 / arb(2).sqrt()
        self.csq = [x * self.isq for x in self.cs]
        self.csf = [float(x.mid()) for x in self.cs]
        self.inv_sqrt2pi = 1 / (2 * arb.pi()).sqrt()
        self.phi1 = self._phi(arb(1)).upper()
        self.phi0 = self.inv_sqrt2pi.upper()
        Cb = np.zeros((m + 1, m + 1))
        for n in range(m + 1):
            for kk in range(n + 1):
                Cb[n, kk] = float(math.comb(n, kk))
        self.Cb = Cb
        self.segments = self._segments()

    # ---- cells -----------------------------------------------------------------------------------------------
    def _segments(self, eps=1e-10):
        c, mu, Y = self.c, self.muf, self.Ymax
        extra = []
        if self.P.get("split"):  # optional extra cell boundaries on a uniform grid (for per-segment steps)
            sp = float(self.P["split"])
            extra = [float(v) for v in np.arange(-Y + sp, Y, sp)]
        bps = sorted(set([float(v) for v in np.concatenate([c - mu, -c - mu]) if -Y < v < Y] + [-Y, Y] + extra))
        dl = self.P.get("deltas")  # optional per-segment step (list indexed like self.segments); any step is rigorous
        segs = []
        for lo, hi in zip(bps[:-1], bps[1:]):
            lo2, hi2 = lo + eps, hi - eps
            if hi2 <= lo2:
                continue
            d = self.delta if dl is None else float(dl[len(segs)])
            n = max(1, int(math.ceil((hi2 - lo2) / d)))
            segs.append((lo2, hi2, n))
        return segs

    def edges(self, seg, g, C):
        lo2, hi2, n = self.segments[seg]
        i0, i1 = g * C, min((g + 1) * C, n)
        e = [lo2 + (hi2 - lo2) * i / n for i in range(i0, i1 + 1)]
        if i1 == n:
            e[-1] = hi2
        if i0 == 0:
            e[0] = lo2
        for a, b in zip(e[:-1], e[1:]):
            assert b > a
        return e

    def tasks(self, C):
        return [(si, g) for si, (_, _, n) in enumerate(self.segments) for g in range((n + C - 1) // C)]

    def ncells(self):
        return sum(n for _, _, n in self.segments)

    # ---- elementary Arb functions -------------------------------------------------------------------------------
    def _phi(self, x):
        return (-(x * x) / 2).exp() * self.inv_sqrt2pi

    def max_phi_ub(self, lo, hi):
        """upper bound (exact arb) of max phi on [lo,hi] (lo, hi exact arbs)."""
        if hi < 0:
            return self._phi(hi).upper()
        if lo > 0:
            return self._phi(lo).upper()
        return self.phi0

    def max_zphi_ub(self, lo, hi):
        """upper bound of max |z| phi(z) on [lo,hi]: endpoints if certainly free of +-1, else global max phi(1)."""
        if (hi < -1) or (lo > 1) or ((lo > -1) and (hi < 1)):
            a = (abs(lo) * self._phi(lo)).upper()
            b = (abs(hi) * self._phi(hi)).upper()
            return a.max(b).upper()
        return self.phi1

    def chunk_D(self, ylo, yhi):
        """D[j] >= sup_{y in [ylo,yhi]} |B_j'(y)|, j=0..K (exact arbs)."""
        K = self.K
        mid = 0.5 * (ylo + yhi)
        rad = max(float((arb(yhi) - arb(mid)).upper()), float((arb(mid) - arb(ylo)).upper()))
        rad = math.nextafter(rad, math.inf)
        Yc = arb(mid, rad)
        assert Yc.lower() <= ylo and Yc.upper() >= yhi
        kY = self.k * Yc
        Zl, Zu, Wl, Wu = [], [], [], []
        for i in range(K):
            z = kY - self.cs[i]
            w = -(kY + self.cs[i])
            Zl.append(z.lower())
            Zu.append(z.upper())
            Wl.append(w.lower())
            Wu.append(w.upper())
        D = [None] * (K + 1)
        D[0] = (self.k * self.max_phi_ub(Zl[0], Zu[0]).max(self.max_phi_ub(Wl[0], Wu[0]))).upper()
        for j in range(1, K):
            dz = self.cs[j - 1] - self.cs[j]
            zz = self.max_zphi_ub(Zl[j - 1], Zu[j])
            ww = self.max_zphi_ub(Wl[j - 1], Wu[j])
            D[j] = (self.k * dz * (zz + ww)).upper()
        a1 = self.max_phi_ub(-Zu[K - 1], -Zl[K - 1])
        a2 = self.max_phi_ub(Wl[K - 1], Wu[K - 1])
        D[K] = (self.k * a1.max(a2)).upper()
        return D

    # ---- band masses at a ball midpoint ----------------------------------------------------------------------------
    def band_mid(self, ymid):
        K = self.K
        kY = self.k * ymid
        kYq = kY * self.isq
        kyf = float(kY.mid())
        csf, csq = self.csf, self.csq
        z = [None] * K
        w = [None] * K
        for i in range(K):
            x = kYq - csq[i]
            if kyf > csf[i]:
                z[i] = (x.erfc() * 0.5, True)
            else:
                z[i] = ((-x).erfc() * 0.5, False)
            u = kYq + csq[i]
            if kyf + csf[i] < 0:
                w[i] = ((-u).erfc() * 0.5, True)
            else:
                w[i] = (u.erfc() * 0.5, False)

        def Phi(p):
            return 1 - p[0] if p[1] else p[0]

        def PhiNeg(p):
            return p[0] if p[1] else 1 - p[0]

        def dPhi(a, b):  # Phi(a) - Phi(b), a >= b
            if b[1]:
                return PhiNeg(b) - PhiNeg(a)
            return Phi(a) - Phi(b)

        B = [None] * (K + 1)
        B[0] = Phi(z[0]) + Phi(w[0])
        for j in range(1, K):
            B[j] = dPhi(z[j], z[j - 1]) + dPhi(w[j], w[j - 1])
        v1 = (z[K - 1][0], not z[K - 1][1])
        B[K] = dPhi(v1, w[K - 1])
        return B

    # ---- one chunk -------------------------------------------------------------------------------------------------
    def alt_pattern(self, e0, e1):
        """a (int64 array, length K) certified on [e0,e1], or None if uncertain."""
        K = self.K
        u0 = self.mua + arb(e0)
        u1 = self.mua + arb(e1)
        if u0 >= 0:
            rlow, rhigh = u0.lower(), u1.upper()
        elif u1 <= 0:
            rlow, rhigh = (-u1).lower(), (-u0).upper()
        else:
            rlow = arb(0)
            rhigh = abs(u0).upper().max(abs(u1).upper()).upper()
        Lf = float(rlow)
        idx = bisect.bisect_left(self.negc, -Lf)  # first index with c[idx] <= Lf
        r0 = min(max(idx, 1), K)
        if r0 <= K - 1 and not (self.ca[r0] <= rlow):
            return None
        if r0 >= 2 and not (self.ca[r0 - 1] > rhigh):
            return None
        a = np.zeros(K, dtype=np.int64)
        a[r0:] = self.m1
        return a

    def process_chunk(self, edges, dbg=None):
        """returns (sum of cell contributions (double fsum), n cells, n dropped)."""
        K = self.K
        n = len(edges) - 1
        lower = self.lower
        D = self.chunk_D(edges[0], edges[-1]) if lower else None
        Te = [tail_half_erfc(abs_arb) for abs_arb in (arb(abs(e)) * self.isq for e in edges)]
        vals = []
        ndrop = 0
        Bd = np.empty(K + 1)
        for i in range(n):
            e0, e1 = edges[i], edges[i + 1]
            a = self.alt_pattern(e0, e1)
            if a is None:
                ndrop += 1
                continue
            if e0 >= 0:
                mass = Te[i] - Te[i + 1]
            elif e1 <= 0:
                mass = Te[i + 1] - Te[i]
            else:
                mass = (1 - Te[i + 1]) - Te[i]
            ymid = (arb(e0) + arb(e1)) / 2
            h = (arb(e1) - arb(e0)) / 2
            B = self.band_mid(ymid)
            if lower:
                lows = []
                for j in range(K + 1):
                    enc = B[j] - h * D[j]
                    d = down_double(enc)
                    if dbg is not None:
                        assert arb(d) <= enc.lower() or d == 0.0
                    Bd[j] = d
                    lows.append(enc)
                if self.cert_mass:
                    md = 2.0 * h_f(e0, e1) * math.exp(-0.5 * max(abs(e0), abs(e1)) ** 2) / math.sqrt(2 * math.pi) * (1 - 1e-12)
                else:
                    md = down_double(mass)
                    if dbg is not None:
                        assert arb(md) <= mass or md == 0.0
            else:
                for j in range(K + 1):
                    Bd[j] = max(0.0, float(B[j].mid()))
                md = float(mass.mid())
            v = fdr_given_bands(Bd, a, K, self.n0, self.Cb)
            vals.append(md * v)
            if dbg is not None:
                dbg.append(dict(e0=e0, e1=e1, B=B, h=h, D=D, Bd=Bd.copy(), a=a.copy(), md=md, v=v))
        return math.fsum(vals), n, ndrop


def h_f(e0, e1):
    return (e1 - e0) / 2.0


# ----------------------------------------------------------------------------------------------------------------
def up_double(x):
    """Smallest double (53-bit rounding up) that is >= the upper endpoint of the Arb ball x (x > 0 expected)."""
    man, ex = x.upper().man_exp()
    man = int(man)
    ex = int(ex)
    if man <= 0:
        return 0.0
    bl = man.bit_length()
    if bl > 53:
        sh = bl - 53
        rem = man & ((1 << sh) - 1)
        man >>= sh
        ex += sh
        if rem:
            man += 1
        bl = man.bit_length()
    if bl + ex - 1 < -1022:
        return 2.0 ** -1000
    return math.ldexp(float(man), ex)


def crit_adjust(S, Dks):
    """Upper bound of sum_i sum_k P(|T_i| between c_k and c'_k): |c_k - c'_k| < D_k, and on [c'_k - D_k, c'_k + D_k] the
    density of |T| is <= 2 max phi for a null (T ~ N(0,1)) and <= max phi(t - mu) + max phi(t + mu) for an alternative
    (T ~ N(mu,1)).  The FDR of the procedure with c and with c' differ by at most this probability (FDP in [0,1])."""
    tot = arb(0)
    for k, Dk in enumerate(Dks):
        D = arb(Dk)
        cp = arb(S.cl[k])
        lo, hi = (cp - D).lower(), (cp + D).upper()
        fnull = 2 * S.max_phi_ub(lo, hi)
        falt = (S.max_phi_ub((lo - S.mua).lower(), (hi - S.mua).upper())
                + S.max_phi_ub((lo + S.mua).lower(), (hi + S.mua).upper()))
        tot += D * (S.n0 * fnull + S.m1 * falt)
    return up_double(tot)


def crit_delta(S):
    """(max_k D_k, [D_k]) with  c'_k - D_k < c_k < c'_k + D_k  certainly (c_k exact, q exact)."""
    K = S.K
    half = arb("0.5")
    dmax = 0.0
    Dks = []
    for k in range(1, K + 1):
        tau = arb(k) * S.qa / (2 * K)
        cp = S.cl[k - 1]
        D = 4 * math.ulp(cp)
        while True:
            ap = arb(cp) + arb(D)
            am = arb(cp) - arb(D)
            lo = (ap * S.isq).erfc() * half  # Phi(-(c'+D))
            hi = (am * S.isq).erfc() * half  # Phi(-(c'-D))
            if lo < tau and tau < hi:
                break
            D *= 2
        dmax = max(dmax, D)
        Dks.append(D)
    return dmax, Dks


_S = None


def _init(P):
    global _S
    _S = Setup(P)
    _S.process_chunk(_S.edges(0, 0, 2)[:3])  # JIT warm-up


def _work(task):
    si, g = task
    C = _S.P["chunk"]
    s, n, nd = _S.process_chunk(_S.edges(si, g, C))
    return si, g, s, n, nd


def run(P, workers=8, log=None, quiet=False):
    t0 = time.time()
    S = Setup(P)
    C = P["chunk"]
    tasks = S.tasks(C)
    done = {}
    if log:
        hdr = json.dumps({"header": P}, sort_keys=True)
        if os.path.exists(log) and os.path.getsize(log) > 0:
            with open(log, encoding="utf-8") as f:
                lines = f.read().splitlines()
            if lines[0] != hdr:
                raise SystemExit("log header does not match parameters: " + log)
            for ln in lines[1:]:
                try:
                    r = json.loads(ln)
                except Exception:
                    continue  # truncated last line
                done[(r["s"], r["g"])] = (float.fromhex(r["v"]), r["n"], r["d"])
        else:
            with open(log, "w", encoding="utf-8") as f:
                f.write(hdr + "\n")
    todo = [t for t in tasks if t not in done]
    if not quiet:
        print(f"cells={S.ncells()} chunks={len(tasks)} resumed={len(done)} todo={len(todo)}", flush=True)
    results = dict(done)
    lf = open(log, "a", encoding="utf-8") if log else None
    last = time.time()

    def record(si, g, s, n, nd):
        results[(si, g)] = (s, n, nd)
        if lf:
            lf.write(json.dumps({"s": si, "g": g, "v": float(s).hex(), "n": n, "d": nd}) + "\n")
            lf.flush()

    if workers <= 1:
        for t in todo:
            record(*_one(S, t, C))
            if not quiet and time.time() - last > 120:
                last = time.time()
                print(f"  {len(results)}/{len(tasks)} chunks, {time.time() - t0:.0f}s", flush=True)
    else:
        with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(P,)) as pool:
            for r in pool.imap_unordered(_work, todo, chunksize=1):
                record(*r)
                if not quiet and time.time() - last > 120:
                    last = time.time()
                    print(f"  {len(results)}/{len(tasks)} chunks, {time.time() - t0:.0f}s", flush=True)
    if lf:
        lf.close()
    assert len(results) == len(tasks)
    ncells = sum(v[1] for v in results.values())
    ndrop = sum(v[2] for v in results.values())
    per_seg = {}
    for (si, g), v in results.items():
        per_seg.setdefault(si, []).append(v[0])
    Sraw = math.fsum(math.fsum(per_seg[si]) for si in sorted(per_seg))
    K, m = S.K, S.m
    out = dict(cells=ncells, dropped=ndrop, raw=Sraw)
    if S.lower:
        Dc, Dks = crit_delta(S)
        adj = crit_adjust(S, Dks)  # refined: density of |T| near each c_k instead of the global bound 0.8
        adj_crude = K * K * 0.8 * Dc
        L = K * (2 * m + 3) + 2 * K + m + 10
        rel = max(1e-9, 2 * L * U53)
        UF = Fraction(1, 2 ** 1074) * K * (m + 1) ** 2 * S.n0 * 3 ** m
        lb_fr = Fraction(Sraw) * (1 - Fraction(rel)) - UF - Fraction(adj)  # exact rational arithmetic
        lb = float(lb_fr)
        out.update(Delta=Dc, adj=adj, adj_crude=adj_crude, rel=rel, UF=float(UF))
    else:
        lb_fr = Fraction(Sraw)
        lb = Sraw
        out.update(Delta=0.0, adj=0.0)
    out["fdr"] = lb
    out["ratio"] = float(lb_fr / S.qfr)
    out["elapsed"] = time.time() - t0
    return out


def _one(S, t, C):
    si, g = t
    s, n, nd = S.process_chunk(S.edges(si, g, C))
    return si, g, s, n, nd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("K", type=int)
    ap.add_argument("m1", type=int)
    ap.add_argument("q")
    ap.add_argument("mu")
    ap.add_argument("b")
    ap.add_argument("delta", type=float)
    ap.add_argument("Ymax", type=float)
    ap.add_argument("mode", nargs="?", default="lower", choices=["lower", "mid"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--prec", type=int, default=80)
    ap.add_argument("--log", default=None)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--deltas", default=None, help="JSON file with a list of per-segment steps (overrides delta)")
    ap.add_argument("--split", type=float, default=None, help="extra cell boundaries every SPLIT units of y")
    a = ap.parse_args()
    P = dict(K=a.K, m1=a.m1, q=a.q, mu=a.mu, b=a.b, delta=a.delta, Ymax=a.Ymax, mode=a.mode, prec=a.prec, chunk=a.chunk)
    if a.deltas:
        with open(a.deltas, encoding="utf-8") as f:
            P["deltas"] = [float(x) for x in json.load(f)]
    if a.split:
        P["split"] = a.split
    r = run(P, workers=a.workers, log=a.log)
    print(f"K={a.K} m1={a.m1} q={a.q} mu={a.mu} b={a.b} delta={a.delta} Ymax={a.Ymax} mode={a.mode}: cells={r['cells']} "
          f"dropped={r['dropped']} Delta={r['Delta']:.3e} adj={r['adj']:.3e} raw={r['raw']:.11e} "
          f"FDR {'lower bound' if a.mode == 'lower' else 'midpoint'} = {r['fdr']:.11e}  FDR/q = {r['ratio']:.10f}  "
          f"({r['elapsed']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
