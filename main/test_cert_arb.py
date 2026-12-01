"""Acceptance tests for cert_arb.py.   usage: python test_cert_arb.py a b c d e f g   (any subset)"""
import os

os.environ["NUMBA_NUM_THREADS"] = "1"
import math
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from flint import arb, ctx
from fractions import Fraction

import cert_arb
import verify_upward

WORKERS = int(os.environ.get("TEST_WORKERS", "6"))


def P0(K, m1, q, mu, b, delta, Ymax, mode, chunk=64, **kw):
    d = dict(K=K, m1=m1, q=q, mu=mu, b=b, delta=delta, Ymax=Ymax, mode=mode, prec=80, chunk=chunk)
    d.update(kw)
    return d


def test_a():
    r = cert_arb.run(P0(100, 1, "1/1000", "6.24122827558536", "0.435368701424218", 0.002, 7, "mid"), workers=WORKERS, quiet=True)
    print(f"[a] mid K=100 delta=0.002: FDR/q = {r['ratio']:.10f} (cells {r['cells']}, dropped {r['dropped']}, {r['elapsed']:.0f}s); "
          f"cert.py mid (double q) 1.0014802, reference 1.0014796")


def test_b():
    inst = ("1/1000", "6.24122827558536", "0.435368701424218")
    r = cert_arb.run(P0(100, 1, *inst, 1e-4, 7, "lower"), workers=WORKERS, quiet=True)
    print(f"[b] lower (exact mass) K=100 delta=1e-4: FDR/q = {r['ratio']:.10f} (cells {r['cells']}, dropped {r['dropped']}, "
          f"Delta {r['Delta']:.2e}, adj {r['adj']:.2e}, UF {r['UF']:.1e}, {r['elapsed']:.0f}s); cert.py 1.0011892")
    r2 = cert_arb.run(P0(100, 1, *inst, 1e-4, 7, "lower", cert_mass=True), workers=WORKERS, quiet=True)
    print(f"[b] lower with cert.py mass formula 2h*phi(far end): FDR/q = {r2['ratio']:.10f} (cert.py 1.0011892)")


def test_c():
    for delta in (1e-3,):
        r = cert_arb.run(P0(20, 1, "1/10", "5", "0", delta, 8.5, "lower"), workers=WORKERS, quiet=True)
        print(f"[c] b=0 K=20 q=0.1 mu=5 delta={delta} Ymax=8.5: FDR/q lower = {r['ratio']:.10f} (exact 0.95), "
              f"dropped {r['dropped']}, ok={r['ratio'] <= 0.95}")


def test_d():
    for K in (8, 12):
        for m1 in (1, 2):
            for q, mu, b in (("1/10", "3", "0.6"), ("1/1000", "5.5", "0.5")):
                ex = verify_upward.fdr_total(K, m1, float(Fraction(q)), float(mu), float(b), n_gl=16)
                r = cert_arb.run(P0(K, m1, q, mu, b, 1e-3, 9, "lower"), workers=WORKERS, quiet=True)
                rm = cert_arb.run(P0(K, m1, q, mu, b, 1e-3, 9, "mid"), workers=WORKERS, quiet=True)
                print(f"[d] K={K} m1={m1} q={q} mu={mu} b={b}: exact={ex:.12e} lower={r['fdr']:.12e} mid={rm['fdr']:.12e} "
                      f"lower<=exact: {r['fdr'] <= ex}  rel.gap lower={(ex - r['fdr']) / ex:.2e} mid={(rm['fdr'] - ex) / ex:.2e}")


def test_e(ncell_tests=200, seed=1):
    import mpmath as mp
    mp.mp.dps = 30
    rnd = random.Random(seed)
    insts = [(8, 1, "1/10", "3", "0.6"), (12, 1, "1/1000", "5.5", "0.5"), (12, 2, "1/10", "3", "0.6"),
             (20, 1, "1/10", "5", "0.3"), (30, 1, "1/1000", "6.0", "0.435368701424218")]
    bad_D = 0
    bad_d = 0
    total_d = 0
    worst_ratio = 0.0
    for inst in insts:
        K, m1, q, mu, b = inst
        P = P0(K, m1, q, mu, b, 5e-3, 8, "lower")
        S = cert_arb.Setup(P)
        S200 = cert_arb.Setup(dict(P, prec=200))
        cert_arb.ctx.prec = 80
        bm = mp.mpf(b)
        sm = mp.sqrt(1 - bm * bm)
        km = bm / sm
        cm = [mp.mpf(float(x)) for x in S.cl]
        qq = lambda x: mp.ncdf(x)

        def Bj(j, y):
            z = lambda i: (bm * y - cm[i]) / sm
            w = lambda i: (-cm[i] - bm * y) / sm
            if j == 0:
                return qq(z(0)) + qq(w(0))
            if j == K:
                return qq((cm[K - 1] - bm * y) / sm) - qq((-cm[K - 1] - bm * y) / sm)
            return qq(z(j)) - qq(z(j - 1)) + qq(w(j)) - qq(w(j - 1))

        def dBj(j, y):  # analytic derivative
            ph = lambda x: mp.npdf(x)
            z = lambda i: (bm * y - cm[i]) / sm
            w = lambda i: (-cm[i] - bm * y) / sm
            if j == 0:
                return km * (ph(z(0)) - ph(w(0)))
            if j == K:
                return km * (-ph(z(K - 1)) + ph(w(K - 1)))
            return km * (ph(z(j)) - ph(z(j - 1)) - ph(w(j)) + ph(w(j - 1)))

        # sanity of the analytic derivative against numerical differentiation
        y0 = mp.mpf("0.37")
        for j in (0, 1, K // 2, K):
            assert abs(mp.diff(lambda y: Bj(j, y), y0) - dBj(j, y0)) < mp.mpf(10) ** -15, ("derivative formula", j)
        tasks = S.tasks(P["chunk"])
        for _ in range(ncell_tests // len(insts)):
            si, g = rnd.choice(tasks)
            edges = S.edges(si, g, P["chunk"])
            D = S.chunk_D(edges[0], edges[-1])
            j = rnd.randrange(K + 1)
            ys = [mp.mpf(edges[0]) + (mp.mpf(edges[-1]) - mp.mpf(edges[0])) * mp.mpf(i) / 199 for i in range(200)]
            mx = max(abs(dBj(j, y)) for y in ys)
            Dj = mp.mpf(float(D[j]))
            if Dj < mx:
                bad_D += 1
            if mx > 0:
                worst_ratio = max(worst_ratio, float(Dj / mx))
        # every double handed to the DP is <= the Arb enclosure of B(mid) - h D (recomputed at 200 bits)
        for si, g in rnd.sample(tasks, min(len(tasks), 6)):
            dbg = []
            S.process_chunk(S.edges(si, g, P["chunk"]), dbg=dbg)
            for rec in dbg[:: max(1, len(dbg) // 8)]:
                cert_arb.ctx.prec = 200
                ym = (arb(rec["e0"]) + arb(rec["e1"])) / 2
                h = (arb(rec["e1"]) - arb(rec["e0"])) / 2
                B200 = S200.band_mid(ym)
                cert_arb.ctx.prec = 80
                cert_arb.ctx.prec = 200
                for jj in range(K + 1):
                    enc = B200[jj] - h * rec["D"][jj]
                    total_d += 1
                    d = rec["Bd"][jj]
                    if not (d == 0.0 or arb(float(d)) <= enc):
                        bad_d += 1
                cert_arb.ctx.prec = 80
    print(f"[e] derivative bound violations: {bad_D} of {ncell_tests} (max D/max_sample ratio {worst_ratio:.3f}); "
          f"doubles not <= 200-bit enclosure: {bad_d} of {total_d}")


def test_f():
    r = cert_arb.run(P0(220, 2, "1/20", "4.563563", "0.271154", 0.002, 6.5, "mid"), workers=WORKERS, quiet=True)
    print(f"[f] mid K=220 m1=2: FDR/q = {r['ratio']:.12f} (cells {r['cells']}, dropped {r['dropped']}, {r['elapsed']:.0f}s); known 1.000016127365")


def test_g():
    for K in (100, 400):
        P = P0(K, 1, "1/1000", "6.24122827558536", "0.435368701424218", 1e-3, 7, "lower", chunk=32)
        S = cert_arb.Setup(P)
        tasks = S.tasks(32)
        random.Random(5).shuffle(tasks)
        S.process_chunk(S.edges(*tasks[0], 32)[:3])  # warm-up
        tt = 0.0
        nn = 0
        tB = tdp = tD = 0.0
        for si, g in tasks[:6]:
            e = S.edges(si, g, 32)
            n = len(e) - 1
            t = time.time()
            S.process_chunk(e)
            tt += time.time() - t
            nn += n
            t = time.time()
            S.chunk_D(e[0], e[-1])
            tD += time.time() - t
        print(f"[g] K={K}: {tt / nn * 1000:.1f} s per 1000 cells in total (single worker, chunk=32, machine loaded by another job); "
              f"of which chunk_D {tD / nn * 1000:.2f} s per 1000 cells")
        # DP alone on realistic bands
        e = S.edges(*tasks[0], 32)
        B = S.band_mid((arb(e[0]) + arb(e[1])) / 2)
        Bd = np.array([float(x.mid()) for x in B])
        a = np.zeros(S.K, dtype=np.int64)
        t = time.time()
        for _ in range(10):
            cert_arb.fdr_given_bands(Bd, a, K, S.n0, S.Cb)
        print(f"[g] K={K}: DP alone {(time.time() - t) / 10 * 1e6:.0f} microseconds per cell")
        t = time.time()
        for _ in range(10):
            S.band_mid((arb(e[0]) + arb(e[1])) / 2)
        print(f"[g] K={K}: band_mid alone {(time.time() - t) / 10 * 1e6:.0f} microseconds per cell")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        globals()["test_" + name]()
