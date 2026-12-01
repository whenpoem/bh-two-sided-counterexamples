"""Validation of blockfdr.py.  Run: python test_blockfdr.py  (writes results/blockfdr_tests.log); also pytest-compatible."""
import os, sys, time, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "main"))
import numpy as np
import blockfdr as B

LOGF = os.path.join(HERE, "results", "blockfdr_tests.log")
SUMMARY = {}


def log(s):
    print(s, flush=True)
    with open(LOGF, "a", encoding="utf-8") as f:
        f.write(s + "\n")


def test_independence():
    rng = np.random.default_rng(1)
    worst = 0.0
    for K in (3, 7, 12, 20, 33, 50):
        for q in (0.05, 0.3):
            n = [K // 3, K // 3, K - 2 * (K // 3)]
            mus0 = [0.0, rng.uniform(1, 4), rng.uniform(0.5, 5)]
            for isn in ([1, 0, 0], [1, 1, 0], [0, 0, 1], [1, 1, 1]):
                mus = [0.0 if z else m for z, m in zip(isn, mus0)]
                f = B.fdr_block(n, mus, [0, 0, 0], isn, q)
                exp = sum(nn for nn, z in zip(n, isn) if z) * q / K
                worst = max(worst, abs(f - exp))
    SUMMARY["1 independence (abs)"] = worst
    log(f"[1] independence max abs err = {worst:.3e}")
    assert worst < 1e-12


def test_pmf_sum():
    worst = 0.0
    for sz, mu, b, q, y in [([10, 15, 14], [0, 2, 3], [.3, .5, .9], .1, .3), ([20, 20, 19], [0, 3, 1], [1, .5, 0], .2, -1.1),
                            ([5, 5, 5, 5], [0, 1, 2, 3], [0, 0.2, 0.7, 1], 0.05, 2.0)]:
        for g in range(len(sz)):
            worst = max(worst, abs(B.rprime_pmf(sz, mu, b, q, y, g).sum() - 1))
    SUMMARY["0 sum of P(R'=r) (abs)"] = worst
    log(f"[0] sum_r P(R'=r) - 1 max abs = {worst:.3e}")
    assert worst < 1e-12


def test_bhfdr():
    import bhfdr
    rng = np.random.default_rng(5)
    worst = 0.0
    for it in range(30):
        K = int(rng.choice([4, 5, 6]))
        m0 = int(rng.integers(1, K + 1))
        theta = np.r_[np.zeros(m0), rng.uniform(0.5, 5.0, K - m0)]
        b = rng.uniform(-0.95, 0.95, K)
        q = float(rng.choice([0.05, 0.1, 0.2, 0.3]))
        ref = bhfdr.fdr_factor(theta, b[:, None], q, m0, rule=("trap", 0.02, 8.5))
        v = B.fdr_block([1] * K, theta, b, [1] * m0 + [0] * (K - m0), q)
        worst = max(worst, abs(v - ref) / ref)
    SUMMARY["2 bhfdr (rel)"] = worst
    log(f"[2] vs bhfdr (30 random configs, K=4..6) max rel err = {worst:.3e}")
    assert worst < 1e-8


def test_f1():
    import f1_exact
    rng = np.random.default_rng(7)
    cfgs = [(4, 0.05, 1, [4.7391], [-1], 2, ())]
    for K in (4, 5, 6, 7):
        for _ in range(4):
            a = int(rng.integers(1, 3))                      # coupled nulls (>= 1)
            ncoup = int(rng.integers(0, min(3, K - a) + 1))  # coupled alternatives
            rest = K - a - ncoup
            nind = int(rng.integers(0, rest + 1))            # independent nulls
            nalt = rest - nind                               # independent alternatives
            cfgs.append((K, float(rng.choice([0.05, 0.1, 0.2])), a,
                         list(rng.uniform(1, 6, ncoup)), list(rng.choice([-1, 1], ncoup)), nind,
                         tuple(rng.uniform(1, 5, nalt))))
    worst = 0.0
    for K, q, a, mus, sg, nind, nus in cfgs:
        assert a + len(mus) + nind + len(nus) == K
        ref = f1_exact.fdr(K, q, a, mus, sg, nind, nus)
        sizes, mm, bb, nl = [], [], [], []
        if a: sizes.append(a); mm.append(0.0); bb.append(1.0); nl.append(1)
        for m_, s_ in zip(mus, sg): sizes.append(1); mm.append(float(m_)); bb.append(float(s_)); nl.append(0)
        if nind: sizes.append(nind); mm.append(0.0); bb.append(0.0); nl.append(1)
        for nu in nus: sizes.append(1); mm.append(float(nu)); bb.append(0.0); nl.append(0)
        v = B.fdr_block(sizes, mm, bb, nl, q) / q
        worst = max(worst, abs(v - ref))
        log(f"    f1 K={K} q={q} a={a} coupled={len(mus)} nind={nind} nalt={len(nus)}: {v:.12f} vs {ref:.12f}")
    SUMMARY["3 f1_exact (abs, FDR/q)"] = worst
    log(f"[3] vs f1_exact ({len(cfgs)} configs) max abs err = {worst:.3e}")
    assert worst < 1e-10


def _mc_worker(a):
    sizes, mus, bs, isn, q, n, seed, chunk = a
    return B.mc_block(sizes, mus, bs, isn, q, n=n, seed=seed, chunk=chunk)


def mc_parallel(sizes, mus, bs, isn, q, n_total, nproc=8, seed=100, chunk=50_000):
    from multiprocessing import Pool
    per = n_total // nproc
    with Pool(nproc) as pool:
        res = pool.map(_mc_worker, [(sizes, mus, bs, isn, q, per, seed + i, chunk) for i in range(nproc)])
    means = np.array([r[0] for r in res])
    se = math.sqrt(sum(r[1] ** 2 for r in res)) / nproc
    return means.mean(), se


MC_CASES = [
    # sizes, mus, bs, is_null, q
    ([4, 3, 3], [0, 3.0, 0], [1.0, -1.0, 0.5], [1, 0, 1], 0.1),
    ([6, 8, 6], [0, 2.5, 0], [0.6, 0.8, 1.0], [1, 0, 1], 0.2),
    ([10, 14, 8, 8], [0, 3.0, 2.0, 0], [1.0, -1.0, 0.0, 0.9], [1, 0, 0, 1], 0.1),
    ([15, 15, 10], [0, 3.5, 0], [0.5, 1.0, -1.0], [1, 0, 1], 0.05),
    ([12, 18, 10], [0, 2.0, 0], [0.99, 0.7, 1.0], [1, 0, 1], 0.1),
    ([20, 12, 8], [0, 3.0, 1.5], [1.0, -0.9, 0.0], [1, 0, 0], 0.2),
]


def test_mc(n_total=4_000_000):
    worst = 0.0
    for sizes, mus, bs, isn, q in MC_CASES:
        K = sum(sizes)
        t = time.time()
        ex = B.fdr_block(sizes, mus, bs, isn, q)
        te = time.time() - t
        mc, se = mc_parallel(sizes, mus, bs, isn, q, n_total)
        z = (ex - mc) / se
        worst = max(worst, abs(z))
        log(f"    MC K={K} G={len(sizes)} q={q}: exact={ex:.6f} ({te:.1f}s) MC={mc:.6f} se={se:.2e} z={z:+.2f}")
        assert abs(z) < 4
    SUMMARY["4 MC (max |z|)"] = worst
    log(f"[4] MC max |z| = {worst:.2f}")


LARGE_CASES = [
    ([175, 3, 2], [0, 2.615, 3.5], [0.136, -0.5, 0.7], [1, 0, 0], 0.2947),
    ([160, 12, 8], [0, 2.5, 3.5], [0.25, -0.5, 0.7], [1, 0, 0], 0.2),
    ([380, 20], [0, 3.0], [0.3, -0.4], [1, 0], 0.1),
]


def test_large_K(n_total=4_000_000):
    worst = 0.0
    for sizes, mus, bs, isn, q in LARGE_CASES:
        K = sum(sizes)
        t = time.time()
        ex = B.fdr_block(sizes, mus, bs, isn, q, n_gl=12)
        te = time.time() - t
        ex24 = B.fdr_block(sizes, mus, bs, isn, q, n_gl=24)
        assert np.isfinite(ex)
        mc, se = mc_parallel(sizes, mus, bs, isn, q, n_total, nproc=8, chunk=max(1000, 2_000_000 // K))
        z = (ex - mc) / se
        worst = max(worst, abs(z))
        log(f"    large K={K} G={len(sizes)} q={q}: exact(n_gl=12)={ex:.6f} ({te:.1f}s) |12-24|={abs(ex-ex24):.1e} MC={mc:.6f} se={se:.2e} z={z:+.2f}")
        assert abs(z) < 4
    SUMMARY["7 large-K MC (max |z|)"] = worst
    log(f"[7] large-K MC max |z| = {worst:.2f}")


def test_independence_large():
    worst = 0.0
    for q in (0.05, 0.3):
        for n, isn, mus in (([260, 40], [1, 0], [0, 3.0]), ([150, 150], [1, 1], [0, 0]), ([240, 60], [0, 1], [2.0, 0])):
            f = B.fdr_block(n, mus, [0, 0], isn, q, n_gl=12)
            exp = sum(nn for nn, z in zip(n, isn) if z) * q / 300
            worst = max(worst, abs(f - exp))
    SUMMARY["8 independence K=300 (abs)"] = worst
    log(f"[8] independence K=300 max abs err = {worst:.3e}")
    assert worst < 1e-12


def _rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


def test_f2_bruteforce():
    """Rare-event regime: fdr_given_y against brute-force multinomial enumeration (main/f2_exact.py)."""
    import f2_exact as F2
    ys = (-8.0, -6.5, -6.0, -3.0, -0.7, 0.0, 1.5, 4.0, 8.0)
    mus = {1e-4: 6.0, 1e-12: 13.5, 1e-20: 14.0}
    worst = 0.0
    n = 0
    for K in (6, 8, 10, 12):
        C, logc, T = F2.table(K, K - 1)
        Cf = C.T.astype(float)
        for q in (1e-4, 1e-12, 1e-20):
            t, c = F2.crit(K, q)
            mu = mus[q]
            for b0 in (0.5, 0.79, 0.95):
                s0 = np.sqrt(1 - b0 * b0)
                for y in ys:
                    P0 = F2.band_probs(np.array([b0 * y]), s0, c)
                    Pa = F2.band_probs(np.array([mu + y]), 0.0, c)
                    lP0 = np.where(P0 > 0, np.log(np.where(P0 > 0, P0, 1.0)), -1e250)
                    pr = np.exp(logc + lP0 @ Cf)[0]
                    brute = float(pr @ T @ Pa[0])
                    v = B.fdr_given_y([K - 1, 1], [0.0, mu], [b0, 1.0], [1, 0], q, y)
                    if brute > 1e-290:
                        worst = max(worst, _rel(v, brute)); n += 1
        log(f"    f2 brute force K={K} done, running max rel err {worst:.2e} ({n} points)")
    SUMMARY["10 f2 brute force (rel)"] = worst
    log(f"[10] vs f2_exact brute force (K=6,8,10,12; q=1e-4,1e-12,1e-20; {n} points) max rel err = {worst:.3e}")
    assert worst < 1e-10


def test_upward():
    """fdr_given_y against the independent upward DP (main/verify_upward.py), K = 60, 100."""
    import verify_upward as VU
    from scipy.special import ndtri
    worst = 0.0
    n = 0
    mus = {1e-4: 6.0, 1e-12: 13.5, 1e-20: 14.0}
    for K in (60, 100):
        for m1 in (1, 2):
            for q in (1e-4, 1e-12, 1e-20):
                c = -ndtri(q * np.arange(1, K + 1) / K / 2.0)
                for b0 in (0.5, 0.79, 0.95):
                    ys = np.array([-8.0, -6.5, -4.0, -2.0, -0.5, 0.7, 2.5, 5.0, 8.0])
                    ref = VU.fdr_nodes(K - m1, m1, b0, math.sqrt(1 - b0 * b0), mus[q], c, ys)
                    for y, r in zip(ys, ref):
                        v = B.fdr_given_y([K - m1, m1], [0.0, mus[q]], [b0, 1.0], [1, 0], q, y)
                        if r > 1e-290:
                            worst = max(worst, _rel(v, r)); n += 1
        log(f"    upward DP K={K} done, running max rel err {worst:.2e} ({n} points)")
    SUMMARY["11 verify_upward (rel)"] = worst
    log(f"[11] vs verify_upward (K=60,100, m1=1,2; {n} points) max rel err = {worst:.3e}")
    assert worst < 1e-10


def test_refine():
    worst = 0.0
    for sizes, mus, bs, isn, q in MC_CASES[:3]:
        v, v2, d = B.fdr_block(sizes, mus, bs, isn, q, n_gl=16, refine=True)
        worst = max(worst, d)
    SUMMARY["5 refinement n_gl 16 vs 32 (abs)"] = worst
    log(f"[5] n_gl=16 vs 32 max abs diff = {worst:.3e}")


def timing():
    log("[6] timing, 3 blocks (one |b|=1), n_gl=24, null blocks = 2 of 3")
    log("    K  nodes  sec/call  ms/node")
    for K in (10, 20, 40, 60):
        sizes = [K // 3, K // 3, K - 2 * (K // 3)]
        mus, bs, isn, q = [0, 3.0, 0], [1.0, 0.6, 0.0], [1, 0, 1], 0.1
        B.fdr_block(sizes, mus, bs, isn, q)
        sz, mu, b, nl, KK, cc = B._prep(sizes, mus, bs, isn, q)
        nn = (len(B._breakpoints(sz, mu, b, cc, 8.5, 2.0)) - 1) * 24
        t = time.time(); B.fdr_block(sizes, mus, bs, isn, q); dt = time.time() - t
        ys = np.linspace(-2, 2, 100)
        B._set_threads(1)
        t = time.time(); B._fdr_nodes(sz, mu, b, nl, cc, ys, B._BT); dn = (time.time() - t) / 100
        log(f"  {K:3d} {nn:6d} {dt:9.2f} {dn*1e3:8.3f}")
    sizes = [13, 13, 14]
    mus, bs, isn, q = [0, 3.0, 0], [1.0, 0.6, 0.0], [1, 0, 0], 0.1
    sz, mu, b, nl, KK, cc = B._prep(sizes, mus, bs, isn, q)
    ys = np.linspace(-2, 2, 100)
    B._set_threads(1)
    t = time.time(); B._fdr_nodes(sz, mu, b, nl, cc, ys, B._BT)
    log(f"    K=40, 3 blocks, 1 null block: {(time.time()-t)/100*1e3:.3f} ms/node")


def timing_large():
    log("[9] timing, big null block + small alternative block, n_gl=12, no |b|=1 block")
    log("    K   m1  threads  sec/call")
    for K, m1 in ((90, 3), (100, 2), (180, 2), (200, 2), (400, 4)):
        a = ([K - m1, m1], [0, 2.615], [0.136, -0.5], [True, False], 0.2947)
        for thr in (1, 8):
            t = time.time(); B.fdr_block(*a, n_gl=12, n_threads=thr)
            log(f"  {K:4d}  {m1:2d}  {thr:5d}  {time.time()-t:8.2f}")


if __name__ == "__main__":
    os.makedirs(os.path.dirname(LOGF), exist_ok=True)
    open(LOGF, "w", encoding="utf-8").close()
    log(f"blockfdr validation, {time.ctime()}")
    for fn in (test_pmf_sum, test_independence, test_bhfdr, test_f1, test_f2_bruteforce, test_upward, test_refine, test_independence_large, test_large_K, test_mc):
        t = time.time()
        try:
            fn()
        except AssertionError:
            log(f"FAILED {fn.__name__}")
        log(f"  ({fn.__name__} took {time.time()-t:.1f}s)")
    timing()
    timing_large()
    log("SUMMARY: " + "; ".join(f"{k}: {v:.3e}" for k, v in SUMMARY.items()))
