"""Tests for bhfdr.py. Run with plain python (python test_bhfdr.py [--skip-mvn4]) or pytest."""
import sys, time, json, os
import numpy as np
from bhfdr import (crit, fdp_tensor, fdr_factor, cell_probs_factor, cell_probs_mvn, fdr_from_cells,
                   mc_fdr, sigma_from_B, BMAX)

R1 = ("trap", 0.05, 8.0)
R2 = ("trap", 0.08, 7.5)
LOG = {}


def rule_for(r, K):
    return R1 if r == 1 else (R2 if K <= 5 else ("trap", 0.12, 7.2))


def random_point(rng, K, r, steep=False):
    m0 = int(rng.integers(1, K + 1))
    theta = np.r_[np.zeros(m0), rng.uniform(1.0, 5.0, K - m0)]
    nrm = rng.uniform(0.2, BMAX, K)
    ang = rng.uniform(0, 2 * np.pi, K)
    if r == 1:
        d = np.sign(rng.standard_normal(K))[:, None]
    else:
        d = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    B = nrm[:, None] * d
    if steep:  # s_i = 0.1, mixed signs
        B[0] = BMAX * d[0]
        B[K - 1] = -BMAX * d[0] if r == 1 else BMAX * d[K - 1]
        if r == 1:
            B[1:K - 1] *= 0.9
    q = float(rng.choice([0.05, 0.1, 0.2, 0.3]))
    return m0, theta, B, q


def test_independence():
    rng = np.random.default_rng(1)
    worst = 0.0
    for K in (3, 4, 5, 6):
        for m0 in range(1, K + 1):
            for q in (0.01, 0.05, 0.2, 0.5):
                theta = np.r_[np.zeros(m0), rng.uniform(0, 6, K - m0)]
                for r in (1, 2):
                    if K == 6 and r == 2 and m0 > 2:
                        continue
                    B = np.zeros((K, r))
                    for rule in (("gh", 40), rule_for(r, K) if r == 1 or K < 6 else ("trap", 0.2, 8.0)):
                        f = fdr_factor(theta, B, q, m0, rule)
                        worst = max(worst, abs(f - m0 * q / K))
    LOG["independence_max_abs_err"] = worst
    assert worst < 1e-10, worst


def test_r2_reductions():
    rng = np.random.default_rng(2)
    worst_a = worst_b = 0.0
    for K, m0 in [(4, 3), (5, 3), (4, 2)]:
        theta = np.r_[np.zeros(m0), rng.uniform(1, 4, K - m0)]
        b = rng.uniform(-0.99, 0.99, K)
        q = 0.1
        f1 = fdr_factor(theta, b[:, None], q, m0, R1)
        f2 = fdr_factor(theta, np.stack([b, 0 * b], 1), q, m0, R2)
        worst_a = max(worst_a, abs(f1 - f2))
        # 45 degree rotation of B: Sigma unchanged
        B = rng.uniform(-0.7, 0.7, (K, 2))
        a = np.pi / 4
        Rm = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        fa = fdr_factor(theta, B, q, m0, R2)
        fb = fdr_factor(theta, B @ Rm.T, q, m0, R2)
        worst_b = max(worst_b, abs(fa - fb))
    LOG["r2_equals_r1_max_abs_diff"] = worst_a
    LOG["r2_rotation_max_abs_diff"] = worst_b
    assert worst_a < 1e-9 and worst_b < 1e-9, (worst_a, worst_b)


def test_gh_vs_trap_benign():
    theta = np.array([0, 0, 0, 3.0]); B = np.array([[.5], [.5], [.5], [-.5]])
    a = fdr_factor(theta, B, 0.05, 3, ("gh", 100)); b = fdr_factor(theta, B, 0.05, 3, R1)
    LOG["gh100_vs_trap_benign_diff"] = abs(a - b)
    assert abs(a - b) < 1e-10


def test_montecarlo(n=10 ** 6, npts=5):
    rng = np.random.default_rng(12345)
    rows = []
    bad = 0
    for K in (3, 4, 5, 6):
        for r in (1, 2):
            for j in range(npts):
                m0, theta, B, q = random_point(rng, K, r, steep=(j >= npts - 2))
                f = fdr_factor(theta, B, q, m0, rule_for(r, K))
                mc, se = mc_fdr(theta, B, q, m0, n=n, seed=int(rng.integers(1 << 30)))
                z = (mc - f) / se if se > 0 else 0.0
                rows.append(dict(K=K, r=r, m0=m0, q=q, factor=f, mc=mc, se=se, z=z,
                                 min_s=float(np.sqrt(1 - (B ** 2).sum(1)).min())))
                if abs(z) > 4:
                    bad += 1
    LOG["mc_rows"] = rows
    LOG["mc_max_abs_z"] = max(abs(x["z"]) for x in rows)
    assert bad == 0, [x for x in rows if abs(x["z"]) > 4]


def test_mvn(K, points, abseps, nproc, tol=1e-6):
    out = []
    for (theta, B, q, m0) in points:
        theta = np.asarray(theta, float); B = np.asarray(B, float)
        t = time.time()
        C = cell_probs_mvn(theta, B, q, abseps=abseps, nproc=nproc)
        Cf = cell_probs_factor(theta, B, q, R1)
        # B = 0 sanity is handled in a separate check
        out.append(dict(K=K, m0=m0, q=q, sum_cells_mvn=float(C.sum()), max_cell_diff=float(np.abs(C - Cf).max()),
                        fdr_mvn=fdr_from_cells(C, m0), fdr_factor=fdr_from_cells(Cf, m0),
                        fdr_diff=abs(fdr_from_cells(C, m0) - fdr_from_cells(Cf, m0)), sec=time.time() - t))
    return out


def mvn_points(K):
    if K == 3:
        return [([0, 0, 2.5], [[.5], [.6], [-.9]], 0.1, 2),
                ([0, 0, 0], [[.8], [.8], [-.99]], 0.2, 3),       # global null, steep
                ([0, 3.0, 4.0], [[.9], [-.95], [-.6]], 0.05, 1)]
    return [([0, 0, 0, 3.0], [[.5], [.6], [.3], [-.9]], 0.1, 3),
            ([0, 0, 0, 2.5], [[.7], [.7], [.7], [-.99]], 0.2, 3),   # steep, mixed signs
            ([0, 0, 3.5, 2.0], [[.95], [-.4], [-.8], [.6]], 0.05, 2)]


def test_mvn_b0():
    """B = 0: cells must equal products of univariate band probabilities."""
    K = 3; q = 0.1
    th = np.array([0, 1.0, 2.0]); B = np.zeros((K, 1))
    C = cell_probs_mvn(th, B, q, abseps=1e-9, nproc=1)
    Cf = cell_probs_factor(th, B, q, R1)
    d = float(np.abs(C - Cf).max())
    LOG["mvn_B0_K3_max_cell_diff"] = d
    assert d < 1e-8, d


def test_global_null_simes():
    """m0 = K: FDR equals P(Simes rejects), here estimated by direct p-value simulation (mc_fdr uses p-values)."""
    rng = np.random.default_rng(7)
    for K in (3, 4):
        B = rng.uniform(-0.9, 0.9, (K, 1)); q = 0.1
        f = fdr_factor(np.zeros(K), B, q, K, R1)
        mc, se = mc_fdr(np.zeros(K), B, q, K, n=10 ** 6, seed=K)
        LOG[f"simes_K{K}"] = dict(factor=f, mc=mc, se=se, z=(mc - f) / se)
        assert abs(mc - f) < 4 * se


def run_all(skip_mvn4=False):
    t0 = time.time()
    for fn in (test_independence, test_r2_reductions, test_gh_vs_trap_benign, test_global_null_simes,
               test_montecarlo, test_mvn_b0):
        t = time.time(); fn(); print(f"PASS {fn.__name__} ({time.time()-t:.1f}s)", flush=True)
    t = time.time()
    r3 = test_mvn(3, mvn_points(3), 1e-9, 20)
    LOG["mvn_K3"] = r3
    assert all(x["max_cell_diff"] < 1e-6 and abs(x["sum_cells_mvn"] - 1) < 1e-6 for x in r3), r3
    print(f"PASS mvn K=3 ({time.time()-t:.1f}s)", flush=True)
    if not skip_mvn4:
        t = time.time()
        r4 = test_mvn(4, mvn_points(4), 1e-8, 20)
        LOG["mvn_K4"] = r4
        assert all(x["max_cell_diff"] < 1e-6 and abs(x["sum_cells_mvn"] - 1) < 1e-6 for x in r4), r4
        print(f"PASS mvn K=4 ({time.time()-t:.1f}s)", flush=True)
    print(json.dumps(LOG, indent=1, default=float))
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "test_log.json"), "w", encoding="utf-8") as f:
        json.dump(LOG, f, indent=1, default=float)
    print(f"ALL PASSED in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    run_all(skip_mvn4="--skip-mvn4" in sys.argv)
