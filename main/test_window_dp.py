import os, sys, time, math
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "8")
import numpy as np
from scipy.special import ndtr, ndtri
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bound3
import window_dp as W

LOG = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "window_dp_tests.log"), "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

W.window_bound(6, 1, 0.3, 0.5)  # compile

P("== Test 1/2: match bound3 (single 160-node rule), n_threads=8")
pts = [(1e-20, 0.96), (0.3, 0.2), (0.05, 0.7), (1e-4, 1e-6)]
worst = 0
for K, m1 in [(6, 1), (7, 2), (8, 1), (8, 3), (10, 2), (10, 1)]:
    for q, b in pts:
        t0 = time.time(); ref = bound3.bound(K, m1, q, b); t1 = time.time()
        new = W.window_bound(K, m1, q, b); t2 = time.time()
        err = abs(new - ref) / abs(ref); worst = max(worst, err)
        P(f"K={K} m1={m1} q={q:g} b={b:g}  ref={ref:.12e} new={new:.12e} relerr={err:.2e}  (t_ref {t1-t0:.1f}s, t_new {t2-t1:.3f}s)")
P(f"MAX relative error vs bound3: {worst:.3e}")
for K, m1 in [(6, 2), (8, 2)]:
    q = 0.1; v = W.window_bound(K, m1, q, 1e-9)
    P(f"independence K={K} m1={m1} b=1e-9: B={v:.12f}, (K-m1)/K={(K-m1)/K:.12f}")

P("== Composite rule near b=1 (q=0.3, m1=1): expected (K^2-1)/K^2")
for K in (6, 7):
    for b in (1 - 1e-8,):
        v = W.window_bound(K, 1, 0.3, b, rule="composite", n_gl=12)
        v2 = W.window_bound(K, 1, 0.3, b, rule="composite", n_gl=24)
        P(f"K={K} b=1-1e-8: composite(12)={v:.10f} composite(24)={v2:.10f} target={(K*K-1)/K**2:.10f} single160={W.window_bound(K,1,0.3,b):.10f}")
K, m1, q, b = 8, 3, 0.3, 0.6
P("composite vs single at moderate b:", W.window_bound(K, m1, q, b, rule="composite"), W.window_bound(K, m1, q, b), bound3.bound(K, m1, q, b))

P("== Test 3: Monte Carlo of E(y)")
def mc(K, m1, q, b, y, N=200000, seed=1):
    rng = np.random.default_rng(seed); n = K - m1 - 1; s = math.sqrt(1 - b * b)
    t = q * np.arange(1, K + 1) / K; c = -ndtri(t / 2)
    F = ndtr((b * y - c) / s) + ndtr((-c - b * y) / s); rho = np.concatenate([[0], F / t])
    T = np.zeros((K + 2, K + 2))
    for lo in range(1, K + 1):
        T[lo, lo:K + 1] = np.maximum.accumulate(rho[lo:K + 1])
    jj = np.arange(K + 1); vals = []
    for ch in range(N // 20000):
        Z = rng.standard_normal((20000, n)); p = 2 * ndtr(-np.abs(b * y + s * Z))
        band = np.searchsorted(t, p, side="left") + 1  # 1..K, K+1 = none
        cnt = np.bincount((np.arange(20000)[:, None] * (K + 2) + band).ravel(), minlength=20000 * (K + 2)).reshape(20000, K + 2)
        Nn = np.cumsum(cnt, axis=1)[:, :K + 1]
        Jpp = np.where((Nn >= jj - m1 - 1) & (jj >= m1 + 1), jj, 0).max(axis=1)
        Jp = np.where((Nn >= jj - 1) & (jj >= 1), jj, 0).max(axis=1)
        vals.append(T[Jp, Jpp])
    v = np.concatenate(vals); return v.mean(), v.std() / math.sqrt(len(v))
for K, m1, q, b in [(60, 3, 0.2, 0.7), (200, 3, 0.2, 0.7), (200, 10, 0.1, 0.9)]:
    for y in (0.5, 2.0):
        e = W.inner_E(K, m1, q, b, y); m, se = mc(K, m1, q, b, y)
        P(f"K={K} m1={m1} q={q} b={b} y={y}: DP={e:.6f} MC={m:.6f} se={se:.1e} z={(m-e)/se:.2f}")

P("== Test 4: timing (m1=3, q=0.1, b=0.7)")
P("K  | inner_E per y (s): y=0.5 / 1.5 / 2.5 / 4 | window_bound 160 nodes, 8 threads (s)")
for K in (20, 50, 100, 200, 300):
    W.inner_E(K, 3, 0.1, 0.7, 1.0)
    ts = []
    for y in (0.5, 1.5, 2.5, 4.0):
        t0 = time.time(); W.inner_E(K, 3, 0.1, 0.7, y); ts.append(time.time() - t0)
    t0 = time.time(); B = W.window_bound(K, 3, 0.1, 0.7); tb = time.time() - t0
    P(f"{K:3d} | " + " / ".join(f"{x:.4f}" for x in ts) + f" | {tb:.2f}  (B={B:.6f})")
LOG.close()
