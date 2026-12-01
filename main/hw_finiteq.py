"""Finite-q half-window bound for ONE alternative that is rejected at every level when Y > 0 (e.g. T = mu + Y with
mu >= c_1), exchangeable nulls with loading b, arbitrary behaviour of the alternative when Y < 0:
  HW(K, q, b) = 1/2 * [ FDR/q with the alternative always rejected ] + 1/2 * W(K, 1, q, b),
because the null part is symmetric in Y.  Bisection in K for the smallest K with max_b HW > 1.
usage: python hw_finiteq.py out.jsonl q1 q2 ..."""
import json
import sys
from multiprocessing import Pool

from scipy import optimize

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), ".."))


def hw(K, q, b, threads=4):
    import blockfdr as B
    import window_dp as W
    exact = B.fdr_block([K - 1, 1], [0.0, 1e3], [b, 0.0], [True, False], q, n_gl=16, L=12.0, n_threads=threads) / q
    win = W.window_bound(K, 1, q, b, n_threads=threads, rule="composite", n_gl=24)
    return 0.5 * (exact + win)


def maxhw(K, q, b0):
    r = optimize.minimize_scalar(lambda b: -hw(K, q, b), bounds=(max(0.05, b0 - 0.12), min(0.95, b0 + 0.12)), method="bounded",
                                 options={"xatol": 2e-4})
    return -r.fun, float(r.x)


def run(q):
    b0 = 0.33 if q >= 0.005 else 0.44
    lo, hi = None, None
    K = 60
    hist = []
    while K <= 3000:
        v, b0 = maxhw(K, q, b0)
        hist.append((K, v, b0))
        print(f"  q={q} K={K}: max half-window {v:.6f} at b={b0:.4f}", flush=True)
        if v > 1:
            hi = K
            break
        lo = K
        K = int(K * 1.5)
    if hi is None:
        return dict(q=q, kmin=None, hist=hist)
    lo = lo or 4
    while hi - lo > 1:
        mid = (lo + hi) // 2
        v, bm = maxhw(mid, q, b0)
        hist.append((mid, v, bm))
        print(f"  q={q} K={mid}: max half-window {v:.6f} at b={bm:.4f}", flush=True)
        if v > 1:
            hi = mid
        else:
            lo = mid
    return dict(q=q, kmin=hi, hist=hist)


if __name__ == "__main__":
    out = sys.argv[1]
    qs = [float(a) for a in sys.argv[2:]]
    with Pool(len(qs)) as p, open(out, "a", encoding="utf-8") as fo:
        for r in p.imap_unordered(run, qs):
            fo.write(json.dumps(r) + "\n"); fo.flush()
            print(f"q={r['q']}: smallest K with half-window bound > 1 = {r['kmin']}", flush=True)
