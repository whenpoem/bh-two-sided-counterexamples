"""Finite-q half-window bound with m1 alternatives that are all rejected at every level when Y > 0, arbitrary when
Y < 0 (window part with m1 alternatives).  Bisection in K for the smallest K with max_b HW > 1.
usage: python hw_multi.py out.jsonl q m1 Klo Khi"""
import json
import sys

from scipy import optimize

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), ".."))


def hw(K, q, b, m1, threads=4):
    import blockfdr as B
    import window_dp as W
    e = B.fdr_block([K - m1, m1], [0.0, 1e3], [b, 0.0], [True, False], q, n_gl=16, L=12.0, n_threads=threads) / q
    w = W.window_bound(K, m1, q, b, n_threads=threads, rule="composite", n_gl=24)
    return 0.5 * (e + w)


def maxhw(K, q, m1, b0):
    r = optimize.minimize_scalar(lambda b: -hw(K, q, b, m1), bounds=(max(0.05, b0 - 0.1), min(0.95, b0 + 0.1)), method="bounded",
                                 options={"xatol": 3e-4})
    return -r.fun, float(r.x)


if __name__ == "__main__":
    out, q, m1, lo, hi = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    b0 = 0.27
    vlo, b0 = maxhw(lo, q, m1, b0)
    print(f"q={q} m1={m1} K={lo}: {vlo:.6f} b={b0:.4f}", flush=True)
    vhi, bh = maxhw(hi, q, m1, b0)
    print(f"q={q} m1={m1} K={hi}: {vhi:.6f} b={bh:.4f}", flush=True)
    while vlo > 1:  # move lower bracket down
        hi, vhi = lo, vlo
        lo = int(lo * 0.8)
        vlo, b0 = maxhw(lo, q, m1, b0)
        print(f"q={q} m1={m1} K={lo}: {vlo:.6f} b={b0:.4f}", flush=True)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        v, bm = maxhw(mid, q, m1, b0)
        print(f"q={q} m1={m1} K={mid}: {v:.6f} b={bm:.4f}", flush=True)
        if v > 1:
            hi = mid
        else:
            lo, b0 = mid, bm
    res = dict(q=q, m1=m1, kmin=hi)
    open(out, "a", encoding="utf-8").write(json.dumps(res) + "\n")
    print(f"q={q} m1={m1}: smallest K with half-window bound > 1 = {hi}", flush=True)
