"""Follow-up to search8 (2026-11-28): the window bound maximised over b at EVERY K from m1 + 3 up to the threshold K*
found by search8 (no reliance on monotonicity in K), for q in {0.05, 0.01, 0.001} and m1 = 1..4.  Re-uses the Job.scan
routine of search8_window_fixedq.py (b grid up to 0.9999 with local refinement, n_gl = 96 when the value is within 2e-4
of 1).  The b -> 1 end is reported separately through the analytic limit (m0/K)(1 + H_K - H_m0) (Lyu-Wang Prop. E.1).
Part 2: the half-window bound for two same-side alternatives at q = 0.05, K = 218 and 219, recomputed with more nodes.
usage: python search8_allK.py [--procs 16]"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from multiprocessing import Pool

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), ".."))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import search8_window_fixedq as S8

THRESH = {(0.05, 1): 70, (0.05, 2): 71, (0.05, 3): 77, (0.05, 4): 84,
          (0.01, 1): 45, (0.01, 2): 51, (0.01, 3): 57, (0.01, 4): 64,
          (0.001, 1): 35, (0.001, 2): 41, (0.001, 3): 47, (0.001, 4): 54}


def hlim(K, m1):
    m0 = K - m1
    H = lambda n: sum(Fraction(1, i) for i in range(1, n + 1))
    return float(Fraction(m0, K) * (1 + H(K) - H(m0)))


def run_job(key):
    q, m1 = key
    kstar = THRESH[key]
    job = S8.Job(q, m1, kmax=kstar, deadline=1e18, full_kmax=10 ** 6, ngl=24)
    rows = []
    for K in range(m1 + 3, kstar + 1):
        M, b = job.scan(K, full=True)
        L = hlim(K, m1)
        rows.append((K, M, b, L))
        S8.rec(dict(kind="allK", q=q, m1=m1, K=K, M_interior=M, b=b, limit_b1=L, sup=max(M, L)))
    below = [r for r in rows if r[0] < kstar]
    first_above = [r[0] for r in rows if r[1] > 1.0]
    worst = max(below, key=lambda r: max(r[1], r[3]))
    S8.out(f"[allK {job.tag}] K = {m1 + 3}..{kstar - 1}: max over b of the bound < 1 at every K: {all(max(r[1], r[3]) < 1 for r in below)};"
           f" first K with interior max > 1: {first_above[0] if first_above else None};"
           f" largest value below K*: {max(worst[1], worst[3]):.6f} at K={worst[0]}")
    return key, rows


def half_window_check(procs):
    import blockfdr as B
    import window_dp as W
    from scipy import optimize
    q, m1 = 0.05, 2

    def hw(K, b, ng_e, ng_w):
        e = B.fdr_block([K - m1, m1], [0.0, 1e3], [b, 0.0], [True, False], q, n_gl=ng_e, L=12.0, n_threads=procs) / q
        w = W.window_bound(K, m1, q, b, n_threads=procs, rule="composite", n_gl=ng_w)
        return 0.5 * (e + w)

    for K in (218, 219, 220):
        r = optimize.minimize_scalar(lambda b: -hw(K, b, 32, 96), bounds=(0.255, 0.29), method="bounded", options={"xatol": 1e-4})
        b = float(r.x)
        vals = {f"{ge}/{gw}": hw(K, b, ge, gw) for ge, gw in ((16, 24), (32, 48), (32, 96), (48, 96))}
        S8.out(f"[half-window m1=2 q=0.05] K={K}: max over b at b={b:.5f}; values (n_gl exact/window): "
               + "  ".join(f"{k}={v:.8f}" for k, v in vals.items()))
        S8.rec(dict(kind="hw_m2_check", K=K, b=b, values=vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    S8._LOG = open("search8_allK.log", "a", encoding="utf-8")
    S8._JSONL = open("search8_allK.jsonl", "a", encoding="utf-8")
    S8._T0 = time.time()
    S8.out(f"=== search8_allK start {time.strftime('%Y-%m-%d %H:%M:%S')}  procs={a.procs}")
    with Pool(a.procs) as pool:
        S8._POOL = pool
        with ThreadPoolExecutor(len(THRESH)) as ex:
            res = list(ex.map(run_job, list(THRESH)))
    S8.out("=== SUMMARY (sup over b = max(interior max on b <= 0.9999, analytic b -> 1 limit); 'L' marks the limit)")
    for (q, m1), rows in res:
        S8.out(f"  q={q:g} m1={m1} K*={THRESH[(q, m1)]}: " + " ".join(
            f"{K}:{max(M, L):.5f}{'L' if L > M else ''}" for K, M, b, L in rows))
    S8.out(f"=== part 1 done in {(time.time() - S8._T0) / 3600:.2f} h")
    half_window_check(a.procs)
    S8.out(f"=== finished in {(time.time() - S8._T0) / 3600:.2f} h")


if __name__ == "__main__":
    main()
