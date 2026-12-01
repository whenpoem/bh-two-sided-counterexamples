"""Search 8: window-bound threshold at fixed q.

For q in {0.05, 0.01, 0.001} and m1 in {1, 2, 3, 4}:
  M(K) = max over b in (0, 1) of window_bound(K, m1, q, b)  (composite rule, n_gl = 24 during the search; n_gl = 96 when M is within 2e-4 of 1),
  the smallest K with M(K) > 1 (window threshold), and M(K) on a ladder of K below it.

All window_bound evaluations (single-threaded, n_threads = 1) go through ONE shared process pool of --procs workers, so
the 12 (q, m1) jobs balance themselves automatically (each job is a Python thread that submits batches of b values).

Maximisation over b at one K ("scan"):  b-grid (fast: 14 points + warm start from the previous K; full: ~45 points,
denser near 1, used for K <= --full-kmax and at the threshold) followed by 3 rounds of zooming (8 points between the
neighbours of the current best point).  Upper end of b is 0.9999.

K search:  ladder LADDER up to --kmax, stop at the first K with M(K) > 1, then bisect over the integers between the last
K with M <= 1 and that K (M(K) is not necessarily monotone in K; the ladder + bisection only finds a crossing, and the
K values K*-1, K*-2, K*-3, K*-5, K*-10, K*-20 are scanned as a check).  At K* and K*-1 the maximiser is re-evaluated with
n_gl = 24 and 48 and the decision M > 1 is compared.

usage: python search8_window_fixedq.py [--procs 16] [--kmax 1000] [--qs 0.05 0.01 0.001] [--m1s 1 2 3 4]
                                       [--budget-hours 6] [--tag search8] [--sanity-only] [--timing]
"""
import argparse
import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

LADDER = [20, 25, 30, 40, 50, 60, 80, 100, 130, 170, 220, 300, 400, 550, 750, 1000]
FAST_B = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999, 0.9999]
FULL_B = sorted(set([0.02, 0.05, 0.075] + [round(x, 4) for x in np.arange(0.10, 0.9001, 0.025)]
                    + [0.925, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999, 0.9995, 0.9999]))
B_MAX = 0.9999

_LOG = None
_JSONL = None
_LOCK = threading.Lock()
_POOL = None
_T0 = time.time()


def _wb(args):
    import window_dp as W
    K, m1, q, b, n_gl = args
    t = time.time()
    v = W.window_bound(K, m1, q, b, n_threads=1, rule="composite", n_gl=n_gl)
    return v, time.time() - t


def out(msg=""):
    with _LOCK:
        print(msg, flush=True)
        if _LOG:
            _LOG.write(msg + "\n"); _LOG.flush()


def rec(d):
    with _LOCK:
        if _JSONL:
            _JSONL.write(json.dumps(d) + "\n"); _JSONL.flush()


class Job:
    def __init__(self, q, m1, kmax, deadline, full_kmax, ngl=24):
        self.q, self.m1, self.kmax, self.deadline, self.full_kmax = q, m1, kmax, deadline, full_kmax
        self.ngl = ngl
        self.cache = {}      # (K, b, n_gl) -> value
        self.cpu = 0.0       # summed single-thread seconds of evaluations
        self.tag = f"q={q:g} m1={m1}"
        self.results = {}    # K -> (M, b*)
        self.prev_b = None

    def evals(self, K, bs, n_gl=None):
        n_gl = n_gl or self.ngl
        todo = [b for b in bs if (K, b, n_gl) not in self.cache]
        todo = sorted(set(todo))
        if todo:
            res = _POOL.map(_wb, [(K, self.m1, self.q, b, n_gl) for b in todo], chunksize=1)
            for b, (v, t) in zip(todo, res):
                self.cache[(K, b, n_gl)] = v
                self.cpu += t
        return [self.cache[(K, b, n_gl)] for b in bs]

    def scan(self, K, full=False):
        """max over b of window_bound(K, ...).  Returns (M, b*)."""
        grid = list(FULL_B if full else FAST_B)
        if self.prev_b is not None:
            grid += [min(B_MAX, max(0.01, self.prev_b + d)) for d in (-0.03, 0.0, 0.03)]
        grid = sorted(set(round(b, 6) for b in grid))
        self.evals(K, grid)
        for rnd in range(3):
            pts = sorted(b for (k, b, g) in self.cache if k == K and g == self.ngl)
            vals = [self.cache[(K, b, self.ngl)] for b in pts]
            i = int(np.argmax(vals))
            lo = pts[max(i - 1, 0)]
            hi = pts[min(i + 1, len(pts) - 1)]
            if hi - lo < 2e-4:
                break
            new = [round(x, 7) for x in np.linspace(lo, hi, 10)[1:-1]]
            self.evals(K, new)
        pts = sorted(b for (k, b, g) in self.cache if k == K and g == self.ngl)
        vals = [self.cache[(K, b, self.ngl)] for b in pts]
        i = int(np.argmax(vals))
        self.prev_b = pts[i]
        Mbest, bbest, hi_acc = vals[i], pts[i], False
        if abs(Mbest - 1.0) < 2e-4:
            # decision is close to 1: the n_gl search value carries a quadrature bias of a few 1e-6, so decide on n_gl = 96
            top = [pts[j] for j in np.argsort(vals)[::-1][:3]]
            v96 = self.evals(K, top, 96)
            j = int(np.argmax(v96))
            Mbest, bbest, hi_acc = v96[j], top[j], True
        self.results[K] = (Mbest, bbest)
        rec(dict(kind="scan", q=self.q, m1=self.m1, K=K, full=full, M=Mbest, b=bbest, M_search=vals[i], b_search=pts[i], n96=hi_acc, cpu_sec=self.cpu,
                 grid=[[b, v] for b, v in zip(pts, vals) if b in grid]))
        out(f"[{self.tag}] K={K:<4} M={Mbest:.6f} at b={bbest:.5f}{'  (full grid)' if full else ''}{'  (n_gl=96 near 1)' if hi_acc else ''}"
            f"   [cum cpu {self.cpu / 3600:.2f} h, wall {(time.time() - _T0) / 60:.1f} min]")
        return Mbest, bbest

    def check(self, K):
        """maximiser of K re-evaluated with n_gl 12, 24, 48."""
        M, b = self.results[K]
        v = tuple(self.evals(K, [b], g)[0] for g in (12, 24, 48, 96))
        dec = [x > 1.0 for x in v]
        flag = "" if len(set(dec)) == 1 else "   <-- DECISION CHANGES WITH n_gl"
        out(f"[{self.tag}] check K={K} b={b:.6f}: n_gl12={v[0]:.8f} n_gl24={v[1]:.8f} n_gl48={v[2]:.8f} n_gl96={v[3]:.8f}  (>1: {dec}){flag}")
        rec(dict(kind="check", q=self.q, m1=self.m1, K=K, b=b, values=v, above_one=dec, flag=bool(flag)))
        return v

    def run(self):
        ladder = [K for K in LADDER if K <= self.kmax]
        klo, khi = None, None
        status = "no crossing up to kmax"
        for K in ladder:
            if time.time() > self.deadline:
                status = f"time budget exhausted before K={K}"
                break
            M, b = self.scan(K, full=(K <= self.full_kmax))
            if M > 1.0:
                khi = K
                break
            klo = K
        thr = None
        if khi is not None:
            lo, hi = klo if klo is not None else khi - 1, khi
            while hi - lo > 1:
                mid = (lo + hi) // 2
                M, b = self.scan(mid) if mid not in self.results else self.results[mid]
                if M > 1.0:
                    hi = mid
                else:
                    lo = mid
            thr = hi
            # full-grid scans at K* and K*-1, then neighbours below
            self.scan(thr, full=True)
            self.scan(thr - 1, full=True) if thr - 1 >= 2 else None
            for d in (2, 3, 5, 10, 20):
                if thr - d >= 20 and (thr - d) not in self.results:
                    self.scan(thr - d)
            if self.results[thr][0] <= 1.0:
                out(f"[{self.tag}] WARNING: full-grid scan at K*={thr} no longer exceeds 1")
            self.check(thr)
            if thr - 1 in self.results:
                self.check(thr - 1)
            status = f"threshold K* = {thr}"
        summary = dict(kind="job_summary", q=self.q, m1=self.m1, status=status, threshold=thr,
                       M={str(k): v[0] for k, v in sorted(self.results.items())},
                       bstar={str(k): v[1] for k, v in sorted(self.results.items())},
                       cpu_hours=self.cpu / 3600)
        rec(summary)
        out(f"[{self.tag}] DONE: {status}; cum cpu {self.cpu / 3600:.2f} h")
        return summary


def timing(procs):
    """cost of one window_bound call (single thread) versus K, q, b."""
    out("[timing] seconds per single-thread window_bound call (n_gl=12), m1=1")
    jobs = [(K, 1, q, b, 12) for q in (0.05, 0.01, 0.001) for K in (50, 100, 200, 400) for b in (0.5, 0.99)]
    res = _POOL.map(_wb, jobs, chunksize=1)
    for j, (v, t) in zip(jobs, res):
        out(f"   q={j[2]:g} K={j[0]:<4} b={j[3]:<5} M={v:.6f} time={t:.2f}s (measured with {procs} procs busy)")


def main():
    global _LOG, _JSONL, _POOL, _T0
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--kmax", type=int, default=1000)
    ap.add_argument("--qs", type=float, nargs="+", default=[0.05, 0.01, 0.001])
    ap.add_argument("--m1s", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--budget-hours", type=float, default=6.0, help="no new K is started after this wall time")
    ap.add_argument("--full-kmax", type=int, default=60, help="use the full b grid for K <= this on the ladder")
    ap.add_argument("--ngl", type=int, default=24, help="nodes per piece during the search")
    ap.add_argument("--tag", default="search8")
    ap.add_argument("--sanity-only", action="store_true")
    ap.add_argument("--timing", action="store_true")
    a = ap.parse_args()
    _LOG = open(os.path.join(HERE, a.tag + ".log"), "a", encoding="utf-8")
    _JSONL = open(os.path.join(HERE, a.tag + ".jsonl"), "a", encoding="utf-8")
    _T0 = time.time()
    out(f"=== search8 start {time.strftime('%Y-%m-%d %H:%M:%S')} procs={a.procs} kmax={a.kmax} qs={a.qs} m1s={a.m1s} budget={a.budget_hours}h")
    _POOL = Pool(a.procs)
    # sanity: q=0.01, K=20, m1=1: known 0.975447 (n_gl=96) at b=0.442779
    j = Job(0.01, 1, 20, time.time() + 1e9, 60, a.ngl)
    M, b = j.scan(20, full=True)
    v48 = j.evals(20, [b], 96)[0]
    out(f"[sanity] q=0.01 K=20 m1=1: M={M:.6f} (n_gl 96: {v48:.6f}) at b={b:.5f}; known 0.975447 at b=0.442779")
    if a.timing:
        timing(a.procs)
    if a.sanity_only:
        return
    deadline = time.time() + a.budget_hours * 3600
    jobs = [Job(q, m1, a.kmax, deadline, a.full_kmax, a.ngl) for q in a.qs for m1 in a.m1s]
    with ThreadPoolExecutor(len(jobs)) as ex:
        sums = list(ex.map(lambda jb: jb.run(), jobs))
    out("")
    out("=== SUMMARY: window threshold K* (smallest K found with M(K) > 1)")
    for s in sums:
        out(f"  q={s['q']:<6g} m1={s['m1']}  {s['status']}   cpu {s['cpu_hours']:.1f} h")
        out("     M(K): " + "  ".join(f"{k}:{v:.5f}" for k, v in s["M"].items()))
    out(f"=== finished in {(time.time() - _T0) / 3600:.2f} h")


if __name__ == "__main__":
    main()
