"""Search 7: q = 0.001, one alternative T = mu + beta Y + sqrt(1-beta^2) eps, K-1 nulls with loading b0.
Maximise FDR/q over (mu >= 0, b0 in [0, 1), beta in [0, 1]) for K in {85, 86}.

Parameterisation used by the optimiser: x = (mu, b0, w), beta = 1 - 10^(-w) for w in [0, WMAX), and beta = 1 exactly for
w >= WMAX (so the boundary beta = 1 is reachable; w = 0 is beta = 0).

Stages per K
  0. sanity check (K = 86, beta = 1, known optimum 1.0000449490)
  1. coarse grid over (mu, b0, beta)                       (multiprocessing, 1 thread per worker)
  2. Nelder-Mead from the best grid point of every beta level (+ the best two overall)   in (mu, b0, w)
  3. beta = 1 boundary: 2-parameter Nelder-Mead over (mu, b0) from several starts
  4. profile max over (mu, b0) for fixed beta in PROFILE_BETAS
  5. re-evaluation of the best points with n_gl = 12/24/48 and L = 12/14

usage: python search7_general_alt.py [--K 85 86] [--procs 14] [--maxfev 300] [--quick] [--tag search7]
Writes main/<tag>.log (human readable) and main/<tag>.jsonl (one JSON object per record).
"""
import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy import optimize
from scipy.special import ndtri

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
Q = 1e-3
WMAX = 9.0                                   # w >= WMAX  <=>  beta = 1 exactly
GRID_BETAS = [0.0, 0.2, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 1.0]
PROFILE_BETAS = [1.0, 0.9999, 0.999, 0.99, 0.95, 0.9, 0.5, 0.0]
NG_OPT, L_OPT = 12, 12.0

_LOG = None
_JSONL = None


def beta_of_w(w):
    return 1.0 if w >= WMAX else 1.0 - 10.0 ** (-max(w, 0.0))


def w_of_beta(beta):
    return WMAX if beta >= 1.0 else -math.log10(1.0 - beta)


def fdr_ratio(K, mu, b0, beta, n_gl=NG_OPT, L=L_OPT, n_threads=1):
    import blockfdr as B
    return B.fdr_block([K - 1, 1], [0.0, mu], [b0, beta], [True, False], Q, n_gl=n_gl, L=L, n_threads=n_threads) / Q


# ----------------------------------------------------------------------------- workers
def grid_eval(job):
    K, mu, b0, beta = job
    return (mu, b0, beta, fdr_ratio(K, mu, b0, beta))


def nm_full(job):
    """Nelder-Mead over (mu, b0, w) from x0."""
    K, x0, maxfev, label = job
    best = [-1.0, None]
    nev = [0]

    def f(x):
        mu, b0, w = x
        if mu < 0.5 or mu > 14 or b0 < 0 or b0 > 0.995 or w < 0 or w > WMAX + 3:
            return 0.0
        v = fdr_ratio(K, mu, b0, beta_of_w(w))
        nev[0] += 1
        if v > best[0]:
            best[0], best[1] = v, [float(mu), float(b0), float(w)]
        return -v

    x0 = [float(a) for a in x0]
    dw = 0.3 if x0[2] < WMAX - 0.5 else -0.5
    simplex = [x0, [x0[0] + 0.3, x0[1], x0[2]], [x0[0], x0[1] + 0.05, x0[2]], [x0[0], x0[1], x0[2] + dw]]
    if simplex[2][1] > 0.99 or x0[1] < 0.02:
        simplex[2][1] = x0[1] + 0.05 if x0[1] < 0.5 else x0[1] - 0.05
    optimize.minimize(f, x0, method="Nelder-Mead",
                      options=dict(maxfev=maxfev, xatol=1e-6, fatol=1e-13, initial_simplex=simplex))
    mu, b0, w = best[1]
    return dict(kind="start", K=K, label=label, start=x0, value=best[0], mu=mu, b0=b0, w=w, beta=beta_of_w(w), nfev=nev[0])


def nm_fixed_beta(job):
    """Nelder-Mead over (mu, b0) for fixed beta."""
    K, beta, x0, maxfev, label = job
    best = [-1.0, None]
    nev = [0]

    def f(x):
        mu, b0 = x
        if mu < 0.5 or mu > 14 or b0 < 0 or b0 > 0.995:
            return 0.0
        v = fdr_ratio(K, mu, b0, beta)
        nev[0] += 1
        if v > best[0]:
            best[0], best[1] = v, [float(mu), float(b0)]
        return -v

    x0 = [float(a) for a in x0]
    simplex = [x0, [x0[0] + 0.3, x0[1]], [x0[0], x0[1] + (0.04 if x0[1] < 0.5 else -0.04)]]
    optimize.minimize(f, x0, method="Nelder-Mead",
                      options=dict(maxfev=maxfev, xatol=1e-7, fatol=1e-14, initial_simplex=simplex))
    return dict(kind="fixed_beta", K=K, label=label, beta=beta, start=x0, value=best[0], mu=best[1][0], b0=best[1][1], nfev=nev[0])


def reeval(job):
    K, mu, b0, beta, ng, L = job
    return (ng, L, fdr_ratio(K, mu, b0, beta, n_gl=ng, L=L))


# ----------------------------------------------------------------------------- output
def out(msg=""):
    print(msg, flush=True)
    if _LOG:
        _LOG.write(msg + "\n"); _LOG.flush()


def rec(d):
    if _JSONL:
        _JSONL.write(json.dumps(d) + "\n"); _JSONL.flush()


def main():
    global _LOG, _JSONL
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, nargs="+", default=[85, 86])
    ap.add_argument("--procs", type=int, default=14)
    ap.add_argument("--maxfev", type=int, default=300)
    ap.add_argument("--quick", action="store_true", help="small grid / few starts, for testing")
    ap.add_argument("--tag", default="search7")
    a = ap.parse_args()
    _LOG = open(os.path.join(HERE, a.tag + ".log"), "a", encoding="utf-8")
    _JSONL = open(os.path.join(HERE, a.tag + ".jsonl"), "a", encoding="utf-8")
    t00 = time.time()
    out(f"=== search7 start {time.strftime('%Y-%m-%d %H:%M:%S')}  q={Q}  K={a.K}  procs={a.procs}  maxfev={a.maxfev}  quick={a.quick}")

    if a.quick:
        mus = [4.0, 6.0, 7.0]
        b0s = [0.2, 0.45, 0.8]
        betas = [0.0, 0.5, 0.99, 1.0]
        prof = [1.0, 0.99, 0.0]
    else:
        mus = [3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.25, 6.5, 7.0, 7.5, 8.0, 9.0]
        b0s = [0.0, 0.15, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9]
        betas = GRID_BETAS
        prof = PROFILE_BETAS

    with Pool(a.procs) as pool:
        # ---- 0. sanity
        v = fdr_ratio(86, 6.212167, 0.439527, 1.0)
        out(f"[sanity] K=86 beta=1 mu=6.212167 b0=0.439527: {v:.10f}   (known 1.0000449490, diff {v - 1.0000449490:+.2e})")
        v = fdr_ratio(85, 6.21009, 0.43989, 1.0)
        out(f"[sanity] K=85 beta=1 mu=6.21009  b0=0.43989 : {v:.10f}   (known 0.9999233574 at slightly different point)")
        rec(dict(kind="sanity", K=86, value=fdr_ratio(86, 6.212167, 0.439527, 1.0)))

        for K in a.K:
            tK = time.time()
            c1 = -ndtri(Q / (2 * K))
            out()
            out(f"################ K = {K}   c_1 = {c1:.4f}")
            # ---- 1. grid
            jobs = [(K, m, b, be) for m in mus for b in b0s for be in betas]
            res = pool.map(grid_eval, jobs, chunksize=4)
            res.sort(key=lambda r: -r[3])
            out(f"[grid] {len(res)} points in {time.time() - tK:.0f}s.  top 10:")
            for r in res[:10]:
                out(f"   mu={r[0]:.2f} b0={r[1]:.2f} beta={r[2]:<6} value={r[3]:.8f}")
            out("[grid] best point per beta level:")
            starts = []
            for be in betas:
                rb = [r for r in res if r[2] == be][0]
                starts.append((rb[0], rb[1], be, rb[3]))
                out(f"   beta={be:<6} mu={rb[0]:.2f} b0={rb[1]:.2f} value={rb[3]:.8f}")
            rec(dict(kind="grid_top", K=K, top=res[:20], per_beta=starts))
            # starts: best per beta level + top 2 overall (distinct from those)
            seeds = [(s[0], s[1], w_of_beta(s[2]), f"grid beta={s[2]}") for s in starts]
            for r in res[:2]:
                seeds.append((r[0], r[1], w_of_beta(r[2]), f"grid top beta={r[2]}"))
            # extra seeds from the known beta = 1 optimum, with beta slightly below 1
            seeds.append((6.21, 0.44, w_of_beta(0.99999), "known mu,b0; beta=0.99999"))
            seeds.append((6.21, 0.44, w_of_beta(0.999), "known mu,b0; beta=0.999"))
            if a.quick:
                seeds = seeds[:4] + seeds[-2:]
            # ---- 2,3,4: all optimisations in parallel
            tasks_full = [(K, [s[0], s[1], s[2]], a.maxfev, s[3]) for s in seeds]
            tasks_fixed = []
            for be in prof:
                rb = [r for r in res if r[2] == be] or sorted(res, key=lambda r: abs(r[2] - be))
                rb = sorted(rb, key=lambda r: -r[3])
                tasks_fixed.append((K, be, [rb[0][0], rb[0][1]], a.maxfev, f"profile beta={be}"))
            # beta = 1 boundary from several starts (top 3 distinct grid points with beta=1 plus the known optimum)
            b1 = sorted([r for r in res if r[2] == 1.0], key=lambda r: -r[3])[:3]
            for i, r in enumerate(b1):
                tasks_fixed.append((K, 1.0, [r[0], r[1]], a.maxfev, f"boundary beta=1 start{i}"))
            tasks_fixed.append((K, 1.0, [6.21, 0.44], a.maxfev, "boundary beta=1 known start"))
            ar1 = [pool.apply_async(nm_full, (t,)) for t in tasks_full]
            ar2 = [pool.apply_async(nm_fixed_beta, (t,)) for t in tasks_fixed]
            r_full = [x.get() for x in ar1]
            r_fixed = [x.get() for x in ar2]
            out(f"[nelder-mead over (mu,b0,beta)]  {len(r_full)} starts")
            for r in sorted(r_full, key=lambda r: -r["value"]):
                out(f"   {r['label']:<32} value={r['value']:.10f} mu={r['mu']:.6f} b0={r['b0']:.6f} beta={r['beta']:.9f} (w={r['w']:.3f}) nfev={r['nfev']}")
                rec(r)
            out("[profile over fixed beta: max over (mu,b0)]")
            for r in r_fixed:
                out(f"   {r['label']:<32} value={r['value']:.10f} mu={r['mu']:.6f} b0={r['b0']:.6f} nfev={r['nfev']}")
                rec(r)
            # ---- global best
            cands = [dict(value=r["value"], mu=r["mu"], b0=r["b0"], beta=r["beta"], src=r["label"]) for r in r_full]
            cands += [dict(value=r["value"], mu=r["mu"], b0=r["b0"], beta=r["beta"], src=r["label"]) for r in r_fixed]
            cands.sort(key=lambda r: -r["value"])
            best = cands[0]
            out(f"[global best, optimiser accuracy n_gl={NG_OPT} L={L_OPT}] value={best['value']:.10f} mu={best['mu']:.6f} b0={best['b0']:.6f} beta={best['beta']:.9f}  from {best['src']}")
            # ---- 5. re-evaluation
            out("[re-evaluation of best points]")
            fixed_best = {}
            for r in r_fixed:
                if r["beta"] not in fixed_best or r["value"] > fixed_best[r["beta"]]["value"]:
                    fixed_best[r["beta"]] = r
            pts = [("global best", best["mu"], best["b0"], best["beta"])]
            pts += [(f"profile beta={be}", r["mu"], r["b0"], be) for be, r in sorted(fixed_best.items(), key=lambda kv: -kv[0])]
            settings = [(12, 12.0), (24, 12.0), (48, 12.0), (24, 14.0), (48, 14.0)]
            for name, mu, b0, be in pts:
                rr = pool.map(reeval, [(K, mu, b0, be, ng, L) for ng, L in settings])
                out(f"   {name:<22} mu={mu:.6f} b0={b0:.6f} beta={be:.9f}: " + "  ".join(f"[{ng},{L:g}]={v:.10f}" for ng, L, v in rr))
                rec(dict(kind="reeval", K=K, name=name, mu=mu, b0=b0, beta=be, values={f"{ng},{L:g}": v for ng, L, v in rr}))
            rec(dict(kind="global_best", K=K, **best))
            out(f"[K={K} done in {(time.time() - tK) / 60:.1f} min]")
    out(f"=== finished in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
