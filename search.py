"""Maximise FDR/q of BH over factor models (r = 1 or 2). Results go to results/<tag>.json.

usage: python search.py --K 4 --m0 3 --r 1 --q free|0.05 [--starts N --top T --maxfev F --procs P --seed S]
       python search.py --plan canary|p1|p2|p3|p2r2   (runs a list of configurations sequentially)
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, json, time
import numpy as np
from scipy.optimize import minimize
from bhfdr import fdr_factor, BMAX

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def rules(K, r):
    """search rule, verification rule (2x finer), 4x finer rule (r = 1 only). Trapezoid in z."""
    if r == 1:
        h = 0.05 if K <= 5 else 0.08
        return ("trap", h, 8.0), ("trap", h / 2, 8.0), ("trap", h / 4, 8.0)
    h = 0.1 if K <= 4 else 0.12
    return ("trap", h, 7.5), ("trap", h / 2, 7.5), None


QLO, QHI = 0.005, 0.5
MU_MAX = 15.0

G = {}  # worker globals


def init_worker(K, m0, r, qfix, rule):
    G.update(K=K, m0=m0, r=r, qfix=qfix, rule=rule, nev=0, maxr=0.0)


def decode(x, K, m0, r, qfix):
    v = np.asarray(x[:K * r], float).reshape(K, r)
    nv = np.linalg.norm(v, axis=1)
    nv = np.where(nv < 1e-12, 1e-12, nv)
    B = v * (BMAX * np.tanh(nv) / nv)[:, None]
    mu = np.minimum(np.abs(np.asarray(x[K * r:K * r + (K - m0)], float)), MU_MAX)
    theta = np.r_[np.zeros(m0), mu]
    if qfix is None:
        t = float(np.clip(x[-1], -30, 30))
        q = QLO + (QHI - QLO) / (1 + np.exp(-t))
    else:
        q = qfix
    return theta, B, q


def ratio_at(x, rule=None):
    theta, B, q = decode(x, G["K"], G["m0"], G["r"], G["qfix"])
    f = fdr_factor(theta, B, q, G["m0"], rule or G["rule"])
    return f / q


def obj(x):
    rr = ratio_at(x)
    G["nev"] += 1
    if rr > G["maxr"]:
        G["maxr"] = rr
    return -rr


def eval_start(x):
    return -obj(x)


def nm(x, maxfev):
    return minimize(obj, x, method="Nelder-Mead",
                    options=dict(maxfev=maxfev, xatol=1e-7, fatol=1e-13, adaptive=True))


def refine(args):
    x0, maxfev = args
    G["nev"] = 0
    G["maxr"] = 0.0
    x = np.asarray(x0, float)
    best = -obj(x)
    for _ in range(3):  # restart Nelder-Mead from its own result until no further gain
        res = nm(x, maxfev)
        if -res.fun > best + 1e-10:
            best = -res.fun
            x = res.x
        else:
            break
    return x.tolist(), float(best), G["nev"], G["maxr"]


def polish(args):
    """Final polish at the finer rule."""
    x0, rule, maxfev = args
    G["rule"] = rule
    G["nev"] = 0
    G["maxr"] = 0.0
    res = nm(np.asarray(x0, float), maxfev)
    return res.x.tolist(), float(-res.fun), G["nev"], G["maxr"]


def eval_rules(args):
    x, rules_ = args
    return [None if ru is None else ratio_at(x, rule=ru) for ru in rules_]


def eval_gh(args):
    x, ns = args
    return [ratio_at(x, rule=("gh", n)) for n in ns]


def inv_norm(nrm):
    return np.arctanh(np.clip(nrm / BMAX, 1e-6, 0.999999))


def make_starts(rng, K, m0, r, free_q, n):
    nf = K - m0
    out = []
    for i in range(n):
        kind = rng.random()
        if kind < 0.45:  # generic
            v = rng.normal(0, 1.2, (K, r))
            mu = rng.uniform(0, 6, nf)
        elif kind < 0.8:  # structured: nulls +a, false nulls -b (as in the large-K construction)
            a = rng.uniform(0.2, 0.7)
            b = rng.uniform(0.4, 0.97, nf)
            nrm = np.r_[np.full(m0, a) * rng.uniform(0.7, 1.3, m0), b]
            sg = np.r_[np.ones(m0), -np.ones(nf)]
            v = np.zeros((K, r))
            v[:, 0] = sg * inv_norm(np.clip(nrm, 0.05, BMAX))
            if r == 2:
                v[:, 1] = rng.normal(0, 0.3, K)
            mu = rng.uniform(2, 5, nf)
        else:  # near-boundary loadings, random signs
            nrm = rng.uniform(0.85, 0.99, K)
            ang = rng.uniform(0, 2 * np.pi, K)
            d = np.sign(rng.standard_normal(K))[:, None] if r == 1 else np.stack([np.cos(ang), np.sin(ang)], 1)
            v = d * inv_norm(nrm)[:, None]
            mu = rng.uniform(0, 6, nf)
        x = np.r_[v.ravel(), mu]
        if free_q:
            qq = np.exp(rng.uniform(np.log(QLO * 1.1), np.log(QHI * 0.95)))
            p = (qq - QLO) / (QHI - QLO)
            x = np.r_[x, np.log(p / (1 - p))]
        out.append(x)
    return out


def describe(x, K, m0, r, qfix):
    theta, B, q = decode(x, K, m0, r, qfix)
    nrm = np.linalg.norm(B, axis=1)
    return dict(q=float(q), theta=theta.tolist(), B=B.tolist(), s=np.sqrt(1 - nrm ** 2).tolist(),
                B_norm=nrm.tolist(), n_at_boundary=int((nrm > BMAX - 1e-3).sum()))


def run_config(K, m0, r, qspec, starts, top, maxfev, procs, seed, force=False):
    from multiprocessing import Pool
    qfix = None if qspec == "free" else float(qspec)
    tag = f"K{K}_m{m0}_r{r}_q{qspec}"
    path = os.path.join(RES, tag + ".json")
    if os.path.exists(path) and not force:
        print("skip (exists)", tag, flush=True)
        return
    t0 = time.time()
    rule_s, rule_v, rule_w = rules(K, r)
    rng = np.random.default_rng(seed)
    X = make_starts(rng, K, m0, r, qfix is None, starts)
    with Pool(procs, initializer=init_worker, initargs=(K, m0, r, qfix, rule_s)) as pool:
        vals = pool.map(eval_start, X, chunksize=max(1, len(X) // (procs * 4)))
        order = np.argsort(vals)[::-1]
        stage1_max = float(np.max(vals))
        sel = [X[i] for i in order[:top]]
        ref = pool.map(refine, [(x, maxfev) for x in sel], chunksize=1)
        nev = len(X) + sum(r_[2] for r_ in ref)
        maxseen = max(stage1_max, max(r_[3] for r_ in ref))
        ref.sort(key=lambda t: -t[1])
        cands = ref[:6]
        fin = pool.map(eval_rules, [(c[0], [rule_v, rule_w]) for c in cands])
        pol = pool.map(polish, [(c[0], rule_v, max(300, maxfev // 3)) for c in cands[:3]], chunksize=1)
        nev += sum(p_[2] for p_ in pol)
        maxseen = max(maxseen, max(p_[3] for p_ in pol))
        # final ranking by the finer rule (polished points are already on the finer rule)
        pool_c = [(c[0], f[0]) for c, f in zip(cands, fin)] + [(p_[0], p_[1]) for p_ in pol]
        pool_c.sort(key=lambda t: -t[1])
        xbest = pool_c[0][0]
        ev = pool.map(eval_rules, [(xbest, [rule_s, rule_v, rule_w])])[0]
        gh = pool.map(eval_gh, [(xbest, [100, 200])])[0] if r == 1 else None
    d = describe(xbest, K, m0, r, qfix)
    rv = ev[1]
    out = dict(tag=tag, K=K, m0=m0, r=r, q_setting=str(qspec), max_ratio=rv, FDR=rv * d["q"],
               ratio_search_rule=ev[0], ratio_2x_finer=ev[1], ratio_4x_finer=ev[2],
               quad_err_search_vs_2x=abs(ev[0] - ev[1]),
               quad_err_2x_vs_4x=None if ev[2] is None else abs(ev[1] - ev[2]),
               gh100_200_ratio=gh, rule_search=rule_s, rule_verify=rule_v,
               **d, n_evals=int(nev), runtime_s=time.time() - t0,
               max_ratio_over_all_evals_search_rule=maxseen, stage1_best=stage1_max,
               top_candidates=[dict(ratio=p[1], q=describe(p[0], K, m0, r, qfix)["q"]) for p in pool_c[:6]],
               starts=starts, top=top, maxfev=maxfev, seed=seed)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"{tag}: max FDR/q = {rv:.6f} at q={d['q']:.4f} (search rule {ev[0]:.6f}, 4x {ev[2]}) "
          f"nev={nev} {time.time()-t0:.0f}s maxseen={maxseen:.6f}", flush=True)


QS = ["0.01", "0.05", "0.1", "0.2", "free"]


def plan(name):
    L = []
    if name == "canary":  # m0 <= 2 bounds, same optimiser and node settings
        for K in (4, 5):
            for m0 in (1, 2):
                for q in ("0.1", "free"):
                    L.append((K, m0, 1, q))
        for m0 in (1, 2):
            L.append((6, m0, 1, "free"))
        L.append((4, 2, 2, "0.1"))  # single two-factor sanity check
    elif name == "p1":
        for r in (1, 2):
            for q in QS:
                L.append((4, 3, r, q))
    elif name == "p2":
        for K, m0s in ((5, (3, 4)), (6, (3, 4, 5))):
            for m0 in m0s:
                for q in QS:
                    L.append((K, m0, 1, q))
    elif name == "p2r2":
        for m0 in (3, 4):
            for q in QS:
                L.append((5, m0, 2, q))
    elif name == "p3":
        for K in (3, 4):
            for r in (1, 2):
                for q in QS:
                    L.append((K, K, r, q))
    return L


def budget(K, r):
    """(starts, top, maxfev)"""
    if r == 1:
        return {3: (1500, 44, 4000), 4: (2000, 44, 5000), 5: (1500, 44, 5000), 6: (600, 44, 3500)}[K]
    return {3: (400, 20, 1500), 4: (300, 20, 1500), 5: (120, 20, 700)}[K]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int); ap.add_argument("--m0", type=int); ap.add_argument("--r", type=int)
    ap.add_argument("--q", default="free")
    ap.add_argument("--starts", type=int); ap.add_argument("--top", type=int); ap.add_argument("--maxfev", type=int)
    ap.add_argument("--procs", type=int, default=20); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plan"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    if a.plan:
        for (K, m0, r, q) in plan(a.plan):
            s, t, m = budget(K, r)
            run_config(K, m0, r, q, a.starts or s, a.top or t, a.maxfev or m, a.procs,
                       a.seed + 1000 * K + 10 * m0 + r, force=a.force)
    else:
        s, t, m = budget(a.K, a.r)
        run_config(a.K, a.m0, a.r, a.q, a.starts or s, a.top or t, a.maxfev or m, a.procs, a.seed, force=a.force)
