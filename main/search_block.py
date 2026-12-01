"""Finite-K search over one-factor block structures with the exact block engine.
usage: python search_block.py K1 K2 ... [--procs P] [--starts S]
Structures (sizes enumerated):
  N1A1: one null block (b0) + one alt block (mu1, b1)
  N1A2: one null block + two alt blocks
  N2A1: two null blocks (b0, b0') + one alt block
q is free in (0.0005, 0.6)."""
import json
import sys
from multiprocessing import Pool

import numpy as np
from scipy import optimize

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), ".."))
import blockfdr as B  # noqa: E402


def lb(x):
    return float(np.clip(1.02 * np.tanh(x), -1.0, 1.0))


def unpack(x, kind):
    q = 0.0005 + 0.5995 / (1 + np.exp(-x[0]))
    if kind == "N1A1":
        return q, [0.0, abs(x[1])], [lb(x[2]), lb(x[3])], [True, False]
    if kind == "N1A2":
        return q, [0.0, abs(x[1]), abs(x[2])], [lb(x[3]), lb(x[4]), lb(x[5])], [True, False, False]
    if kind == "N2A1":
        return q, [0.0, 0.0, abs(x[1])], [lb(x[2]), lb(x[3]), lb(x[4])], [True, True, False]
    raise ValueError(kind)


NPRM = {"N1A1": 4, "N1A2": 6, "N2A1": 5}


def structures(K):
    out = []
    for m1 in range(1, max(2, K // 3) + 1):
        out.append(("N1A1", [K - m1, m1]))
    for m1 in range(1, max(2, K // 4) + 1):
        for m2 in range(1, m1 + 1):
            if K - m1 - m2 >= 3:
                out.append(("N1A2", [K - m1 - m2, m1, m2]))
    for m1 in (1, 2, 3):
        for a in sorted(set([1, 2, (K - m1) // 2, K - m1 - 2, K - m1 - 1])):
            if 1 <= a <= K - m1 - 1:
                out.append(("N2A1", [a, K - m1 - a, m1]))
    return out


def run(args):
    K, kind, sizes, seed, starts = args
    rng = np.random.default_rng(seed)

    def neg(x):
        q, mus, bs, nl = unpack(x, kind)
        try:
            return -B.fdr_block(sizes, mus, bs, nl, q) / q
        except Exception:
            return 0.0

    best = (-1.0, None)
    for _ in range(starts):
        x0 = rng.normal(size=NPRM[kind])
        x0[0] = rng.uniform(-6, 1)
        r = optimize.minimize(neg, x0, method="Nelder-Mead", options={"maxfev": 1500, "xatol": 1e-6, "fatol": 1e-10})
        if -r.fun > best[0]:
            best = (-r.fun, r.x)
    q, mus, bs, nl = unpack(best[1], kind)
    return dict(K=K, kind=kind, sizes=sizes, ratio=best[0], q=q, mus=mus, bs=bs, x=list(map(float, best[1])))


if __name__ == "__main__":
    args = sys.argv[1:]
    procs, starts = 12, 6
    if "--procs" in args:
        i = args.index("--procs"); procs = int(args[i + 1]); del args[i:i + 2]
    if "--starts" in args:
        i = args.index("--starts"); starts = int(args[i + 1]); del args[i:i + 2]
    Ks = [int(a) for a in args]
    jobs = [(K, kind, sizes, 7919 * K + j, starts) for K in Ks for j, (kind, sizes) in enumerate(structures(K))]
    print(len(jobs), "jobs", flush=True)
    res = []
    with Pool(procs) as p:
        for d in p.imap_unordered(run, jobs):
            res.append(d)
            if d["ratio"] > 0.999:
                print("NEAR/OVER 1:", d, flush=True)
    res.sort(key=lambda d: -d["ratio"])
    json.dump(res, open("search_block_%s.json" % "_".join(map(str, Ks)), "w", encoding="utf-8"), indent=1)
    for K in Ks:
        rk = [d for d in res if d["K"] == K]
        print(f"K={K}: best {rk[0]['ratio']:.6f}", flush=True)
        for d in rk[:4]:
            print(f"    {d['ratio']:.6f} {d['kind']} sizes={d['sizes']} q={d['q']:.4f} mus={np.round(d['mus'], 3)} bs={np.round(d['bs'], 4)}")
