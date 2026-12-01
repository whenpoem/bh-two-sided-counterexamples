"""Oracle check: nulls take only d distinct values (groups of identical nulls with multiplicities a_g, the d
group statistics independent), alternatives arbitrary (chosen adversarially given the null bands).
E[max_alt FDP] vs q.  If <= q for d = 2, two-valued null structures can never break BH (consistent with the
Lyu-Wang type bound with PRDS copy vectors)."""
import itertools
import sys

import numpy as np


def fdp(cn, ca, K):
    N = np.cumsum(cn + ca)[:K]
    ks = np.arange(1, K + 1)
    ok = N >= ks
    R = int(ks[ok].max()) if ok.any() else 0
    if R == 0:
        return 0.0
    return float(np.cumsum(cn)[R - 1]) / R


def oracle(K, a, m1, q):
    t = q * np.arange(1, K + 1) / K
    pn = np.diff(np.concatenate([[0.0], t, [1.0]]))
    # alt configurations: counts of m1 alternatives over K+1 bands
    alts = []
    for cmb in itertools.combinations_with_replacement(range(K + 1), m1):
        alts.append(np.bincount(np.array(cmb, int), minlength=K + 1))
    tot = 0.0
    for bands in itertools.product(range(K + 1), repeat=len(a)):
        pr = np.prod([pn[b] for b in bands])
        cn = np.zeros(K + 1, int)
        for g, b in enumerate(bands):
            cn[b] += a[g]
        tot += pr * max(fdp(cn, ca, K) for ca in alts)
    return tot / q


if __name__ == "__main__":
    for K in range(4, 11):
        rows = []
        for d in (2, 3):
            for a in itertools.combinations_with_replacement(range(1, K), d):
                m1 = K - sum(a)
                if m1 < 1:
                    continue
                rows.append((oracle(K, list(a), m1, 0.05), a, m1))
        rows.sort(key=lambda r: -r[0])
        best2 = max(r for r in rows if len(r[1]) == 2)
        best3 = max((r for r in rows if len(r[1]) == 3), default=None)
        print(f"K={K}: d=2 best oracle {best2[0]:.4f} groups={best2[1]} m1={best2[2]};  d=3 best {best3[0]:.4f} groups={best3[1]} m1={best3[2]}" if best3 else f"K={K}: d=2 best {best2[0]:.4f}", flush=True)
