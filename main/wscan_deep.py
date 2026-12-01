"""Window bound at very small q, parametrised by sigma: b = sqrt(1 - sigma^2/c^2), c = -ndtri(q/2).
For each (K, m1): max over sigma at lq in {-60,-100,-150,-200,-280}.  usage: python wscan_deep.py out.jsonl K,m1 ..."""
import json
import math
import sys
from multiprocessing import Pool

import numpy as np
from scipy import optimize
from scipy.special import ndtri


def run(job):
    import window_dp as W
    K, m1 = job
    out = []
    for lq in (-60.0, -100.0, -150.0, -200.0, -280.0):
        q = 10.0 ** lq
        c = -ndtri(q / 2)

        def B(sig):
            if not (0.2 < sig < 0.9 * c):
                return 0.0
            b = math.sqrt(1 - sig * sig / (c * c))
            return W.window_bound(K, m1, q, b, n_threads=1, rule="composite", n_gl=12)

        grid = np.array([2.0, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0])
        vals = np.array([B(s) for s in grid])
        i = int(np.argmax(vals))
        lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
        r = optimize.minimize_scalar(lambda s: -B(s), bounds=(lo, hi), method="bounded", options={"xatol": 1e-3})
        out.append(dict(lq=lq, bound=float(max(-r.fun, vals.max())), sigma=float(r.x)))
    return dict(K=K, m1=m1, rows=out)


if __name__ == "__main__":
    jobs = [tuple(map(int, a.split(","))) for a in sys.argv[2:]]
    with Pool(8) as p, open(sys.argv[1], "a", encoding="utf-8") as fo:
        for r in p.imap_unordered(run, jobs):
            fo.write(json.dumps(r) + "\n"); fo.flush()
            print(f"K={r['K']} m1={r['m1']}: " + "  ".join(f"1e{x['lq']:.0f}:{x['bound']:.5f}(s={x['sigma']:.2f})" for x in r['rows']), flush=True)
