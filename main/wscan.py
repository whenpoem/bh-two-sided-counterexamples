"""Window upper bound scan for K = 11..60 (one-factor, one exchangeable null block, any conditionally independent
alternatives).  For each (K, m1): max over a (q, b) grid, then Nelder-Mead refine.  usage: python wscan.py out.jsonl K,m1 ..."""
import json
import sys
from multiprocessing import Pool

import numpy as np
from scipy import optimize


def run(job):
    import window_dp as W
    K, m1 = job

    def B(lq, b):
        if not (0.01 < b < 0.99995) or lq > -0.25 or lq < -80:
            return 0.0
        return W.window_bound(K, m1, 10.0 ** lq, b, n_threads=1, rule="composite", n_gl=12)

    lqs = [-60, -40, -30, -20, -14, -10, -7, -4, -2, -1]
    bs = [0.3, 0.5, 0.65, 0.75, 0.82, 0.88, 0.92, 0.95, 0.97, 0.985]
    V = np.array([[B(lq, b) for b in bs] for lq in lqs])
    i, j = np.unravel_index(np.argmax(V), V.shape)
    r = optimize.minimize(lambda x: -B(x[0], x[1]), [lqs[i], bs[j]], method="Nelder-Mead",
                          options={"xatol": 1e-4, "fatol": 1e-8, "maxfev": 100, "initial_simplex": [[lqs[i], bs[j]], [lqs[i] + 3, bs[j]], [lqs[i], bs[j] + 0.02]]})
    return dict(K=K, m1=m1, bound=float(max(-r.fun, V.max())), lq=float(r.x[0]), b=float(r.x[1]), grid_max=float(V.max()),
                grid_arg=[lqs[i], bs[j]], row_q=[float(V[:, jj].max()) for jj in range(len(bs))])


if __name__ == "__main__":
    out = sys.argv[1]
    jobs = [tuple(map(int, a.split(","))) for a in sys.argv[2:]]
    with Pool(8) as p, open(out, "a", encoding="utf-8") as fo:
        for r in p.imap_unordered(run, jobs):
            fo.write(json.dumps(r) + "\n"); fo.flush()
            print(f"K={r['K']} m1={r['m1']}: window bound max {r['bound']:.5f} at q=1e{r['lq']:.1f} b={r['b']:.4f}", flush=True)
