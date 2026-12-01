"""q = 0.05 (or given q): max over (mu, b0) of FDR/q, singular alternatives T = mu + Y, for a list of (K, m1).
usage: python q05.py q out.jsonl K,m1 ..."""
import json
import sys
from multiprocessing import Pool

from scipy import optimize

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), ".."))


def run(job):
    import blockfdr as B
    q, K, m1 = job
    f = lambda x: -B.fdr_block([K - m1, m1], [0, x[0]], [min(max(x[1], 0.0), 0.999), 1.0], [True, False], q, n_gl=12, L=12.0,
                               n_threads=4) / q
    best = (0, None)
    for x0 in ([4.6, 0.28], [4.9, 0.33], [4.3, 0.24]):
        r = optimize.minimize(f, x0, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-10, "maxfev": 110})
        if -r.fun > best[0]:
            best = (-r.fun, [float(a) for a in r.x])
    return dict(q=q, K=K, m1=m1, ratio=best[0], mu=best[1][0], b0=best[1][1])


if __name__ == "__main__":
    q = float(sys.argv[1]); out = sys.argv[2]
    jobs = [(q,) + tuple(map(int, a.split(","))) for a in sys.argv[3:]]
    with Pool(min(4, len(jobs))) as p, open(out, "a", encoding="utf-8") as fo:
        for r in p.imap_unordered(run, jobs):
            fo.write(json.dumps(r) + "\n"); fo.flush(); print(json.dumps(r), flush=True)
