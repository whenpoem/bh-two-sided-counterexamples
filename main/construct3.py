"""Construct T = mu + Y counterexamples at (q, K): optimise with few nodes per piece (pieces between the alternative's
breakpoints are short), then re-evaluate with more nodes; optionally verify with the independent upward recursion.
usage: python construct2.py q K mu0 b00 [upward_ngl or 0]"""
import sys
import time

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), ".."))
import blockfdr as B
import verify_upward as V
from scipy import optimize

q, K, mu0, b00 = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
up_ngl = int(sys.argv[5]) if len(sys.argv) > 5 else 0
t0 = time.time()


def val(x, ngl):
    return B.fdr_block([K - 1, 1], [0, x[0]], [min(max(x[1], 0.0), 0.999), 1.0], [True, False], q, n_gl=ngl, L=10.0,
                       n_threads=8) / q


best = (0, None)
for x0 in ([mu0, b00], [mu0 * 1.01, b00 * 0.99], [mu0 * 0.99, b00 * 1.01]):
    r = optimize.minimize(lambda x: -val(x, 6), x0, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-11, "maxfev": 160})
    if -r.fun > best[0]:
        best = (-r.fun, list(r.x))
mu, b0 = best[1]
print(f"q={q} K={K}: n_gl=6 optimum FDR/q = {best[0]:.10f} at mu={mu:.6f} b0={b0:.6f}  ({time.time() - t0:.0f}s)", flush=True)
for ngl in (12, 24):
    print(f"  engine n_gl={ngl}: {val([mu, b0], ngl):.12f}  ({time.time() - t0:.0f}s)", flush=True)
if up_ngl:
    up = V.fdr_total(K, 1, q, mu, b0, n_gl=up_ngl, L=10.0) / q
    print(f"  upward n_gl={up_ngl}: {up:.12f}  ({time.time() - t0:.0f}s)", flush=True)
