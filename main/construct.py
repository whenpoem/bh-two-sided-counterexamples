"""Construct T = mu + Y counterexamples at given (q, K) and verify with the independent upward recursion.
usage: python construct.py q K mu0 b00"""
import sys
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), ".."))
import blockfdr as B
import verify_upward as V
from scipy import optimize

q, K, mu0, b00 = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
f = lambda x: -B.fdr_block([K - 1, 1], [0, x[0]], [min(max(x[1], 0.0), 0.999), 1.0], [True, False], q, n_gl=16, L=12.0, n_threads=4) / q
best = (0, None)
for x0 in ([mu0, b00], [mu0 * 0.98, b00 * 0.97], [mu0 * 1.02, b00 * 1.03]):
    r = optimize.minimize(f, x0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-12, "maxfev": 150})
    if -r.fun > best[0]:
        best = (-r.fun, list(r.x))
mu, b0 = best[1]
print(f"q={q} K={K}: engine max FDR/q = {best[0]:.10f} at mu={mu:.6f} b0={b0:.6f}", flush=True)
eng48 = B.fdr_block([K - 1, 1], [0, mu], [b0, 1.0], [True, False], q, n_gl=48, L=14.0, n_threads=4) / q
print(f"  engine n_gl=48: {eng48:.12f}", flush=True)
up = V.fdr_total(K, 1, q, mu, b0, n_gl=8, L=14.0) / q
print(f"  upward n_gl=8: {up:.12f}", flush=True)
