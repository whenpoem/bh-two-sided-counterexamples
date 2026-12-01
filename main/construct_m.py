"""Construct counterexamples with m1 identical singular alternatives T = mu + Y at (q, K); optionally verify with the
independent upward recursion; also report a positive-definite version (alternatives with loading b1 and independent noise).
usage: python construct_m.py q K m1 mu0 b00 [upward_ngl] [b1_pd]"""
import sys
import time

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), ".."))
import blockfdr as B
import verify_upward as V
from scipy import optimize

q, K, m1, mu0, b00 = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
up_ngl = int(sys.argv[6]) if len(sys.argv) > 6 else 0
b1pd = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0
t0 = time.time()


def val(x, ngl, b1=1.0):
    return B.fdr_block([K - m1, m1], [0, x[0]], [min(max(x[1], 0.0), 0.999), b1], [True, False], q, n_gl=ngl, L=10.0,
                       n_threads=8) / q


best = (0, None)
for x0 in ([mu0, b00], [mu0 * 1.01, b00 * 0.98], [mu0 * 0.99, b00 * 1.02]):
    r = optimize.minimize(lambda x: -val(x, 6), x0, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-11, "maxfev": 160})
    if -r.fun > best[0]:
        best = (-r.fun, list(r.x))
mu, b0 = best[1]
print(f"q={q} K={K} m1={m1}: n_gl=6 optimum FDR/q = {best[0]:.10f} at mu={mu:.6f} b0={b0:.6f}  ({time.time() - t0:.0f}s)", flush=True)
print(f"  engine n_gl=12: {val([mu, b0], 12):.12f}", flush=True)
if b1pd:
    print(f"  positive-definite version b1={b1pd}: {val([mu, b0], 12, b1pd):.12f}", flush=True)
if up_ngl:
    up = V.fdr_total(K, m1, q, mu, b0, n_gl=up_ngl, L=10.0) / q
    print(f"  upward n_gl={up_ngl}: {up:.12f}  ({time.time() - t0:.0f}s)", flush=True)
