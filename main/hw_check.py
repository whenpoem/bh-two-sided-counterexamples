"""Accuracy check of the finite-q half-window bound just below each threshold (n_gl 48 and 96 for the window part,
24 and 48 for the exact part), and same-side m1 = 2, 3 half-window bounds near the q = 0.01 and 0.05 thresholds."""
import sys

from scipy import optimize

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), ".."))
import blockfdr as B
import window_dp as W


def hw(K, q, b, m1=1, ngl_w=24, ngl_e=16):
    e = B.fdr_block([K - m1, m1], [0.0, 1e3], [b, 0.0], [True, False], q, n_gl=ngl_e, L=12.0, n_threads=8) / q
    w = W.window_bound(K, m1, q, b, n_threads=8, rule="composite", n_gl=ngl_w)
    return 0.5 * (e + w)


if __name__ == "__main__":
    pts = [(0.001, 85, 0.4390), (0.01, 123, 0.3260), (0.02, 152, 0.2882), (0.05, 235, 0.2317), (0.1, 388, 0.1800)]
    for q, K, b in pts:
        v24 = hw(K, q, b)
        v48 = hw(K, q, b, ngl_w=48, ngl_e=24)
        v96 = hw(K, q, b, ngl_w=96, ngl_e=48)
        print(f"accuracy q={q} K={K} b={b}: n_gl 24 {v24:.7f}  48 {v48:.7f}  96 {v96:.7f}", flush=True)
    for q, K, b0 in ((0.05, 236, 0.2317), (0.01, 123, 0.3260)):
        for m1 in (2, 3):
            r = optimize.minimize_scalar(lambda b: -hw(K, q, b, m1=m1), bounds=(max(0.05, b0 - 0.1), b0 + 0.15), method="bounded",
                                         options={"xatol": 3e-4})
            print(f"same-side m1={m1} q={q} K={K}: half-window max {-r.fun:.6f} at b={r.x:.4f}", flush=True)
