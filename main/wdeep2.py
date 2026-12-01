import math, sys
from multiprocessing import Pool
import numpy as np
from scipy.special import ndtri
from scipy import optimize

def job(lq):
    import window_dp as W
    K = int(sys.argv[1]); q = 10.0 ** lq; c = -ndtri(q / 2)
    def B(b, n):
        return W.window_bound(K, 1, q, b, n_threads=1, rule="composite", n_gl=n)
    bs = np.concatenate([np.linspace(0.3, 0.95, 14), 1 - np.logspace(-1.3, -4, 10)])
    v = np.array([B(b, 24) for b in bs]); i = int(np.argmax(v))
    lo, hi = bs[max(i - 1, 0)], bs[min(i + 1, len(bs) - 1)]
    r = optimize.minimize_scalar(lambda b: -B(b, 48), bounds=(min(lo, hi), max(lo, hi)), method="bounded", options={"xatol": 1e-6})
    b = float(r.x)
    return lq, b, B(b, 48), B(b, 96)

if __name__ == "__main__":
    lqs = [-2, -4, -10, -20, -40, -60, -80, -120, -160, -200, -240, -280]
    with Pool(12) as p:
        for lq, b, v48, v96 in p.imap(job, lqs):
            s = math.sqrt(1 - b * b) * (-ndtri(10.0 ** lq / 2))
            print(f"K={sys.argv[1]} lq={lq}: window bound max = {v48:.6f} (n_gl 96: {v96:.6f}) at b={b:.6f} (sigma={s:.3f})", flush=True)
